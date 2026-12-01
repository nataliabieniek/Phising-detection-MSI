"""URL phishing detection: lexical features + LGBM, Random Forest and char Naive Bayes.

Uruchomienie:
    python -m source.url.basic.train
"""

import math
import re
import time
from collections import Counter
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
from sklearn.naive_bayes import ComplementNB

from source.common.config import LABEL_COL, SEED
from source.common.data import load_urls
from source.common.metrics import best_f1_threshold, evaluate
from source.common.results import save_results
from source.common.splits import group_split


SPECIAL_SHORT_WORDS = (
    "login", "signin", "verify", "secure", "account", "update",
    "bank", "confirm", "password", "free", "bonus", "paypal",
)


def entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum((count / length) * math.log2(count / length) for count in counts.values())


def longest_run(text: str, pattern: str) -> int:
    runs = re.findall(pattern, text)
    return max((len(run) for run in runs), default=0)


def lexical_features(url_text: str, host_hint: str = "") -> list[float]:
    text = str(url_text or "").strip()
    low = text.lower()
    parsed = urlparse(text if "://" in text else "//" + text)
    host = str(parsed.hostname or host_hint or "").lower().strip(".")
    path = parsed.path or ""
    query = parsed.query or ""
    fragment = parsed.fragment or ""

    length = len(text)
    digit_count = sum(char.isdigit() for char in text)
    letter_count = sum(char.isalpha() for char in text)
    upper_count = sum(char.isupper() for char in text)
    special_count = sum(not char.isalnum() for char in text)
    host_labels = [part for part in host.split(".") if part]

    host_parts = host.split(".")
    is_ip = 1.0 if len(host_parts) == 4 and all(part.isdigit() for part in host_parts) else 0.0

    path_segments = [segment for segment in path.split("/") if segment]
    query_params = [part for part in query.split("&") if part]
    suspicious_words = sum(word in low for word in SPECIAL_SHORT_WORDS)
    try:
        has_port = parsed.port is not None
    except ValueError:
        has_port = False
    try:
        has_credentials = bool(parsed.username or parsed.password)
    except ValueError:
        has_credentials = False

    features = [
        length,
        len(host),
        len(path),
        len(query),
        len(fragment),
        digit_count,
        letter_count,
        upper_count,
        special_count,
        digit_count / max(length, 1),
        letter_count / max(length, 1),
        upper_count / max(length, 1),
        special_count / max(length, 1),
        text.count("."),
        text.count("-"),
        text.count("_"),
        text.count("/"),
        text.count("?"),
        text.count("%"),
        text.count("="),
        text.count("&"),
        text.count("@"),
        text.count(":"),
        text.count("#"),
        text.count("+"),
        text.count("~"),
        longest_run(text, r"\d+"),
        longest_run(text, r"[A-Za-z]+"),
        longest_run(text, r"[^A-Za-z0-9]+"),
        entropy(text),
        entropy(host),
        is_ip,
        float(host.startswith("www.")),
        len(host_labels),
        max(0, len(host_labels) - 2),
        len(host.rsplit(".", 1)[-1]) if "." in host else 0,
        len(path_segments),
        len(max(path_segments, key=len)) if path_segments else 0,
        len(query_params),
        float(bool(re.search(r"%[0-9a-fA-F]{2}", text))),
        sum(char.isdigit() for char in host),
        float("xn--" in host),
        float(bool(re.search(r"\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b", text))),
        suspicious_words,
        float(has_port),
        float(has_credentials),
        float(bool(re.search(r"\.(exe|zip|rar|php|html?|asp|jsp)$", path.lower()))),
        float("https://" in low),
    ]
    return features


def build_features(df: pd.DataFrame) -> np.ndarray:
    if "host" not in df.columns:
        df = df.copy()
        df["host"] = ""
    rows = (
        lexical_features(url, host)
        for url, host in zip(df["url"].fillna(""), df["host"].fillna(""))
    )
    return np.asarray(list(rows), dtype=np.float32)


def log(message: str) -> None:
    print(message, flush=True)


def scores_of(model, x) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)[:, 1]
    return model.decision_function(x)


def main() -> None:
    log("[1/6] Wczytywanie bazy URL i podział z ograniczeniem hostów...")
    df = load_urls()
    df = df.dropna(subset=["url", LABEL_COL, "host"]).copy()
    df["url"] = df["url"].astype(str).str.strip()
    df["host"] = df["host"].fillna("").astype(str).str.lower().str.strip(".")
    train, val, test = group_split(df)
    log(f"      train={len(train)} val={len(val)} test={len(test)}")

    log("[2/6] Wyliczanie ok. 40 cech leksykalnych...")
    x_train = build_features(train)
    x_val = build_features(val)
    x_test = build_features(test)
    y_train = train[LABEL_COL].astype(int).values
    y_val = val[LABEL_COL].astype(int).values
    y_test = test[LABEL_COL].astype(int).values

    char_vectorizer = TfidfVectorizer(
        analyzer="char", ngram_range=(3, 5), min_df=3,
        max_features=50_000, sublinear_tf=True,
    )
    x_char_train = char_vectorizer.fit_transform(train["url"])
    x_char_val = char_vectorizer.transform(val["url"])
    x_char_test = char_vectorizer.transform(test["url"])

    log("[3/6] Strojenie LightGBM na walidacji...")
    lgbm_grid = [
        {"num_leaves": 31, "learning_rate": 0.05},
        {"num_leaves": 63, "learning_rate": 0.05},
        {"num_leaves": 31, "learning_rate": 0.10},
    ]
    best = None
    for params in lgbm_grid:
        model = LGBMClassifier(
            objective="binary", n_estimators=300, max_depth=-1,
            class_weight="balanced", random_state=SEED, n_jobs=-1,
            verbosity=-1, **params,
        )
        model.fit(x_train, y_train)
        auc = roc_auc_score(y_val, scores_of(model, x_val))
        log(f"      LightGBM leaves={params['num_leaves']} lr={params['learning_rate']}: val AUC={auc:.5f}")
        if best is None or auc > best[0]:
            best = (auc, params)
    _, best_params = best
    log(f"      Najlepsze parametry: {best_params}")

    models = {
        "LightGBM": LGBMClassifier(
            objective="binary", n_estimators=300, max_depth=-1,
            class_weight="balanced", random_state=SEED, n_jobs=-1,
            verbosity=-1, **best_params,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=180, max_depth=18, min_samples_leaf=2,
            class_weight="balanced_subsample", n_jobs=-1, random_state=SEED,
        ),
        "ComplementNB_char_ngram": ComplementNB(),
    }

    rows = []
    log("[4/6] Trening modeli i dobór progów na walidacji...")
    for name, model in models.items():
        x_tr = x_char_train if name == "ComplementNB_char_ngram" else x_train
        x_va = x_char_val if name == "ComplementNB_char_ngram" else x_val
        x_te = x_char_test if name == "ComplementNB_char_ngram" else x_test
        log(f"      Trening: {name}...")
        t0 = time.time()
        model.fit(x_tr, y_train)
        fit_seconds = time.time() - t0
        val_scores = scores_of(model, x_va)
        threshold = best_f1_threshold(y_val, val_scores)
        t0 = time.time()
        test_scores = scores_of(model, x_te)
        predict_seconds = time.time() - t0
        result = evaluate(y_test, test_scores, threshold)
        result.update(
            task="url", model=name, threshold=threshold,
            roc_auc=roc_auc_score(y_test, test_scores),
            fit_seconds=round(fit_seconds, 2),
            predict_seconds=round(predict_seconds, 2),
            seed=SEED,
        )
        rows.append(result)
        log(
            f"      {name}: F1={result['f1']:.4f} FPR={result['fpr']:.4f} "
            f"FNR={result['fnr']:.4f} próg={threshold:.3f}"
        )

    log("[5/6] Zapis wyników...")
    save_results("urls_basic", rows)
    log("[6/6] Gotowe: results/urls_basic.csv")


if __name__ == "__main__":
    main()
