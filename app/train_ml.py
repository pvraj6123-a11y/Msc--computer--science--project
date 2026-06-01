"""
train_ml.py
-----------
Trains a TF-IDF + Logistic Regression baseline model for fake-news detection.

Usage
-----
    python train_ml.py                             # uses synthetic data
    python train_ml.py --fake data/Fake.csv --true data/True.csv

Output
------
    models/ml_model.pkl      — serialised Pipeline (TfidfVectorizer + LR)
    models/ml_tokenizer.pkl  — (included in Pipeline, kept for reference)
    static/figures/cm_*.png  — confusion matrix
    logs/training_results.json
"""

import os
import sys
import argparse
import joblib
import numpy as np
from multiprocessing import Pool, cpu_count
from tqdm import tqdm

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score

sys.path.insert(0, os.path.dirname(__file__))
from utils.preprocess import clean_text, load_and_merge_datasets, get_sample_dataset
from utils.evaluation import compute_metrics, plot_confusion_matrix, save_results_log

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(MODELS_DIR, exist_ok=True)


def parse_args():
    p = argparse.ArgumentParser(description="Train TF-IDF + Logistic Regression")
    p.add_argument("--fake", default=None, help="Path to Fake.csv")
    p.add_argument("--true", default=None, help="Path to True.csv")
    p.add_argument("--test-size", type=float, default=0.2, help="Test split fraction")
    p.add_argument("--max-features", type=int, default=50_000, help="TF-IDF max features")
    p.add_argument("--C", type=float, default=1.0, help="LR regularisation C")
    return p.parse_args()


def main():
    args = parse_args()

    # ── 1. Load data ──────────────────────────────────────────────────────────
    if args.fake and args.true:
        print(f"[ML] Loading real dataset: {args.fake}, {args.true}")
        df = load_and_merge_datasets(args.fake, args.true)
    else:
        print("[ML] Real dataset not provided — using synthetic sample for demonstration.")
        df = get_sample_dataset(n_samples=4000)

    print(f"[ML] Dataset shape: {df.shape}  |  Label distribution:\n{df['label'].value_counts()}")

    # ── 2. Clean text (parallelised across CPU cores) ─────────────────────────
    n_cores = max(1, cpu_count() - 1)
    print(f"[ML] Cleaning {len(df):,} texts using {n_cores} CPU cores …")
    texts_raw = df["text"].tolist()
    with Pool(processes=n_cores) as pool:
        cleaned = list(tqdm(pool.imap(clean_text, texts_raw, chunksize=256),
                            total=len(texts_raw), unit="doc", ncols=80))
    df["clean"] = cleaned

    # ── 3. Train / test split ─────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean"], df["label"], test_size=args.test_size, random_state=42, stratify=df["label"]
    )
    print(f"[ML] Train: {len(X_train)}  |  Test: {len(X_test)}")

    # ── 4. Build pipeline ─────────────────────────────────────────────────────
    # TF-IDF with character n-grams (1,2) captures morphological patterns;
    # combined with word n-grams it improves recall on creative misspellings.
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=args.max_features,
            ngram_range=(1, 2),           # unigrams + bigrams
            sublinear_tf=True,            # apply log(TF) to dampen very frequent terms
            min_df=2,                     # ignore terms appearing in <2 documents
            analyzer="word",
        )),
        ("lr", LogisticRegression(
            C=args.C,
            max_iter=1000,
            solver="lbfgs",
            class_weight="balanced",      # handles class imbalance automatically
            n_jobs=-1,
            random_state=42,
        )),
    ])

    # ── 5. Cross-validation ───────────────────────────────────────────────────
    print("[ML] Running 5-fold cross-validation …")
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring="f1_macro", n_jobs=-1)
    print(f"[ML] CV F1-macro: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # ── 6. Final train on full training set ───────────────────────────────────
    print("[ML] Training final model on full training set …")
    pipeline.fit(X_train, y_train)

    # ── 7. Evaluate ───────────────────────────────────────────────────────────
    y_pred = pipeline.predict(X_test)
    metrics = compute_metrics(y_test, y_pred, model_name="Logistic Regression")
    plot_confusion_matrix(y_test, y_pred, model_name="Logistic Regression")

    # ── 8. Save model ─────────────────────────────────────────────────────────
    model_path = os.path.join(MODELS_DIR, "ml_model.pkl")
    joblib.dump(pipeline, model_path)
    print(f"[ML] Model saved → {model_path}")

    # ── 9. Persist results log (append-friendly) ──────────────────────────────
    log_path = os.path.join(os.path.dirname(__file__), "logs", "training_results.json")
    import json
    existing = {}
    if os.path.exists(log_path):
        with open(log_path) as f:
            existing = json.load(f)
    existing["Logistic Regression"] = {k: float(v) for k, v in metrics.items()}
    with open(log_path, "w") as f:
        json.dump(existing, f, indent=2)
    print(f"[ML] Results appended → {log_path}")


if __name__ == "__main__":
    main()
