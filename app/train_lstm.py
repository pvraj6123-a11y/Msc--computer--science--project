"""
train_lstm.py
-------------
Trains a Bidirectional LSTM model for fake-news detection.

Architecture rationale
----------------------
* Embedding → BiLSTM → GlobalMaxPool → Dense with Dropout
* Bidirectional captures both left→right and right→left context, which is
  crucial for understanding syntactic reversal common in misleading headlines.
* GlobalMaxPooling replaces a final LSTM hidden state because it retains
  the most salient feature across all timesteps (empirically +2–4% F1).
* Dropout (0.4) is applied after the pooling layer to prevent overfitting on
  smaller datasets.

Usage
-----
    python train_lstm.py
    python train_lstm.py --fake data/Fake.csv --true data/True.csv --epochs 10

Output
------
    models/lstm_model.h5
    models/lstm_tokenizer.pkl
    static/figures/cm_lstm.png
    static/figures/history_lstm.png
"""

import os
import sys
import argparse
import joblib
import numpy as np
from multiprocessing import Pool, cpu_count
from tqdm import tqdm
from functools import partial

sys.path.insert(0, os.path.dirname(__file__))
from utils.preprocess import (
    clean_text,
    load_and_merge_datasets,
    get_sample_dataset,
    build_lstm_tokenizer,
    texts_to_padded_sequences,
)
from utils.evaluation import (
    compute_metrics,
    plot_confusion_matrix,
    plot_training_history,
)

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(MODELS_DIR, exist_ok=True)

# Hyper-parameters (can be overridden via CLI)
MAX_VOCAB      = 20_000
MAX_SEQ_LEN    = 300
EMBED_DIM      = 128
LSTM_UNITS     = 128
DROPOUT        = 0.4
BATCH_SIZE     = 64
EPOCHS_DEFAULT = 8


def parse_args():
    p = argparse.ArgumentParser(description="Train BiLSTM model")
    p.add_argument("--fake",   default=None)
    p.add_argument("--true",   default=None)
    p.add_argument("--epochs", type=int, default=EPOCHS_DEFAULT)
    p.add_argument("--test-size", type=float, default=0.2)
    return p.parse_args()


def build_lstm_model(vocab_size: int, embed_dim: int, lstm_units: int, dropout: float):
    """
    Constructs the BiLSTM architecture.

    Input  : (batch, MAX_SEQ_LEN) integer token ids
    Output : sigmoid probability of being REAL (1)
    """
    import tensorflow as tf
    from tensorflow.keras import layers, models  # type: ignore

    inp = layers.Input(shape=(MAX_SEQ_LEN,), name="token_ids")

    # Trainable embedding — randomly initialised; GloVe can replace this
    x = layers.Embedding(vocab_size, embed_dim, mask_zero=True, name="embedding")(inp)

    # Bidirectional LSTM returns full sequence for pooling
    x = layers.Bidirectional(
        layers.LSTM(lstm_units, return_sequences=True, recurrent_dropout=0.1),
        name="bilstm",
    )(x)

    # GlobalMaxPool captures peak activation across time
    x = layers.GlobalMaxPooling1D(name="global_max_pool")(x)

    x = layers.Dense(64, activation="relu", name="dense_1")(x)
    x = layers.Dropout(dropout, name="dropout")(x)

    out = layers.Dense(1, activation="sigmoid", name="output")(x)

    model = models.Model(inputs=inp, outputs=out, name="BiLSTM_FakeNews")
    return model


def main():
    args = parse_args()

    import tensorflow as tf
    from sklearn.model_selection import train_test_split

    # ── 1. Load data ───────────────────────────────────────────────────────────
    if args.fake and args.true:
        df = load_and_merge_datasets(args.fake, args.true)
    else:
        print("[LSTM] Using synthetic dataset (provide --fake/--true for real data).")
        df = get_sample_dataset(n_samples=4000)

    print(f"[LSTM] Dataset shape: {df.shape}")

    # ── 2. Clean text (parallelised) ──────────────────────────────────────────
    # Keep stop-words for LSTM — the model learns discriminative weighting
    # via attention-like pooling, unlike BoW models.
    _clean_lstm = partial(clean_text, remove_stopwords=False, lemmatize=False)
    n_cores = max(1, cpu_count() - 1)
    print(f"[LSTM] Cleaning {len(df):,} texts using {n_cores} CPU cores …")
    with Pool(processes=n_cores) as pool:
        cleaned = list(tqdm(pool.imap(_clean_lstm, df["text"].tolist(), chunksize=256),
                            total=len(df), unit="doc", ncols=80))
    df["clean"] = cleaned

    # ── 3. Split ───────────────────────────────────────────────────────────────
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        df["clean"].tolist(), df["label"].tolist(),
        test_size=args.test_size, random_state=42, stratify=df["label"],
    )

    # ── 4. Tokenise & pad ──────────────────────────────────────────────────────
    print("[LSTM] Building vocabulary …")
    tokenizer = build_lstm_tokenizer(X_train_raw, num_words=MAX_VOCAB)

    X_train = texts_to_padded_sequences(tokenizer, X_train_raw, max_len=MAX_SEQ_LEN)
    X_test  = texts_to_padded_sequences(tokenizer, X_test_raw,  max_len=MAX_SEQ_LEN)
    y_train = np.array(y_train, dtype=np.float32)
    y_test  = np.array(y_test,  dtype=np.float32)

    vocab_size = min(MAX_VOCAB, len(tokenizer.word_index)) + 1
    print(f"[LSTM] Vocab size: {vocab_size}  |  Seq length: {MAX_SEQ_LEN}")

    # ── 5. Build & compile model ───────────────────────────────────────────────
    model = build_lstm_model(vocab_size, EMBED_DIM, LSTM_UNITS, DROPOUT)
    model.summary()

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    # ── 6. Callbacks ───────────────────────────────────────────────────────────
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, verbose=1
        ),
    ]

    # ── 7. Train ───────────────────────────────────────────────────────────────
    print(f"[LSTM] Training for up to {args.epochs} epochs …")
    history = model.fit(
        X_train, y_train,
        validation_split=0.1,
        epochs=args.epochs,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1,
    )

    # ── 8. Evaluate ────────────────────────────────────────────────────────────
    y_prob = model.predict(X_test, batch_size=BATCH_SIZE).squeeze()
    y_pred = (y_prob >= 0.5).astype(int)

    metrics = compute_metrics(y_test.astype(int), y_pred, model_name="LSTM")
    plot_confusion_matrix(y_test.astype(int), y_pred, model_name="LSTM")
    plot_training_history(history, model_name="LSTM")

    # ── 9. Save model & tokenizer ──────────────────────────────────────────────
    model_path = os.path.join(MODELS_DIR, "lstm_model.h5")
    model.save(model_path)
    print(f"[LSTM] Model saved → {model_path}")

    tok_path = os.path.join(MODELS_DIR, "lstm_tokenizer.pkl")
    joblib.dump(tokenizer, tok_path)
    print(f"[LSTM] Tokenizer saved → {tok_path}")

    # ── 10. Append to results log ──────────────────────────────────────────────
    import json
    log_path = os.path.join(os.path.dirname(__file__), "logs", "training_results.json")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    existing = {}
    if os.path.exists(log_path):
        with open(log_path) as f:
            existing = json.load(f)
    existing["LSTM"] = {k: float(v) for k, v in metrics.items()}
    with open(log_path, "w") as f:
        json.dump(existing, f, indent=2)
    print(f"[LSTM] Results appended → {log_path}")


if __name__ == "__main__":
    main()
