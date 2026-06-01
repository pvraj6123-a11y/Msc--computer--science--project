"""
train_bert.py
-------------
Fine-tunes DistilBERT (a lighter, 97%-of-BERT-accuracy variant) for
binary fake-news classification.

Why DistilBERT?
---------------
* 40% smaller and 60% faster than BERT-base while retaining ~97% of its
  performance — ideal for academic projects where compute is limited.
* The HuggingFace `Trainer` API is used for clean, reproducible training
  with automatic mixed-precision and gradient accumulation support.

Usage
-----
    python train_bert.py                                 # synthetic data, CPU
    python train_bert.py --fake data/Fake.csv --true data/True.csv --epochs 3

Output
------
    models/bert_model/           — full HuggingFace model directory
    static/figures/cm_bert.png
    logs/training_results.json
"""

import os
import sys
import json
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from utils.preprocess import (
    clean_text_bert,
    load_and_merge_datasets,
    get_sample_dataset,
)
from utils.evaluation import compute_metrics, plot_confusion_matrix

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models", "bert_model")
LOGS_DIR   = os.path.join(os.path.dirname(__file__), "logs")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR,   exist_ok=True)

# DistilBERT is the recommended checkpoint for resource-constrained training.
# Swap to "bert-base-uncased" for maximum accuracy if GPU VRAM >= 16 GB.
BERT_CHECKPOINT = "distilbert-base-uncased"
MAX_LEN         = 256   # DistilBERT max is 512; 256 covers most headlines
BATCH_SIZE      = 16
EPOCHS_DEFAULT  = 3
LEARNING_RATE   = 2e-5  # standard BERT fine-tuning LR range: 1e-5 – 5e-5


def parse_args():
    p = argparse.ArgumentParser(description="Fine-tune DistilBERT for fake-news detection")
    p.add_argument("--fake",   default=None)
    p.add_argument("--true",   default=None)
    p.add_argument("--epochs", type=int, default=EPOCHS_DEFAULT)
    p.add_argument("--checkpoint", default=BERT_CHECKPOINT,
                   help="HuggingFace model checkpoint (default: distilbert-base-uncased)")
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--max-samples", type=int, default=None,
                   help="Cap dataset size (useful for quick smoke-tests)")
    return p.parse_args()


class FakeNewsDataset:
    """
    PyTorch Dataset wrapper for HuggingFace Trainer.

    Stores tokenised input_ids, attention_mask, and labels as a list of
    dicts so that the Trainer's default data collator works out of the box.
    """

    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels    = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: self.encodings[k][idx] for k in self.encodings}
        item["labels"] = int(self.labels[idx])
        return item


def compute_trainer_metrics(eval_pred):
    """
    Callback used by HuggingFace Trainer to compute metrics after each epoch.
    Returns accuracy and macro-F1.
    """
    from sklearn.metrics import accuracy_score, f1_score

    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc   = accuracy_score(labels, preds)
    f1    = f1_score(labels, preds, average="macro", zero_division=0)
    return {"accuracy": acc, "f1": f1}


def main():
    args = parse_args()

    import torch
    from transformers import (
        AutoTokenizer,
        AutoModelForSequenceClassification,
        TrainingArguments,
        Trainer,
        EarlyStoppingCallback,
    )
    from sklearn.model_selection import train_test_split

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[BERT] Using device: {device}")

    # ── 1. Load data ───────────────────────────────────────────────────────────
    if args.fake and args.true:
        df = load_and_merge_datasets(args.fake, args.true)
    else:
        print("[BERT] Using synthetic dataset (provide --fake/--true for real data).")
        df = get_sample_dataset(n_samples=2000)   # smaller — BERT is slower

    if args.max_samples:
        df = df.sample(n=min(args.max_samples, len(df)), random_state=42).reset_index(drop=True)

    print(f"[BERT] Dataset shape: {df.shape}")

    # ── 2. Minimal text cleaning (preserves casing for BERT) ──────────────────
    print("[BERT] Cleaning text …")
    df["clean"] = df["text"].apply(clean_text_bert)

    # ── 3. Split ───────────────────────────────────────────────────────────────
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        df["clean"].tolist(), df["label"].tolist(),
        test_size=args.test_size, random_state=42, stratify=df["label"],
    )

    # ── 4. Tokenise ────────────────────────────────────────────────────────────
    print(f"[BERT] Loading tokenizer: {args.checkpoint} …")
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)

    def tokenise(texts):
        return tokenizer(
            texts,
            max_length=MAX_LEN,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

    print("[BERT] Tokenising train/test sets …")
    train_enc = tokenise(X_train_raw)
    test_enc  = tokenise(X_test_raw)

    train_dataset = FakeNewsDataset(train_enc, y_train)
    test_dataset  = FakeNewsDataset(test_enc,  y_test)

    # ── 5. Load pre-trained model with classification head ────────────────────
    print(f"[BERT] Loading model: {args.checkpoint} …")
    model = AutoModelForSequenceClassification.from_pretrained(
        args.checkpoint,
        num_labels=2,
        id2label={0: "FAKE", 1: "REAL"},
        label2id={"FAKE": 0, "REAL": 1},
    )

    # ── 6. Training arguments ─────────────────────────────────────────────────
    training_args = TrainingArguments(
        output_dir=os.path.join(MODELS_DIR, "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        weight_decay=0.01,            # L2 regularisation
        warmup_ratio=0.1,             # linear LR warmup for first 10% of steps
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_dir=os.path.join(LOGS_DIR, "bert_logs"),
        logging_steps=50,
        fp16=torch.cuda.is_available(),  # mixed precision only on GPU
        report_to="none",             # disable W&B/TensorBoard by default
        dataloader_num_workers=0,     # safe default for macOS / Windows
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_trainer_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    # ── 7. Fine-tune ───────────────────────────────────────────────────────────
    print("[BERT] Fine-tuning …")
    trainer.train()

    # ── 8. Evaluate ────────────────────────────────────────────────────────────
    print("[BERT] Running final evaluation …")
    preds_output = trainer.predict(test_dataset)
    y_pred_logits = preds_output.predictions
    y_pred = np.argmax(y_pred_logits, axis=-1)

    metrics = compute_metrics(np.array(y_test), y_pred, model_name="BERT (DistilBERT)")
    plot_confusion_matrix(np.array(y_test), y_pred, model_name="BERT")

    # ── 9. Save model & tokenizer ──────────────────────────────────────────────
    model.save_pretrained(MODELS_DIR)
    tokenizer.save_pretrained(MODELS_DIR)
    print(f"[BERT] Model saved → {MODELS_DIR}")

    # ── 10. Append to results log ──────────────────────────────────────────────
    log_path = os.path.join(LOGS_DIR, "training_results.json")
    existing = {}
    if os.path.exists(log_path):
        with open(log_path) as f:
            existing = json.load(f)
    existing["BERT"] = {k: float(v) for k, v in metrics.items()}
    with open(log_path, "w") as f:
        json.dump(existing, f, indent=2)
    print(f"[BERT] Results appended → {log_path}")


if __name__ == "__main__":
    main()
