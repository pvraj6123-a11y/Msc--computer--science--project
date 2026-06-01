"""
app.py
------
Flask REST API + dashboard server for the Fake News Detection system.

Endpoints
---------
GET  /                        — Dashboard UI
POST /predict_ml              — Logistic Regression prediction
POST /predict_lstm            — BiLSTM prediction
POST /predict_bert            — DistilBERT prediction
POST /predict_all             — Runs all three and returns side-by-side
GET  /api/results             — Returns training metrics from log file
GET  /api/figures/<filename>  — Serves evaluation figures

Request body (JSON)
-------------------
    { "text": "The article text to classify …" }

Response (JSON)
---------------
    {
        "prediction": "FAKE" | "REAL",
        "confidence": 0.923,
        "model": "BERT",
        "cleaned_text": "…"
    }
"""

import os
import sys
import json
import logging

import joblib
import numpy as np
from typing import Optional
from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS

sys.path.insert(0, os.path.dirname(__file__))
from utils.preprocess import clean_text, clean_text_bert, texts_to_padded_sequences

# ─── Logging ─────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

app = Flask(__name__, template_folder="templates", static_folder="static")
CORS(app)  # allow cross-origin requests from any frontend

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
LOGS_DIR   = os.path.join(os.path.dirname(__file__), "logs")
MAX_SEQ_LEN = 300   # must match train_lstm.py

# ─── Lazy model cache ─────────────────────────────────────────────────────────
# Models are loaded on first request to keep server startup fast.
_cache: dict = {}


def load_ml_model():
    """Loads the TF-IDF + LR sklearn Pipeline (thread-safe via Flask dev server)."""
    if "ml" not in _cache:
        path = os.path.join(MODELS_DIR, "ml_model.pkl")
        if not os.path.exists(path):
            raise FileNotFoundError(f"ML model not found at {path}. Run train_ml.py first.")
        log.info("Loading ML model from %s", path)
        _cache["ml"] = joblib.load(path)
    return _cache["ml"]


def load_lstm_model():
    """Loads the BiLSTM Keras model and its tokenizer."""
    if "lstm" not in _cache:
        import tensorflow as tf  # type: ignore

        model_path = os.path.join(MODELS_DIR, "lstm_model.h5")
        tok_path   = os.path.join(MODELS_DIR, "lstm_tokenizer.pkl")

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"LSTM model not found at {model_path}. Run train_lstm.py first.")
        if not os.path.exists(tok_path):
            raise FileNotFoundError(f"LSTM tokenizer not found at {tok_path}. Run train_lstm.py first.")

        log.info("Loading LSTM model from %s", model_path)
        _cache["lstm"] = tf.keras.models.load_model(model_path)
        _cache["lstm_tok"] = joblib.load(tok_path)
    return _cache["lstm"], _cache["lstm_tok"]


def load_bert_model():
    """Loads the fine-tuned DistilBERT model and tokenizer."""
    if "bert" not in _cache:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        import torch

        bert_dir = os.path.join(MODELS_DIR, "bert_model")
        if not os.path.exists(bert_dir):
            raise FileNotFoundError(f"BERT model not found at {bert_dir}. Run train_bert.py first.")

        log.info("Loading BERT model from %s", bert_dir)
        _cache["bert_tok"]   = AutoTokenizer.from_pretrained(bert_dir)
        _cache["bert_model"] = AutoModelForSequenceClassification.from_pretrained(bert_dir)
        _cache["bert_model"].eval()
        _cache["bert_device"] = "cuda" if torch.cuda.is_available() else "cpu"
        _cache["bert_model"].to(_cache["bert_device"])
    return _cache["bert_model"], _cache["bert_tok"], _cache["bert_device"]


# ─── Helper: standard JSON error response ─────────────────────────────────────

def error_response(message: str, status: int = 500):
    return jsonify({"error": message}), status


def get_text_from_request() -> Optional[str]:
    """Extracts and validates the 'text' field from JSON or form data."""
    if request.is_json:
        data = request.get_json(silent=True) or {}
    else:
        data = request.form

    text = data.get("text", "").strip()
    return text if text else None


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    """Serves the main dashboard UI."""
    return render_template("index.html")


@app.route("/predict_ml", methods=["POST"])
def predict_ml():
    """
    Logistic Regression prediction endpoint.

    Applies TF-IDF + LR Pipeline directly to the cleaned text.
    Returns a calibrated probability via `predict_proba`.
    """
    text = get_text_from_request()
    if not text:
        return error_response("Field 'text' is required and must not be empty.", 400)

    try:
        pipeline   = load_ml_model()
        clean      = clean_text(text)
        prob_real  = float(pipeline.predict_proba([clean])[0][1])   # P(REAL)
        label      = "REAL" if prob_real >= 0.5 else "FAKE"
        confidence = prob_real if label == "REAL" else 1 - prob_real

        return jsonify({
            "prediction": label,
            "confidence": round(confidence, 4),
            "model": "Logistic Regression",
            "cleaned_text": clean[:300] + ("…" if len(clean) > 300 else ""),
        })

    except FileNotFoundError as e:
        return error_response(str(e), 503)
    except Exception:
        log.exception("Error in /predict_ml")
        return error_response("Prediction failed. Check server logs for details.", 500)


@app.route("/predict_lstm", methods=["POST"])
def predict_lstm():
    """
    BiLSTM prediction endpoint.

    Tokenises and pads the cleaned text using the saved Keras Tokenizer,
    then runs a forward pass through the saved BiLSTM model.
    """
    text = get_text_from_request()
    if not text:
        return error_response("Field 'text' is required and must not be empty.", 400)

    try:
        model, tokenizer = load_lstm_model()
        clean = clean_text(text, remove_stopwords=False, lemmatize=False)
        padded = texts_to_padded_sequences(tokenizer, [clean], max_len=MAX_SEQ_LEN)

        prob_real  = float(model.predict(padded, verbose=0)[0][0])
        label      = "REAL" if prob_real >= 0.5 else "FAKE"
        confidence = prob_real if label == "REAL" else 1 - prob_real

        return jsonify({
            "prediction": label,
            "confidence": round(confidence, 4),
            "model": "LSTM",
            "cleaned_text": clean[:300] + ("…" if len(clean) > 300 else ""),
        })

    except FileNotFoundError as e:
        return error_response(str(e), 503)
    except Exception:
        log.exception("Error in /predict_lstm")
        return error_response("Prediction failed. Check server logs for details.", 500)


@app.route("/predict_bert", methods=["POST"])
def predict_bert():
    """
    DistilBERT prediction endpoint.

    Tokenises using the HuggingFace AutoTokenizer, runs inference with
    torch.no_grad() for efficiency, and applies softmax to logits.
    """
    text = get_text_from_request()
    if not text:
        return error_response("Field 'text' is required and must not be empty.", 400)

    try:
        import torch

        model, tokenizer, device = load_bert_model()
        clean = clean_text_bert(text)

        enc = tokenizer(
            clean,
            max_length=256,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        input_ids      = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)

        with torch.no_grad():
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits

        probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
        label_id   = int(np.argmax(probs))
        label      = "REAL" if label_id == 1 else "FAKE"
        confidence = float(probs[label_id])

        return jsonify({
            "prediction": label,
            "confidence": round(confidence, 4),
            "model": "BERT (DistilBERT)",
            "cleaned_text": clean[:300] + ("…" if len(clean) > 300 else ""),
        })

    except FileNotFoundError as e:
        return error_response(str(e), 503)
    except Exception:
        log.exception("Error in /predict_bert")
        return error_response("Prediction failed. Check server logs for details.", 500)


@app.route("/predict_all", methods=["POST"])
def predict_all():
    """
    Runs all three models and returns a combined response.
    Useful for the comparison dashboard.
    """
    text = get_text_from_request()
    if not text:
        return error_response("Field 'text' is required and must not be empty.", 400)

    results = {}
    errors  = {}

    # ML model
    try:
        pipeline  = load_ml_model()
        clean     = clean_text(text)
        prob_real = float(pipeline.predict_proba([clean])[0][1])
        label     = "REAL" if prob_real >= 0.5 else "FAKE"
        conf      = prob_real if label == "REAL" else 1 - prob_real
        results["Logistic Regression"] = {"prediction": label, "confidence": round(conf, 4)}
    except Exception as e:
        errors["Logistic Regression"] = str(e)

    # LSTM model
    try:
        lstm_model, tokenizer = load_lstm_model()
        clean      = clean_text(text, remove_stopwords=False, lemmatize=False)
        padded     = texts_to_padded_sequences(tokenizer, [clean], max_len=MAX_SEQ_LEN)
        prob_real  = float(lstm_model.predict(padded, verbose=0)[0][0])
        label      = "REAL" if prob_real >= 0.5 else "FAKE"
        conf       = prob_real if label == "REAL" else 1 - prob_real
        results["LSTM"] = {"prediction": label, "confidence": round(conf, 4)}
    except Exception as e:
        errors["LSTM"] = str(e)

    # BERT model
    try:
        import torch
        bert_model, bert_tok, device = load_bert_model()
        clean = clean_text_bert(text)
        enc   = bert_tok(clean, max_length=256, padding="max_length", truncation=True, return_tensors="pt")
        with torch.no_grad():
            logits = bert_model(
                input_ids=enc["input_ids"].to(device),
                attention_mask=enc["attention_mask"].to(device),
            ).logits
        probs     = torch.softmax(logits, dim=-1).cpu().numpy()[0]
        label_id  = int(np.argmax(probs))
        label     = "REAL" if label_id == 1 else "FAKE"
        conf      = float(probs[label_id])
        results["BERT"] = {"prediction": label, "confidence": round(conf, 4)}
    except Exception as e:
        errors["BERT"] = str(e)

    return jsonify({"results": results, "errors": errors, "input_text": text[:200]})


@app.route("/api/results")
def api_results():
    """Returns training metrics from the log file."""
    log_path = os.path.join(LOGS_DIR, "training_results.json")
    if not os.path.exists(log_path):
        return jsonify({"error": "No results yet. Train the models first."}), 404
    with open(log_path) as f:
        data = json.load(f)
    return jsonify(data)


@app.route("/api/figures/<path:filename>")
def serve_figure(filename):
    """Serves PNG figures from static/figures/."""
    figures_dir = os.path.join(app.static_folder, "figures")
    return send_from_directory(figures_dir, filename)


@app.route("/health")
def health():
    return jsonify({"status": "ok"}), 200


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    log.info("Starting Fake News Detection API on port %d (debug=%s)", port, debug)
    app.run(host="0.0.0.0", port=port, debug=debug)
