# Comparative Fake News Detection System
### MSc Machine Learning Project — Logistic Regression · BiLSTM · DistilBERT

---

## Project Structure

```
app/
├── app.py                    ← Flask API + dashboard server
├── train_ml.py               ← Train TF-IDF + Logistic Regression
├── train_lstm.py             ← Train Bidirectional LSTM
├── train_bert.py             ← Fine-tune DistilBERT
├── generate_comparison.py    ← Produce comparison chart after training
├── requirements.txt
│
├── utils/
│   ├── preprocess.py         ← Shared text cleaning, tokenisation, BERT encoding
│   └── evaluation.py         ← Metrics, confusion matrix, comparison plots
│
├── models/                   ← Saved model artefacts (created after training)
│   ├── ml_model.pkl
│   ├── lstm_model.h5
│   ├── lstm_tokenizer.pkl
│   └── bert_model/
│
├── notebooks/
│   └── fake_news_detection.ipynb   ← Interactive walkthrough
│
├── data/                     ← Place Fake.csv and True.csv here
├── logs/
│   └── training_results.json       ← Auto-generated metrics log
├── static/
│   ├── css/style.css
│   ├── js/app.js
│   └── figures/              ← Auto-generated evaluation plots
└── templates/
    └── index.html
```

---

## Setup

### 1. Create Python environment

```bash
python3 -m venv venv
source venv/bin/activate        # macOS / Linux
# venv\Scripts\activate         # Windows
```

### 2. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Download NLTK data (first run only)

```python
import nltk
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('wordnet')
```

---

## Dataset

Download the **Fake News Detection** dataset from Kaggle:  
[https://www.kaggle.com/clmentbisaillon/fake-and-real-news-dataset](https://www.kaggle.com/clmentbisaillon/fake-and-real-news-dataset)

Place `Fake.csv` and `True.csv` in the `data/` directory.

> **No dataset?** All training scripts fall back to a built-in synthetic dataset
> so you can test the full pipeline immediately.

---

## Training

Run each script independently. Pass `--fake` and `--true` for real data.

```bash
# 1. Logistic Regression (fast — ~2–3 min on CPU with real dataset)
python train_ml.py --fake data/Fake.csv --true data/True.csv

# 2. BiLSTM (moderate — ~5–10 min on CPU)
python train_lstm.py --fake data/Fake.csv --true data/True.csv --epochs 10

# 3. DistilBERT (slow — ~20 min GPU / ~30–60 min CPU)
#    Add --max-samples 5000 for a quick smoke-test run (~5 min on CPU)
python train_bert.py --fake data/Fake.csv --true data/True.csv --epochs 3
python train_bert.py --fake data/Fake.csv --true data/True.csv --epochs 3 --max-samples 5000

# 4. Generate comparison chart (run after all three models are trained)
python generate_comparison.py
```

> **Tip:** Use the venv Python to ensure all dependencies resolve correctly:
> ```bash
> venv/bin/python train_ml.py --fake data/Fake.csv --true data/True.csv
> venv/bin/python train_lstm.py --fake data/Fake.csv --true data/True.csv --epochs 10
> venv/bin/python train_bert.py --fake data/Fake.csv --true data/True.csv --epochs 3 --max-samples 5000
> venv/bin/python generate_comparison.py
> ```

Models are saved to `models/`. Training metrics are appended to `logs/training_results.json`.

---

## Running the API & Dashboard

```bash
PORT=5001 venv/bin/python app.py              # development
FLASK_DEBUG=1 PORT=5001 venv/bin/python app.py  # with live-reload
venv/bin/gunicorn -w 2 -b 0.0.0.0:5001 app:app  # production
```

Open **http://localhost:5001** in your browser.

> **macOS tip:** To free port 5000, go to System Settings → General → AirDrop & Handoff → disable AirPlay Receiver.

---

## API Endpoints

| Method | Endpoint        | Description                        |
|--------|-----------------|------------------------------------|
| POST   | `/predict_ml`   | Logistic Regression prediction     |
| POST   | `/predict_lstm` | BiLSTM prediction                  |
| POST   | `/predict_bert` | DistilBERT prediction              |
| POST   | `/predict_all`  | All three models in one request    |
| GET    | `/api/results`  | Training metrics JSON              |
| GET    | `/health`       | Health check                       |

### Request body (JSON)
```json
{ "text": "Your article text here …" }
```

### Response
```json
{
  "prediction": "FAKE",
  "confidence": 0.923,
  "model": "Logistic Regression",
  "cleaned_text": "shocking government hiding …"
}
```

---

## Notebook

```bash
cd notebooks
jupyter notebook fake_news_detection.ipynb
```

The notebook covers EDA, full training for all three models, and final comparison.

---



## Architecture Overview

### Logistic Regression
- TF-IDF vectorisation (unigrams + bigrams, 50k features, sublinear TF)
- L2-regularised Logistic Regression (`class_weight='balanced'`)
- 5-fold cross-validation

### BiLSTM
- Embedding (128-dim, trainable) → Bidirectional LSTM (128 units) → GlobalMaxPool
- Dropout (0.4) → Dense(64, relu) → Dense(1, sigmoid)
- Early stopping + ReduceLROnPlateau

### DistilBERT
- `distilbert-base-uncased` fine-tuned for binary classification
- HuggingFace Trainer API with warmup, weight decay, early stopping
- Mixed precision on GPU (`fp16=True`)

---

## Dependencies

See `requirements.txt`. Key versions:
- Python ≥ 3.10
- TensorFlow 2.16
- PyTorch 2.3
- HuggingFace Transformers 4.41
- Scikit-learn 1.4
- Flask 3.0
