"""
utils/preprocess.py
-------------------
Centralised text-preprocessing utilities shared across all three model
pipelines (Logistic Regression / TF-IDF, LSTM, BERT).

Design decisions
----------------
* A single `clean_text` function is used for all models so that identical
  raw text always yields identical cleaned text, ensuring fair comparison.
* LSTM tokenisation is wrapped here so that the same Keras Tokenizer
  object (fitted during training) can be serialised and reloaded for
  inference in the Flask API.
* BERT preprocessing is thin — the HuggingFace tokenizer handles
  sub-word splitting; we only apply minimal cleaning to avoid removing
  meaningful casing that BERT was pre-trained on.
"""

import re
import string
import nltk
import numpy as np

# Download required NLTK data (silent if already present)
for resource in ["stopwords", "punkt", "wordnet"]:
    try:
        nltk.data.find(f"corpora/{resource}")
    except LookupError:
        nltk.download(resource, quiet=True)

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

STOP_WORDS = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()


# ─────────────────────────────────────────────────────────────────────────────
# 1. Universal text cleaner
# ─────────────────────────────────────────────────────────────────────────────

def clean_text(text: str, remove_stopwords: bool = True, lemmatize: bool = True) -> str:
    """
    Cleans raw news text for ML / LSTM pipelines.

    Steps
    -----
    1. Lowercase
    2. Remove URLs
    3. Remove HTML tags
    4. Remove punctuation and digits
    5. Collapse whitespace
    6. Optionally remove stop-words
    7. Optionally lemmatize

    Parameters
    ----------
    text : str
        Raw article text.
    remove_stopwords : bool
        Strip English stop-words (default True).
    lemmatize : bool
        Apply WordNet lemmatization (default True).

    Returns
    -------
    str
        Cleaned string.
    """
    if not isinstance(text, str):
        return ""

    # 1. Lowercase
    text = text.lower()

    # 2. Remove URLs
    text = re.sub(r"http\S+|www\.\S+", " ", text)

    # 3. Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # 4. Remove punctuation and digits
    text = text.translate(str.maketrans("", "", string.punctuation + string.digits))

    # 5. Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()

    # 6. Tokenise → filter stop-words → lemmatize
    tokens = text.split()
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOP_WORDS]
    if lemmatize:
        tokens = [lemmatizer.lemmatize(t) for t in tokens]

    return " ".join(tokens)


def clean_text_bert(text: str) -> str:
    """
    Lightweight cleaner for BERT — preserves casing and most punctuation
    so that BERT's pre-trained embeddings remain valid.

    Only removes URLs, HTML tags, and collapses whitespace.
    """
    if not isinstance(text, str):
        return ""

    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


# ─────────────────────────────────────────────────────────────────────────────
# 2. LSTM helpers
# ─────────────────────────────────────────────────────────────────────────────

def build_lstm_tokenizer(texts, num_words: int = 20_000):
    """
    Fits and returns a Keras Tokenizer on the supplied corpus.

    Parameters
    ----------
    texts : list[str]
        Pre-cleaned text strings.
    num_words : int
        Maximum vocabulary size (keeps top-N by frequency).

    Returns
    -------
    keras.preprocessing.text.Tokenizer
    """
    # Import here to avoid TF overhead at module import time
    from tensorflow.keras.preprocessing.text import Tokenizer  # type: ignore

    tok = Tokenizer(num_words=num_words, oov_token="<OOV>")
    tok.fit_on_texts(texts)
    return tok


def texts_to_padded_sequences(tokenizer, texts, max_len: int = 300):
    """
    Converts a list of cleaned strings to a zero-padded integer matrix.

    Parameters
    ----------
    tokenizer : Keras Tokenizer (already fitted)
    texts : list[str]
    max_len : int
        Sequence length after padding / truncation.

    Returns
    -------
    np.ndarray of shape (n_samples, max_len)
    """
    from tensorflow.keras.preprocessing.sequence import pad_sequences  # type: ignore

    seqs = tokenizer.texts_to_sequences(texts)
    return pad_sequences(seqs, maxlen=max_len, padding="post", truncating="post")


# ─────────────────────────────────────────────────────────────────────────────
# 3. BERT helpers
# ─────────────────────────────────────────────────────────────────────────────

def bert_encode(texts, tokenizer, max_len: int = 256):
    """
    Encodes a list of strings using a HuggingFace tokenizer.

    Returns a dict with keys ``input_ids`` and ``attention_mask``,
    each a numpy array of shape (n_samples, max_len).

    Parameters
    ----------
    texts : list[str]
    tokenizer : transformers PreTrainedTokenizer
    max_len : int
        Maximum token length (BERT supports up to 512).
    """
    encoding = tokenizer(
        list(texts),
        max_length=max_len,
        padding="max_length",
        truncation=True,
        return_tensors="np",
    )
    return {
        "input_ids": encoding["input_ids"],
        "attention_mask": encoding["attention_mask"],
    }


# ─────────────────────────────────────────────────────────────────────────────
# 4. Dataset loader
# ─────────────────────────────────────────────────────────────────────────────

def load_and_merge_datasets(fake_path: str, true_path: str):
    """
    Loads the standard Kaggle Fake-News dataset (two CSVs) and returns a
    single shuffled DataFrame with columns [text, label].

    Label encoding: FAKE → 0, REAL → 1

    Parameters
    ----------
    fake_path : str
        Path to Fake.csv
    true_path : str
        Path to True.csv
    """
    import pandas as pd

    fake_df = pd.read_csv(fake_path)
    true_df = pd.read_csv(true_path)

    # Combine title + text for richer features
    fake_df["text"] = fake_df.get("title", "").fillna("") + " " + fake_df.get("text", "").fillna("")
    true_df["text"] = true_df.get("title", "").fillna("") + " " + true_df.get("text", "").fillna("")

    fake_df["label"] = 0  # FAKE
    true_df["label"] = 1  # REAL

    df = pd.concat([fake_df[["text", "label"]], true_df[["text", "label"]]], ignore_index=True)

    # Shuffle with fixed seed for reproducibility
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    return df


def get_sample_dataset(n_samples: int = 2000):
    """
    Generates a small synthetic dataset for smoke-testing when the real
    Kaggle files are not available.

    Returns a DataFrame with columns [text, label].
    """
    import pandas as pd
    import random

    random.seed(42)
    np.random.seed(42)

    fake_phrases = [
        "shocking revelation government hiding truth",
        "scientists baffled by mysterious phenomenon",
        "leaked documents expose secret agenda",
        "celebrity in danger unnamed sources confirm",
        "miracle cure doctors dont want you to know",
        "election fraud massive cover up revealed",
        "aliens spotted world leaders meet secretly",
        "banks collapse economy in free fall experts warn",
    ]
    real_phrases = [
        "parliament passed new legislation on climate",
        "central bank raises interest rates by basis points",
        "scientists publish peer reviewed study in journal",
        "government announces infrastructure spending plan",
        "supreme court rules on constitutional challenge",
        "quarterly earnings report released by company",
        "diplomatic talks resume between foreign ministers",
        "university researchers develop new medical treatment",
    ]

    records = []
    for _ in range(n_samples // 2):
        t = " ".join(random.choices(fake_phrases, k=random.randint(3, 8)))
        records.append({"text": t, "label": 0})
    for _ in range(n_samples // 2):
        t = " ".join(random.choices(real_phrases, k=random.randint(3, 8)))
        records.append({"text": t, "label": 1})

    df = pd.DataFrame(records).sample(frac=1, random_state=42).reset_index(drop=True)
    return df
