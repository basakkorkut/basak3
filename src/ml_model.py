import os
from typing import List, Tuple, Optional, Dict

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from collections import Counter
from sklearn.metrics import accuracy_score
import csv


MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "model.joblib")


def _read_training_csv(csv_path: str) -> Tuple[List[str], List[str]]:
    texts: List[str] = []
    labels: List[str] = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        for row in rd:
            t = (row.get("text") or "").strip()
            y = (row.get("label") or "").strip()
            if not t or not y:
                continue
            texts.append(t)
            labels.append(y)
    return texts, labels


def train_model(csv_path: str = None, model_out_path: str = None) -> Dict:
    csv_path = csv_path or os.path.join(os.path.dirname(__file__), "..", "data", "train_sentences.csv")
    model_out_path = model_out_path or MODEL_PATH

    X, y = _read_training_csv(csv_path)
    if not X:
        raise ValueError("No training rows in CSV")

    counts = Counter(y)
    min_class = min(counts.values()) if counts else 0

    # If classes are highly imbalanced or very small, avoid stratification and test split
    if len(set(y)) < 2 or min_class < 2 or len(X) < 5:
        X_train, y_train = X, y
        X_test, y_test = [], []
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

    clf = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=50000, lowercase=True)),
        ("lr", LogisticRegression(max_iter=200, n_jobs=None))
    ])

    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test) if X_test else []
    acc = accuracy_score(y_test, y_pred) if y_pred else 1.0

    os.makedirs(os.path.dirname(model_out_path), exist_ok=True)
    joblib.dump(clf, model_out_path)

    return {"ok": True, "accuracy": float(acc), "path": os.path.abspath(model_out_path), "n_train": len(X_train), "n_test": len(X_test)}


_MODEL_CACHE: Optional[Pipeline] = None


def load_model(model_path: str = None) -> Optional[Pipeline]:
    global _MODEL_CACHE
    model_path = model_path or MODEL_PATH
    if _MODEL_CACHE is not None:
        return _MODEL_CACHE
    if not os.path.exists(model_path):
        return None
    _MODEL_CACHE = joblib.load(model_path)
    return _MODEL_CACHE


def predict_label(text: str, model_path: str = None) -> Optional[str]:
    if not text:
        return None
    model = load_model(model_path)
    if model is None:
        return None
    try:
        pred = model.predict([text])[0]
        return str(pred)
    except Exception:
        return None



