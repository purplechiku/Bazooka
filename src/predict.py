"""
Inference Module for Sentiment Analysis.

Loads the saved TF-IDF vectorizer and best trained classification model
to predict sentiment on new, unseen text inputs.

Features:
- Three-class prediction (Positive, Negative, Neutral)
- Hinglish code-mixed sentiment normalization
- Calibrated confidence scoring (Platt scaling for Linear SVM)
- Polarity score in [-1.0, +1.0]
"""

import os
import sys

# Ensure UTF-8 output encoding on Windows
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

import numpy as np
import joblib

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.preprocess import clean_text
from src.hinglish import normalize_hinglish, detect_hinglish

# Paths to saved model artifacts
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
MODEL_PATH = os.path.join(MODELS_DIR, "best_model.joblib")
VECTORIZER_PATH = os.path.join(MODELS_DIR, "tfidf_vectorizer.joblib")

_model = None
_vectorizer = None


def load_artifacts():
    """
    Loads and caches the model and vectorizer artifacts.
    """
    global _model, _vectorizer
    if _model is None or _vectorizer is None:
        if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
            raise FileNotFoundError(
                f"Model or vectorizer artifact not found.\n"
                f"Expected: {MODEL_PATH} and {VECTORIZER_PATH}\n"
                "Please run `python src/train.py` first to train and save the model."
            )
        _model = joblib.load(MODEL_PATH)
        _vectorizer = joblib.load(VECTORIZER_PATH)
    return _model, _vectorizer


def predict_sentiment(text: str, three_class: bool = False, neutral_threshold: float = 0.54) -> tuple[str, float]:
    """
    Predicts the sentiment of a given input text and computes confidence.

    Parameters
    ----------
    text : str
        Input review or sentence to classify.
    three_class : bool, default=False
        If True, returns 'Neutral' when prediction confidence is below neutral_threshold.
    neutral_threshold : float, default=0.54
        Confidence threshold below which a prediction is classified as Neutral.

    Returns
    -------
    tuple[str, float]
        (sentiment_label, confidence_score)
        where sentiment_label is 'Positive', 'Negative' (or 'Neutral')
        and confidence_score is between 0.0 and 1.0.
    """
    details = predict_sentiment_details(text, three_class=three_class, neutral_threshold=neutral_threshold)
    return details["label"], details["confidence"]


def predict_sentiment_details(text: str, three_class: bool = True, neutral_threshold: float = 0.54) -> dict:
    """
    Comprehensive inference returning label, confidence, polarity score,
    Hinglish detection info, and cleaned tokens.
    """
    if not isinstance(text, str) or not text.strip():
        return {
            "label": "Neutral",
            "confidence": 0.50,
            "polarity": 0.0,
            "is_hinglish": False,
            "normalized_text": "",
            "cleaned_text": ""
        }

    model, vectorizer = load_artifacts()

    # 1. Normalize Hinglish if detected
    normalized_text, is_hinglish = normalize_hinglish(text)

    # 2. Preprocess input text using the pipeline
    cleaned = clean_text(normalized_text)
    if not cleaned.strip():
        cleaned = normalized_text.lower().strip()

    # 3. Vectorize
    feat_vec = vectorizer.transform([cleaned])

    # 4. Predict probabilities / decision score
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(feat_vec)[0]
        # In sklearn, classes are usually ['negative', 'positive']
        pos_idx = 1 if len(probs) > 1 else 0
        prob_pos = float(probs[pos_idx])
    elif hasattr(model, "decision_function"):
        score = float(model.decision_function(feat_vec)[0])
        # Platt scaling (logistic sigmoid) mapping distance from margin to probability
        prob_pos = float(1.0 / (1.0 + np.exp(-score)))
    else:
        raw_pred = model.predict(feat_vec)[0]
        prob_pos = 1.0 if str(raw_pred).lower() == "positive" else 0.0

    prob_neg = 1.0 - prob_pos
    confidence = float(max(prob_pos, prob_neg))
    polarity = float((prob_pos - 0.5) * 2.0)  # Maps to [-1.0, +1.0]

    # 5. Determine Class Label (3-Class or 2-Class)
    if three_class and (0.50 - (neutral_threshold - 0.50) <= prob_pos <= neutral_threshold):
        label = "Neutral"
    else:
        label = "Positive" if prob_pos >= 0.50 else "Negative"

    return {
        "label": label,
        "confidence": round(confidence, 4),
        "prob_positive": round(prob_pos, 4),
        "prob_negative": round(prob_neg, 4),
        "polarity": round(polarity, 4),
        "is_hinglish": is_hinglish,
        "normalized_text": normalized_text,
        "cleaned_text": cleaned
    }


if __name__ == "__main__":
    test_cases = [
        "I loved it",
        "not good at all",
        "The movie was okay, nothing special, neither good nor bad.",
        "Bhai movie bilkul bakwas thi, total time waste!",
        "Acting bahut mast thi aur cinematography zabardast thi!",
        "The movie was not bad at all, actually quite entertaining!"
    ]

    print("=" * 60)
    print("Testing Extended Sentiment Predictor (3-Class & Hinglish):")
    print("=" * 60)
    for text in test_cases:
        res = predict_sentiment_details(text, three_class=True)
        h_tag = " [HINGLISH]" if res["is_hinglish"] else ""
        print(f"[{res['label'].upper()} ({res['confidence']*100:.1f}%)]{h_tag} -> \"{text}\"")
        if res["is_hinglish"]:
            print(f"   Normalized: \"{res['normalized_text']}\"")
