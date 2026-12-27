import sys
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import ComplementNB

REPO_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = REPO_ROOT / "UCS551_SahiVibhag"
sys.path.insert(0, str(PROJECT_ROOT / "04_preprocessing_notebook"))

from text_utils import clean_text, detect_language, gurmukhi_to_devanagari, indic_tokenize

TRAIN_CSV = PROJECT_ROOT / "02_processed_dataset" / "hindi_train.csv"


def tokenize_fn(text):
    return indic_tokenize(text, remove_stopwords=True, min_len=2)


def load_model():
    df = pd.read_csv(TRAIN_CSV)
    classes = sorted(df["ministry"].unique().tolist())
    c2i = {c: i for i, c in enumerate(classes)}
    y = df["ministry"].map(c2i).values
    vec = CountVectorizer(
        tokenizer=tokenize_fn,
        token_pattern=None,
        ngram_range=(1, 2),
        min_df=2,
        max_features=20000,
    )
    X = vec.fit_transform(df["text"].fillna(""))
    clf = ComplementNB(alpha=1.0)
    clf.fit(X, y)
    return vec, clf, classes, len(df)


app = Flask(__name__)
CORS(app)
VEC, CLF, CLASSES, N_TRAIN = load_model()


@app.get("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "model": "BoW + ComplementNB (alpha=1.0)",
        "train_samples": N_TRAIN,
        "classes": CLASSES,
        "note": "Fitted on hindi_train.csv at startup because no serialized .pkl/.joblib artifact exists in the repo.",
    })


@app.post("/api/predict")
def predict():
    payload = request.get_json(silent=True) or {}
    raw_text = str(payload.get("text") or "").strip()
    lang = str(payload.get("language") or "hi").lower()

    if len(raw_text) < 10:
        return jsonify({"error": "Please enter at least 10 characters of Hindi or Punjabi text."}), 400

    detected = detect_language(raw_text)
    cleaned = clean_text("", raw_text, mask_ministry=True, mask_minister=False, max_sentences=10)
    used_transliteration = False
    model_input = cleaned
    if lang == "pa" or detected == "pa":
        model_input = gurmukhi_to_devanagari(cleaned)
        used_transliteration = True

    tokens = tokenize_fn(model_input)
    if not tokens:
        return jsonify({"error": "No valid Indic tokens remained after preprocessing and stopword removal."}), 400

    X_in = VEC.transform([model_input])
    probs = CLF.predict_proba(X_in)[0]
    order = np.argsort(probs)[::-1]
    top_idx = int(order[0])

    top_classes = [
        {"ministry": CLASSES[int(i)], "probability": round(float(probs[int(i)]), 4)}
        for i in order
    ]

    return jsonify({
        "predicted_ministry": CLASSES[top_idx],
        "confidence": round(float(probs[top_idx]), 4),
        "probabilities": top_classes,
        "detected_language": detected,
        "selected_language": lang,
        "used_transliteration": used_transliteration,
        "token_count": len(tokens),
        "model": "BoW + ComplementNB (alpha=1.0)",
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
