"""Single source of truth for loading and running the SahiVibhag ComplementNB classifier."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import ComplementNB

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_DIR.parents[1]
PROJECT_ROOT = REPO_ROOT / "UCS551_SahiVibhag"
PREPROC_DIR = PROJECT_ROOT / "04_preprocessing_notebook"
if str(PREPROC_DIR) not in sys.path:
    sys.path.insert(0, str(PREPROC_DIR))

from text_utils import clean_text, gurmukhi_to_devanagari, indic_tokenize
from services.language_detection_service import detect_script_and_language
from services.transliteration_service import normalize_text

TRAIN_CSV = PROJECT_ROOT / "02_processed_dataset" / "hindi_train.csv"
MODEL_NAME = "BoW + ComplementNB (alpha=1.0)"
MODEL_VERSION = "sahivibhag-cnb-v1.0"

SUPPORTED_LANGUAGES = {"auto", "hi", "pa", "hi-latn", "pa-latn", "mixed", "en"}
CANON_LANG = {
    "auto": "auto",
    "hi": "hi",
    "pa": "pa",
    "hi-latn": "hi-Latn",
    "pa-latn": "pa-Latn",
    "mixed": "mixed",
    "en": "en",
}


def tokenize_fn(text: str) -> list[str]:
    """Exact tokenizer matching UCS551 training pipeline."""
    return indic_tokenize(text, remove_stopwords=True, min_len=2)


@dataclass
class PreparedInput:
    raw_text: str
    selected_language: str
    detected_language: str
    effective_language: str
    cleaned_text: str
    model_input: str
    used_transliteration: bool
    normalization_method: str
    tokens: list[str]
    vector: Any  # scipy.sparse matrix (1, V)
    detection_info: dict[str, Any] = field(default_factory=dict)
    normalization_info: dict[str, Any] = field(default_factory=dict)


class ModelBundle:
    """Holds the fitted BoW vectorizer, ComplementNB classifier, and class metadata."""

    def __init__(self, train_csv: Path = TRAIN_CSV) -> None:
        self.train_csv = Path(train_csv)
        df = pd.read_csv(self.train_csv)
        self.classes: list[str] = sorted(df["ministry"].unique().tolist())
        self.class_to_idx: dict[str, int] = {c: i for i, c in enumerate(self.classes)}
        y = df["ministry"].map(self.class_to_idx).values

        self.vectorizer = CountVectorizer(
            tokenizer=tokenize_fn,
            token_pattern=None,
            ngram_range=(1, 2),
            min_df=2,
            max_features=20000,
        )
        X = self.vectorizer.fit_transform(df["text"].fillna(""))
        self.classifier = ComplementNB(alpha=1.0)
        self.classifier.fit(X, y)

        self.feature_names: np.ndarray = np.array(self.vectorizer.get_feature_names_out())
        self.n_features: int = int(len(self.feature_names))
        self.n_train: int = int(len(df))
        self.model_name: str = MODEL_NAME
        self.model_version: str = MODEL_VERSION

    def prepare_input(
        self,
        raw_text: str,
        language: str = "hi",
        normalization_method: str = "language_aware",
    ) -> PreparedInput:
        """Validate, detect script/language, normalize/transliterate, tokenize, and vectorize."""
        text = str(raw_text or "").strip()
        lang_key = str(language or "hi").strip().lower()
        selected_lang = CANON_LANG.get(lang_key, "hi")

        if len(text) < 10:
            raise ValueError("Please enter at least 10 characters of text.")

        detection = detect_script_and_language(text)
        detected = detection["detected_language"]

        # Resolve effective language (manual override wins; auto uses detected)
        if selected_lang == "auto":
            effective_lang = detected
        elif selected_lang == "hi" and detected in ("pa", "hi-Latn", "pa-Latn", "mixed"):
            # Backward compatibility for Phase 0/1 callers that pass default "hi"
            effective_lang = detected
        else:
            effective_lang = selected_lang

        # Clean HTML, URLs, datelines, signatures, and explicit ministry names
        cleaned = clean_text("", text, mask_ministry=True, mask_minister=False, max_sentences=10)

        used_transliteration = False
        norm_info: dict[str, Any]
        if effective_lang == "pa":
            model_input = gurmukhi_to_devanagari(cleaned)
            used_transliteration = True
            norm_info = {
                "original_text": cleaned,
                "normalized_text": model_input,
                "method": "gurmukhi_to_devanagari",
                "language": "pa",
                "mapped_tokens": 0,
                "phonetic_fallback_tokens": 0,
                "preserved_entities": 0,
            }
        elif effective_lang in ("hi-Latn", "pa-Latn", "mixed", "en"):
            norm_info = normalize_text(cleaned, language=effective_lang, method=normalization_method)
            model_input = norm_info["normalized_text"]
            used_transliteration = normalization_method != "none"
        else:
            # Native Devanagari Hindi (exact Phase 0/1 path)
            model_input = cleaned
            norm_info = {
                "original_text": cleaned,
                "normalized_text": model_input,
                "method": "native_devanagari",
                "language": "hi",
                "mapped_tokens": 0,
                "phonetic_fallback_tokens": 0,
                "preserved_entities": 0,
            }

        tokens = tokenize_fn(model_input)
        if not tokens:
            raise ValueError("No valid Indic tokens remained after preprocessing and stopword removal.")

        vector = self.vectorizer.transform([model_input])
        return PreparedInput(
            raw_text=text,
            selected_language=selected_lang,
            detected_language=detected,
            effective_language=effective_lang,
            cleaned_text=cleaned,
            model_input=model_input,
            used_transliteration=used_transliteration,
            normalization_method=norm_info["method"],
            tokens=tokens,
            vector=vector,
            detection_info=detection,
            normalization_info=norm_info,
        )

    def predict(self, prepared: PreparedInput) -> dict[str, Any]:
        """Run inference on a PreparedInput using the exact ComplementNB pipeline."""
        jll = self.classifier._joint_log_likelihood(prepared.vector)[0]
        probs = self.classifier.predict_proba(prepared.vector)[0]
        order = np.argsort(jll)[::-1]
        top_idx = int(order[0])

        probabilities = [
            {
                "ministry": self.classes[int(i)],
                "probability": round(float(probs[int(i)]), 4),
                "decision_score": round(float(jll[int(i)]), 4),
            }
            for i in order
        ]

        return {
            "predicted_ministry": self.classes[top_idx],
            "confidence": round(float(probs[top_idx]), 4),
            "decision_score": round(float(jll[top_idx]), 4),
            "probabilities": probabilities,
            "detected_language": prepared.detected_language,
            "effective_language": prepared.effective_language,
            "selected_language": prepared.selected_language,
            "used_transliteration": prepared.used_transliteration,
            "normalization_method": prepared.normalization_method,
            "normalized_text": prepared.model_input,
            "original_text": prepared.raw_text,
            "detection_info": prepared.detection_info,
            "token_count": len(prepared.tokens),
            "model": self.model_name,
            "model_version": self.model_version,
            "score_calibration": "uncalibrated",
        }


_DEFAULT_BUNDLE: ModelBundle | None = None


def get_model_bundle() -> ModelBundle:
    """Lazy singleton accessor for the production ComplementNB model bundle."""
    global _DEFAULT_BUNDLE
    if _DEFAULT_BUNDLE is None:
        _DEFAULT_BUNDLE = ModelBundle()
    return _DEFAULT_BUNDLE
