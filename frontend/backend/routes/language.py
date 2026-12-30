"""Language detection and normalization API blueprint."""

from __future__ import annotations

from flask import Blueprint, jsonify, request

from services.language_detection_service import detect_script_and_language
from services.transliteration_service import normalize_text

language_bp = Blueprint("language", __name__)

VALID_METHODS = {"none", "transliteration", "language_aware"}
VALID_LANGS = {
    "auto": "auto",
    "hi": "hi",
    "pa": "pa",
    "hi-latn": "hi-Latn",
    "pa-latn": "pa-Latn",
    "mixed": "mixed",
    "en": "en",
}


@language_bp.post("/api/detect-language")
def detect_language_endpoint():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Invalid JSON payload. Expected an object with a 'text' field."}), 400

    raw_text = payload.get("text")
    if raw_text is None or not isinstance(raw_text, str):
        return jsonify({"error": "Field 'text' is required and must be a string."}), 400

    result = detect_script_and_language(raw_text)
    return jsonify(result)


@language_bp.post("/api/normalize")
def normalize_endpoint():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Invalid JSON payload. Expected an object with a 'text' field."}), 400

    raw_text = payload.get("text")
    if raw_text is None or not isinstance(raw_text, str):
        return jsonify({"error": "Field 'text' is required and must be a string."}), 400

    lang_raw = str(payload.get("language") or "auto").strip().lower()
    if lang_raw not in VALID_LANGS:
        return jsonify({"error": f"Unsupported language '{lang_raw}'."}), 400

    method = str(payload.get("method") or "language_aware").strip().lower()
    if method not in VALID_METHODS:
        return jsonify({"error": f"Unsupported normalization method '{method}'. Choose from: none, transliteration, language_aware."}), 400

    detection = detect_script_and_language(raw_text)
    target_lang = detection["detected_language"] if lang_raw == "auto" else VALID_LANGS[lang_raw]
    norm = normalize_text(raw_text, language=target_lang, method=method)

    return jsonify({
        **norm,
        "detection": detection,
    })
