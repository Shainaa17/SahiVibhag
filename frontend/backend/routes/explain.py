"""Explainability API blueprint (POST /api/explain)."""

from __future__ import annotations

from flask import Blueprint, jsonify, request

from services.explainability_service import explain_prediction
from services.model_service import get_model_bundle

explain_bp = Blueprint("explain", __name__)


@explain_bp.post("/api/explain")
def explain():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Invalid JSON payload. Expected an object with a 'text' field."}), 400

    raw_text = payload.get("text")
    if raw_text is None or not isinstance(raw_text, str):
        return jsonify({"error": "Field 'text' is required and must be a string."}), 400

    lang = payload.get("language", "hi")
    if not isinstance(lang, str):
        lang = "hi"

    norm_method = str(payload.get("normalization_method", "language_aware")).strip().lower()
    if norm_method not in {"none", "transliteration", "language_aware"}:
        return jsonify({"error": "Invalid 'normalization_method'. Choose from: none, transliteration, language_aware."}), 400

    top_k = payload.get("top_k", 10)
    try:
        top_k = int(top_k)
    except (TypeError, ValueError):
        return jsonify({"error": "Field 'top_k' must be an integer between 1 and 50."}), 400
    top_k = max(1, min(50, top_k))

    bundle = get_model_bundle()
    try:
        prepared = bundle.prepare_input(raw_text, language=lang, normalization_method=norm_method)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    explanation = explain_prediction(bundle, prepared, top_k=top_k)
    return jsonify(explanation)
