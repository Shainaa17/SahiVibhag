"""Public citizen feedback submission route (POST /api/feedback)."""

from __future__ import annotations

from flask import Blueprint, jsonify, request

from services.feedback_service import submit_feedback
from services.model_service import get_model_bundle

feedback_bp = Blueprint("feedback", __name__)


@feedback_bp.post("/api/feedback")
def post_feedback():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Invalid JSON payload."}), 400

    original_text = payload.get("original_text") or payload.get("text")
    predicted_ministry = payload.get("predicted_ministry")
    is_correct = payload.get("is_correct")

    if not isinstance(original_text, str):
        return jsonify({"error": "Field 'original_text' is required."}), 400
    if not isinstance(predicted_ministry, str):
        return jsonify({"error": "Field 'predicted_ministry' is required."}), 400
    if not isinstance(is_correct, bool):
        return jsonify({"error": "Field 'is_correct' must be a boolean."}), 400

    bundle = get_model_bundle()
    try:
        saved = submit_feedback(
            original_text=original_text,
            normalized_text=str(payload.get("normalized_text") or original_text),
            input_language=str(payload.get("input_language") or "unknown"),
            predicted_ministry=predicted_ministry,
            is_correct=is_correct,
            model_version=str(payload.get("model_version") or bundle.model_version),
            user_corrected_ministry=payload.get("user_corrected_ministry"),
            probabilities=payload.get("probabilities") if isinstance(payload.get("probabilities"), list) else [],
            decision_score=payload.get("decision_score"),
            user_note=payload.get("user_note"),
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    return jsonify(saved), 201
