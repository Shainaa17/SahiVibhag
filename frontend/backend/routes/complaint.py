"""Complaint letter generation API blueprint."""

from __future__ import annotations

from flask import Blueprint, Response, jsonify, request

from services.complaint_generation_service import (
    MINISTRY_REGISTRY,
    generate_complaint_letter,
    render_letter_pdf,
)

complaint_bp = Blueprint("complaint", __name__)


@complaint_bp.get("/api/ministries")
def list_ministries():
    return jsonify({
        "ministries": [
            {"label": label, **meta}
            for label, meta in sorted(MINISTRY_REGISTRY.items())
        ]
    })


@complaint_bp.post("/api/generate-letter")
def generate_letter_endpoint():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Invalid JSON payload."}), 400

    complaint_text = payload.get("complaint_text") or payload.get("text")
    predicted_ministry = payload.get("predicted_ministry")
    output_language = payload.get("output_language", "en")
    applicant = payload.get("applicant")

    if not isinstance(complaint_text, str):
        return jsonify({"error": "Field 'complaint_text' is required and must be a string."}), 400
    if not isinstance(predicted_ministry, str):
        return jsonify({"error": "Field 'predicted_ministry' is required and must be a string."}), 400

    try:
        result = generate_complaint_letter(
            complaint_text=complaint_text,
            predicted_ministry=predicted_ministry,
            output_language=str(output_language or "en"),
            applicant=applicant if isinstance(applicant, dict) else None,
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    return jsonify(result)


@complaint_bp.post("/api/generate-letter-pdf")
def generate_letter_pdf_endpoint():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Invalid JSON payload."}), 400

    letter_text = payload.get("letter_text")
    if not isinstance(letter_text, str) or not letter_text.strip():
        return jsonify({"error": "Field 'letter_text' is required."}), 400

    title = str(payload.get("title") or "SahiVibhag Complaint Draft").strip()
    pdf_bytes, font_source = render_letter_pdf(letter_text, title=title)
    return Response(
        pdf_bytes,
        mimetype="application/pdf",
        headers={
            "Content-Disposition": 'attachment; filename="sahivibhag_complaint_draft.pdf"',
            "X-PDF-Font-Source": font_source,
        },
    )
