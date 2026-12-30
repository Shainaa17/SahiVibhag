"""SahiVibhag 2.0 Flask API entry point."""

from __future__ import annotations

import sys
from pathlib import Path

from flask import Flask, jsonify, request
from flask_cors import CORS

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from db import init_db
from routes.admin import admin_bp
from routes.complaint import complaint_bp
from routes.explain import explain_bp
from routes.feedback import feedback_bp
from routes.language import language_bp
from services.model_registry_service import ensure_baseline_registered
from services.model_service import get_model_bundle


def create_app() -> Flask:
    app = Flask(__name__)
    CORS(app)

    # Eagerly initialize the shared model bundle and SQLite registry
    bundle = get_model_bundle()
    init_db()
    ensure_baseline_registered()

    @app.get("/api/health")
    def health():
        return jsonify({
            "status": "ok",
            "model": bundle.model_name,
            "model_version": bundle.model_version,
            "train_samples": bundle.n_train,
            "vocabulary_size": bundle.n_features,
            "classes": bundle.classes,
            "note": (
                "Fitted on hindi_train.csv at startup because no serialized "
                ".pkl/.joblib artifact exists in the repo."
            ),
        })

    @app.post("/api/predict")
    def predict():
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
            return jsonify({"error": "Invalid 'normalization_method'."}), 400

        try:
            prepared = bundle.prepare_input(raw_text, language=lang, normalization_method=norm_method)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        return jsonify(bundle.predict(prepared))

    app.register_blueprint(explain_bp)
    app.register_blueprint(language_bp)
    app.register_blueprint(complaint_bp)
    app.register_blueprint(feedback_bp)
    app.register_blueprint(admin_bp)
    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
