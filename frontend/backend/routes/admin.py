"""Protected admin & active learning API routes.

Security:
  - All endpoints require header `X-Admin-Token` matching env var `SAHIVIBHAG_ADMIN_TOKEN`.
  - No hardcoded admin credentials are shipped in source code.
  - If `SAHIVIBHAG_ADMIN_TOKEN` is unset, privileged endpoints fail closed with 403.
"""

from __future__ import annotations

import hmac
import os
from functools import wraps

from flask import Blueprint, jsonify, request

from services.active_learning_service import rank_uncertain_samples
from services.feedback_service import get_feedback_analytics, list_feedback, review_feedback
from services.model_registry_service import (
    create_feedback_dataset_version,
    list_models,
    promote_model,
    rollback_model,
    train_and_evaluate_candidate,
)

admin_bp = Blueprint("admin", __name__)


def require_admin(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        expected = os.environ.get("SAHIVIBHAG_ADMIN_TOKEN", "")
        if not expected:
            return jsonify({
                "error": (
                    "Admin API is disabled because SAHIVIBHAG_ADMIN_TOKEN is not configured "
                    "in the server environment. Set SAHIVIBHAG_ADMIN_TOKEN to enable review "
                    "and model management endpoints."
                )
            }), 403
        provided = request.headers.get("X-Admin-Token", "")
        if not hmac.compare_digest(provided, expected):
            return jsonify({"error": "Unauthorized: invalid or missing X-Admin-Token header."}), 401
        return fn(*args, **kwargs)
    return wrapper


@admin_bp.get("/api/admin/analytics")
@require_admin
def admin_analytics():
    return jsonify(get_feedback_analytics())


@admin_bp.get("/api/admin/feedback")
@require_admin
def admin_list_feedback():
    status = request.args.get("status")
    limit = request.args.get("limit", 100)
    return jsonify({"items": list_feedback(status=status, limit=limit)})


@admin_bp.get("/api/admin/review-queue")
@require_admin
def admin_review_queue():
    items = list_feedback(status="pending", limit=200)
    return jsonify({"items": items, "count": len(items)})


@admin_bp.post("/api/admin/review")
@require_admin
def admin_review():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Invalid JSON payload."}), 400
    fid = payload.get("feedback_id")
    action = payload.get("action")
    reviewer_id = str(payload.get("reviewer_id") or request.headers.get("X-Reviewer-Id") or "admin")
    try:
        res = review_feedback(
            feedback_id=str(fid or ""),
            action=str(action or ""),
            reviewer_id=reviewer_id,
            final_label=payload.get("final_label"),
            review_notes=payload.get("review_notes"),
        )
    except KeyError as exc:
        return jsonify({"error": str(exc)}), 404
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(res)


@admin_bp.get("/api/admin/active-learning/uncertainty")
@require_admin
def admin_uncertainty():
    strategy = request.args.get("strategy", "entropy")
    top_k = int(request.args.get("top_k", 20))
    pending = list_feedback(status="pending", limit=500)
    selected = rank_uncertain_samples(pending, strategy=strategy, top_k=top_k)
    return jsonify({"strategy": strategy, "count": len(selected), "items": selected})


@admin_bp.post("/api/admin/datasets/create")
@require_admin
def admin_create_dataset():
    payload = request.get_json(silent=True) or {}
    desc = str(payload.get("description") or "Approved feedback snapshot")
    return jsonify(create_feedback_dataset_version(description=desc)), 201


@admin_bp.post("/api/admin/models/train")
@require_admin
def admin_train_model():
    payload = request.get_json(silent=True) or {}
    ds_ver = payload.get("dataset_version")
    if not isinstance(ds_ver, str) or not ds_ver.strip():
        return jsonify({"error": "Field 'dataset_version' is required."}), 400
    alpha = float(payload.get("alpha", 1.0))
    try:
        res = train_and_evaluate_candidate(dataset_version=ds_ver.strip(), alpha=alpha)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(res), 201


@admin_bp.get("/api/admin/models")
@require_admin
def admin_list_models():
    return jsonify({"models": list_models()})


@admin_bp.post("/api/admin/models/promote")
@require_admin
def admin_promote_model():
    payload = request.get_json(silent=True) or {}
    ver = payload.get("model_version")
    if not isinstance(ver, str) or not ver.strip():
        return jsonify({"error": "Field 'model_version' is required."}), 400
    reviewer = str(payload.get("reviewer_id") or request.headers.get("X-Reviewer-Id") or "admin")
    reason = str(payload.get("reason") or "")
    try:
        res = promote_model(ver.strip(), reviewer_id=reviewer, reason=reason)
    except KeyError as exc:
        return jsonify({"error": str(exc)}), 404
    return jsonify(res)


@admin_bp.post("/api/admin/models/rollback")
@require_admin
def admin_rollback_model():
    payload = request.get_json(silent=True) or {}
    reviewer = str(payload.get("reviewer_id") or request.headers.get("X-Reviewer-Id") or "admin")
    reason = str(payload.get("reason") or "manual rollback")
    try:
        res = rollback_model(reviewer_id=reviewer, reason=reason)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(res)
