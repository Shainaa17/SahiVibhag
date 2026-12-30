"""Structured feedback collection, deduplication, and analytics service."""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from db import get_connection, init_db
from services.active_learning_service import compute_uncertainty_metrics
from services.complaint_generation_service import MINISTRY_REGISTRY

VALID_MINISTRIES = set(MINISTRY_REGISTRY.keys())
VALID_REVIEW_ACTIONS = {"approve", "reject", "correct"}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _text_hash(text: str, model_version: str) -> str:
    payload = f"{model_version}||{' '.join(text.lower().split())}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def submit_feedback(
    original_text: str,
    normalized_text: str,
    input_language: str,
    predicted_ministry: str,
    is_correct: bool,
    model_version: str,
    user_corrected_ministry: str | None = None,
    probabilities: list[dict[str, Any]] | None = None,
    decision_score: float | None = None,
    user_note: str | None = None,
    source_type: str = "citizen",
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Validate and persist an immutable citizen feedback record."""
    init_db(db_path)
    text = str(original_text or "").strip()
    if len(text) < 10:
        raise ValueError("Complaint text must be at least 10 characters.")
    if predicted_ministry not in VALID_MINISTRIES:
        raise ValueError(f"Invalid predicted_ministry '{predicted_ministry}'.")

    corrected = None
    if not is_correct:
        if user_corrected_ministry is not None and str(user_corrected_ministry).strip():
            corrected = str(user_corrected_ministry).strip()
            if corrected not in VALID_MINISTRIES:
                raise ValueError(f"Invalid user_corrected_ministry '{corrected}'.")

    unc = compute_uncertainty_metrics(probabilities or [])
    h = _text_hash(text, model_version)

    with get_connection(db_path) as conn:
        dup = conn.execute(
            "SELECT id, status FROM feedback WHERE text_hash = ? AND predicted_ministry = ? AND is_correct = ?",
            (h, predicted_ministry, int(bool(is_correct))),
        ).fetchone()
        if dup:
            raise ValueError(f"Duplicate feedback submission already recorded (id={dup['id']}).")

        fid = f"fb-{uuid.uuid4().hex[:12]}"
        created = _now_iso()
        conn.execute(
            """
            INSERT INTO feedback (
                id, text_hash, original_text, normalized_text, input_language,
                predicted_ministry, is_correct, user_corrected_ministry,
                decision_score, comparative_score, score_margin, predictive_entropy,
                scores_json, model_version, user_note, status, sampled_reason,
                source_type, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                fid,
                h,
                text,
                str(normalized_text or text),
                str(input_language or "unknown"),
                predicted_ministry,
                int(bool(is_correct)),
                corrected,
                float(decision_score) if decision_score is not None else None,
                unc["top_score"],
                unc["margin"],
                unc["entropy"],
                json.dumps(probabilities or [], ensure_ascii=False),
                model_version,
                (str(user_note).strip()[:500] if user_note else None),
                "pending",
                unc["sampling_reason"],
                source_type if source_type in ("citizen", "controlled_simulation") else "citizen",
                created,
            ),
        )
        conn.commit()

    return {
        "id": fid,
        "status": "pending",
        "predicted_ministry": predicted_ministry,
        "is_correct": bool(is_correct),
        "user_corrected_ministry": corrected,
        "uncertainty": unc,
        "model_version": model_version,
        "created_at": created,
    }


def list_feedback(
    status: str | None = None,
    limit: int = 100,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    init_db(db_path)
    limit = max(1, min(500, int(limit)))
    with get_connection(db_path) as conn:
        if status and status in ("pending", "approved", "rejected"):
            rows = conn.execute(
                "SELECT * FROM feedback WHERE status = ? ORDER BY created_at DESC LIMIT ?",
                (status, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM feedback ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
    return [dict(r) for r in rows]


def review_feedback(
    feedback_id: str,
    action: str,
    reviewer_id: str,
    final_label: str | None = None,
    review_notes: str | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Record an auditable human review action without erasing the original feedback."""
    init_db(db_path)
    act = str(action or "").strip().lower()
    if act not in VALID_REVIEW_ACTIONS:
        raise ValueError("Invalid action. Must be one of: approve, reject, correct.")

    reviewer = str(reviewer_id or "").strip() or "admin"
    with get_connection(db_path) as conn:
        fb = conn.execute("SELECT * FROM feedback WHERE id = ?", (feedback_id,)).fetchone()
        if not fb:
            raise KeyError(f"Feedback record '{feedback_id}' not found.")

        proposed = fb["user_corrected_ministry"] or fb["predicted_ministry"]
        if act == "reject":
            new_status = "rejected"
            resolved_label = None
        else:
            new_status = "approved"
            resolved_label = str(final_label or proposed).strip()
            if resolved_label not in VALID_MINISTRIES:
                raise ValueError(f"Invalid final_label '{resolved_label}'.")

        rid = f"rev-{uuid.uuid4().hex[:12]}"
        now = _now_iso()
        conn.execute(
            """
            INSERT INTO review_records (
                id, feedback_id, action, original_predicted_ministry,
                proposed_label, final_label, reviewer_id, review_notes, reviewed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                rid,
                feedback_id,
                act,
                fb["predicted_ministry"],
                proposed,
                resolved_label,
                reviewer,
                (str(review_notes).strip()[:500] if review_notes else None),
                now,
            ),
        )
        conn.execute(
            "UPDATE feedback SET status = ? WHERE id = ?",
            (new_status, feedback_id),
        )
        conn.commit()

    return {
        "review_id": rid,
        "feedback_id": feedback_id,
        "action": act,
        "status": new_status,
        "final_label": resolved_label,
        "reviewer_id": reviewer,
        "reviewed_at": now,
    }


def get_feedback_analytics(db_path: Path | None = None) -> dict[str, Any]:
    init_db(db_path)
    with get_connection(db_path) as conn:
        total = conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]
        correct = conn.execute("SELECT COUNT(*) FROM feedback WHERE is_correct = 1").fetchone()[0]
        incorrect = conn.execute("SELECT COUNT(*) FROM feedback WHERE is_correct = 0").fetchone()[0]
        pending = conn.execute("SELECT COUNT(*) FROM feedback WHERE status = 'pending'").fetchone()[0]
        approved = conn.execute("SELECT COUNT(*) FROM feedback WHERE status = 'approved'").fetchone()[0]
        rejected = conn.execute("SELECT COUNT(*) FROM feedback WHERE status = 'rejected'").fetchone()[0]

        lang_rows = conn.execute(
            "SELECT input_language, COUNT(*) AS cnt FROM feedback GROUP BY input_language ORDER BY cnt DESC"
        ).fetchall()
        conf_rows = conn.execute(
            """
            SELECT predicted_ministry, user_corrected_ministry, COUNT(*) AS cnt
            FROM feedback
            WHERE is_correct = 0 AND user_corrected_ministry IS NOT NULL
            GROUP BY predicted_ministry, user_corrected_ministry
            ORDER BY cnt DESC LIMIT 10
            """
        ).fetchall()

    return {
        "total_feedback": int(total),
        "correct_predictions": int(correct),
        "incorrect_predictions": int(incorrect),
        "pending_review": int(pending),
        "approved": int(approved),
        "rejected": int(rejected),
        "language_distribution": {r["input_language"]: int(r["cnt"]) for r in lang_rows},
        "top_confusions": [
            {
                "predicted": r["predicted_ministry"],
                "corrected": r["user_corrected_ministry"],
                "count": int(r["cnt"]),
            }
            for r in conf_rows
        ],
    }
