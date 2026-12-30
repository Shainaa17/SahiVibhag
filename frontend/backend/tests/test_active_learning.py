"""Pytest suite for Phase 5: Active Learning, SQLite persistence, Auth, Registry & Rollback."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import create_app

TEST_ADMIN_TOKEN = "pytest-ephemeral-token-not-for-prod"


@pytest.fixture()
def al_env(tmp_path, monkeypatch):
    db_file = tmp_path / "test_sahivibhag.db"
    monkeypatch.setenv("SAHIVIBHAG_DB_PATH", str(db_file))
    monkeypatch.delenv("SAHIVIBHAG_ADMIN_TOKEN", raising=False)
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client, monkeypatch, db_file


def test_admin_fails_closed_when_token_unset(al_env):
    client, _, _ = al_env
    res = client.get("/api/admin/analytics")
    assert res.status_code == 403
    assert "SAHIVIBHAG_ADMIN_TOKEN" in res.get_json()["error"]


def test_admin_rejects_bad_token(al_env):
    client, mp, _ = al_env
    mp.setenv("SAHIVIBHAG_ADMIN_TOKEN", TEST_ADMIN_TOKEN)
    assert client.get("/api/admin/analytics").status_code == 401
    assert client.get("/api/admin/analytics", headers={"X-Admin-Token": "wrong"}).status_code == 401


def test_feedback_validation_and_duplicate_guard(al_env):
    client, _, _ = al_env
    # Invalid ministry
    assert client.post(
        "/api/feedback",
        json={"original_text": "Valid complaint text here.", "predicted_ministry": "Invalid", "is_correct": True},
    ).status_code == 400

    payload = {
        "original_text": "मेरे क्षेत्र में रेलवे स्टेशन पर पानी की व्यवस्था नहीं है।",
        "normalized_text": "मेरे क्षेत्र में रेलवे स्टेशन पर पानी की व्यवस्था नहीं है।",
        "input_language": "hi",
        "predicted_ministry": "Railways",
        "is_correct": True,
        "probabilities": [
            {"ministry": "Railways", "probability": 0.92},
            {"ministry": "Road Transport", "probability": 0.05},
        ],
    }
    r1 = client.post("/api/feedback", json=payload)
    assert r1.status_code == 201
    assert r1.get_json()["status"] == "pending"

    # Duplicate rejected
    r2 = client.post("/api/feedback", json=payload)
    assert r2.status_code == 400
    assert "Duplicate" in r2.get_json()["error"]


def test_full_active_learning_lifecycle_and_rollback(al_env):
    client, mp, _ = al_env
    mp.setenv("SAHIVIBHAG_ADMIN_TOKEN", TEST_ADMIN_TOKEN)
    headers = {"X-Admin-Token": TEST_ADMIN_TOKEN, "X-Reviewer-Id": "test-reviewer"}

    # 1. Submit 2 feedback items
    fb1 = client.post(
        "/api/feedback",
        json={
            "original_text": "मेरे गांव में अस्पताल में डॉक्टर और दवाइयों की भारी कमी है।",
            "input_language": "hi",
            "predicted_ministry": "Labour",
            "is_correct": False,
            "user_corrected_ministry": "Health",
            "probabilities": [
                {"ministry": "Labour", "probability": 0.45},
                {"ministry": "Health", "probability": 0.42},
                {"ministry": "Rural Development", "probability": 0.13},
            ],
        },
    ).get_json()
    fb2 = client.post(
        "/api/feedback",
        json={
            "original_text": "spam test text with no ministry meaning whatsoever",
            "input_language": "en",
            "predicted_ministry": "Finance",
            "is_correct": False,
            "user_corrected_ministry": "Agriculture",
            "probabilities": [{"ministry": "Finance", "probability": 0.30}, {"ministry": "Agriculture", "probability": 0.28}],
        },
    ).get_json()

    # 2. Check analytics & uncertainty queue
    analytics = client.get("/api/admin/analytics", headers=headers).get_json()
    assert analytics["total_feedback"] == 2
    assert analytics["pending_review"] == 2

    unc = client.get("/api/admin/active-learning/uncertainty?strategy=entropy", headers=headers).get_json()
    assert unc["count"] == 2

    # 3. Approve fb1, reject fb2
    rev1 = client.post(
        "/api/admin/review",
        headers=headers,
        json={"feedback_id": fb1["id"], "action": "approve", "final_label": "Health", "review_notes": "Verified"},
    )
    assert rev1.status_code == 200
    assert rev1.get_json()["status"] == "approved"

    rev2 = client.post(
        "/api/admin/review",
        headers=headers,
        json={"feedback_id": fb2["id"], "action": "reject", "review_notes": "Low quality"},
    )
    assert rev2.status_code == 200
    assert rev2.get_json()["status"] == "rejected"

    # 4. Create immutable dataset snapshot (only 1 approved row)
    ds = client.post("/api/admin/datasets/create", headers=headers, json={"description": "pytest snapshot"})
    assert ds.status_code == 201
    ds_data = ds.get_json()
    assert ds_data["approved_feedback_count"] == 1

    # 5. Train & evaluate candidate on fixed benchmarks
    trained = client.post(
        "/api/admin/models/train",
        headers=headers,
        json={"dataset_version": ds_data["version"], "alpha": 1.0},
    )
    assert trained.status_code == 201
    cand_ver = trained.get_json()["model_version"]
    assert trained.get_json()["metrics"]["hindi_test"]["macro_f1"] >= 0.94

    # 6. Verify production model unchanged until explicit promotion
    models_before = client.get("/api/admin/models", headers=headers).get_json()["models"]
    prod_before = [m["version"] for m in models_before if m["status"] == "production"]
    assert prod_before == ["sahivibhag-cnb-v1.0"]

    # 7. Promote candidate explicitly
    prom = client.post("/api/admin/models/promote", headers=headers, json={"model_version": cand_ver, "reason": "pytest check"})
    assert prom.status_code == 200
    assert prom.get_json()["to_version"] == cand_ver

    # 8. Rollback to baseline
    rb = client.post("/api/admin/models/rollback", headers=headers, json={"reason": "pytest rollback"})
    assert rb.status_code == 200
    assert rb.get_json()["to_version"] == "sahivibhag-cnb-v1.0"
