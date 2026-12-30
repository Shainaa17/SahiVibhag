"""End-to-end integration tests for SahiVibhag 2.0 (Workflows A, B, C, D, F, G).

Note: Workflow E (live microphone + Web Speech API browser stream) requires real
browser audio hardware and is documented as a manual verification step in
docs/DEMO_GUIDE.md and docs/FINAL_TEST_REPORT.md.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import create_app

EPHEMERAL_ADMIN = "e2e-ephemeral-token"


@pytest.fixture()
def e2e_client(tmp_path, monkeypatch):
    db_file = tmp_path / "e2e.db"
    monkeypatch.setenv("SAHIVIBHAG_DB_PATH", str(db_file))
    monkeypatch.setenv("SAHIVIBHAG_ADMIN_TOKEN", EPHEMERAL_ADMIN)
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


@pytest.mark.parametrize(
    "workflow,text,expected_lang,expected_ministry,letter_lang",
    [
        (
            "A_hindi",
            "मेरे क्षेत्र में रेलवे स्टेशन पर पानी की व्यवस्था नहीं है और नई ट्रेन सेवा शुरू करने की आवश्यकता है।",
            "hi",
            "Railways",
            "hi",
        ),
        (
            "B_punjabi",
            "ਕਿਸਾਨਾਂ ਦੀ ਆਮਦਨ ਵਧਾਉਣ ਲਈ ਫ਼ਸਲਾਂ ਦੀ ਖ਼ਰੀਦ ਅਤੇ ਬੀਜ ਸਬਸਿਡੀ ਦੀ ਨਵੀਂ ਯੋਜਨਾ ਲਾਗੂ ਕੀਤੀ ਜਾਵੇਗੀ।",
            "pa",
            "Agriculture",
            "pa",
        ),
        (
            "C_hinglish",
            "Mere gaon mein sadak ki halat bahut kharab hai aur rajmarg par gaddhe hain.",
            "hi-Latn",
            "Road Transport",
            "en",
        ),
        (
            "D_roman_punjabi",
            "Sade pind de kisanon nu faslan di kharid te sinchai lai beej subsidy chahidi hai.",
            "pa-Latn",
            "Agriculture",
            "pa",
        ),
    ],
)
def test_end_to_end_citizen_workflows(e2e_client, workflow, text, expected_lang, expected_ministry, letter_lang):
    # 1. Language detection
    det = e2e_client.post("/api/detect-language", json={"text": text})
    assert det.status_code == 200
    assert det.get_json()["detected_language"] == expected_lang

    # 2. Prediction
    pred = e2e_client.post("/api/predict", json={"text": text, "language": "auto"})
    assert pred.status_code == 200
    p_data = pred.get_json()
    assert p_data["predicted_ministry"] == expected_ministry

    # 3. Exact XAI Explanation
    exp = e2e_client.post("/api/explain", json={"text": text, "language": "auto"})
    assert exp.status_code == 200
    e_data = exp.get_json()
    assert e_data["predicted_ministry"] == p_data["predicted_ministry"]
    assert e_data["faithfulness"]["is_exact"] is True

    # 4. Multilingual Complaint Letter
    letter = e2e_client.post(
        "/api/generate-letter",
        json={
            "complaint_text": text,
            "predicted_ministry": p_data["predicted_ministry"],
            "output_language": letter_lang,
        },
    )
    assert letter.status_code == 200
    l_data = letter.get_json()
    assert l_data["factual_validation"]["passed"] is True

    # 5. PDF Export (Workflow G)
    pdf = e2e_client.post(
        "/api/generate-letter-pdf",
        json={"letter_text": l_data["letter_text"], "title": f"E2E {workflow}"},
    )
    assert pdf.status_code == 200
    assert pdf.mimetype == "application/pdf"
    assert pdf.data.startswith(b"%PDF-")

    # 6. Anonymous Feedback Submission
    fb = e2e_client.post(
        "/api/feedback",
        json={
            "original_text": text,
            "normalized_text": p_data["normalized_text"],
            "input_language": expected_lang,
            "predicted_ministry": p_data["predicted_ministry"],
            "is_correct": True,
            "probabilities": p_data["probabilities"],
            "decision_score": p_data["decision_score"],
            "model_version": p_data["model_version"],
        },
    )
    assert fb.status_code == 201
    assert fb.get_json()["status"] == "pending"


def test_workflow_f_admin_active_learning_gate(e2e_client):
    headers = {"X-Admin-Token": EPHEMERAL_ADMIN, "X-Reviewer-Id": "e2e-admin"}
    # Confirm unauthenticated blocked
    assert e2e_client.get("/api/admin/models").status_code == 401

    # Confirm baseline production model is registered and untouched
    models = e2e_client.get("/api/admin/models", headers=headers).get_json()["models"]
    prod = [m for m in models if m["status"] == "production"]
    assert len(prod) == 1
    assert prod[0]["version"] == "sahivibhag-cnb-v1.0"
