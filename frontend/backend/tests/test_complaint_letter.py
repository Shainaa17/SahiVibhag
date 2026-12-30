"""Pytest suite for Phase 4: Multilingual complaint letter generator & PDF export."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import create_app
from services.complaint_generation_service import MINISTRY_REGISTRY, generate_complaint_letter

ALL_MINISTRIES = sorted(MINISTRY_REGISTRY.keys())


@pytest.fixture(scope="module")
def client():
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def test_ministries_endpoint_matches_exact_8_labels(client):
    res = client.get("/api/ministries")
    assert res.status_code == 200
    labels = sorted(m["label"] for m in res.get_json()["ministries"])
    assert labels == [
        "Agriculture",
        "Education",
        "Finance",
        "Health",
        "Labour",
        "Railways",
        "Road Transport",
        "Rural Development",
    ]


@pytest.mark.parametrize("ministry", ALL_MINISTRIES)
@pytest.mark.parametrize("lang", ["en", "hi", "pa"])
def test_all_ministries_and_languages_preserve_facts(client, ministry, lang):
    complaint = "Mere gaon mein pichle 2 saal se sadak ki halat kharab hai."
    res = client.post(
        "/api/generate-letter",
        json={
            "complaint_text": complaint,
            "predicted_ministry": ministry,
            "output_language": lang,
        },
    )
    assert res.status_code == 200
    data = res.get_json()
    assert data["predicted_ministry"] == ministry
    assert data["output_language"] == lang
    assert data["is_verified_authority"] is False
    assert len(data["sections_included"]) == 10
    assert data["factual_validation"]["passed"] is True
    assert data["factual_validation"]["complaint_verbatim_preserved"] is True
    assert not data["factual_validation"]["unsupported_emails_found"]
    assert not data["factual_validation"]["unsupported_urls_found"]
    assert len(data["placeholders_used"]) >= 6


def test_optional_applicant_details_inserted_verbatim(client):
    res = client.post(
        "/api/generate-letter",
        json={
            "complaint_text": "मेरे क्षेत्र में रेलवे स्टेशन पर पानी की व्यवस्था नहीं है।",
            "predicted_ministry": "Railways",
            "output_language": "hi",
            "applicant": {
                "name": "Test Citizen",
                "city": "Patiala",
                "state": "Punjab",
                "pin_code": "147001",
            },
        },
    )
    assert res.status_code == 200
    text = res.get_json()["letter_text"]
    assert "Test Citizen" in text
    assert "Patiala" in text
    assert "147001" in text
    assert "[गाँव/मोहल्ला]" in text  # missing field stays placeholder


def test_validation_errors(client):
    assert client.post("/api/generate-letter", json={}).status_code == 400
    assert client.post(
        "/api/generate-letter",
        json={"complaint_text": "short", "predicted_ministry": "Railways"},
    ).status_code == 400
    assert client.post(
        "/api/generate-letter",
        json={"complaint_text": "Valid complaint text here.", "predicted_ministry": "Fake Ministry"},
    ).status_code == 400
    assert client.post(
        "/api/generate-letter",
        json={"complaint_text": "Valid complaint text here.", "predicted_ministry": "Railways", "output_language": "fr"},
    ).status_code == 400


@pytest.mark.parametrize(
    "lang,sample",
    [
        ("en", "My village road has potholes and requires urgent repair."),
        ("hi", "मेरे गांव में सड़क की हालत बहुत खराब है और पानी की समस्या है।"),
        ("pa", "ਸਾਡੇ ਪਿੰਡ ਦੀ ਸੜਕ ਦੀ ਹਾਲਤ ਬਹੁਤ ਖਰਾਬ ਹੈ ਅਤੇ ਪਾਣੀ ਦੀ ਸਮੱਸਿਆ ਹੈ।"),
    ],
)
def test_pdf_export_succeeds_with_unicode_font(client, lang, sample):
    gen = generate_complaint_letter(sample, "Road Transport", output_language=lang)
    res = client.post(
        "/api/generate-letter-pdf",
        json={"letter_text": gen["letter_text"], "title": f"Test Draft ({lang})"},
    )
    assert res.status_code == 200
    assert res.mimetype == "application/pdf"
    assert res.data.startswith(b"%PDF-")
    assert len(res.data) > 2000
    # Verify Nirmala Unicode font was found on Windows
    assert "Nirmala" in res.headers.get("X-PDF-Font-Source", "") or res.headers.get("X-PDF-Font-Source") == "registered"
