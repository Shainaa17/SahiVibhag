"""Pytest suite for Phase 2: 4-script detection, Roman normalization, and XAI compatibility."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import create_app
from services.language_detection_service import detect_script_and_language
from services.transliteration_service import normalize_text


@pytest.fixture(scope="module")
def client():
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


@pytest.mark.parametrize(
    "text,expected_lang",
    [
        ("मेरे गांव में सड़क खराब है।", "hi"),
        ("ਮੇਰੇ ਪਿੰਡ ਦੀ ਸੜਕ ਖਰਾਬ ਹੈ।", "pa"),
        ("Mere gaon mein sadak ki halat bahut kharab hai.", "hi-Latn"),
        ("Sade pind di sadak bahut kharab hai ate paani nahi hai.", "pa-Latn"),
        ("1234567890", "unknown"),
        ("", "unknown"),
    ],
)
def test_script_and_language_detection(text, expected_lang):
    res = detect_script_and_language(text)
    assert res["detected_language"] == expected_lang
    assert "heuristic_score" in res
    assert "uncertainty" in res
    assert "calibration_note" in res


def test_mixed_script_detection():
    res = detect_script_and_language("मेरे village में road और hospital की सुविधा नहीं है।")
    assert res["is_mixed_script"] is True


def test_roman_punjabi_not_collapsed_to_hindi():
    pa = detect_script_and_language("Sade pind de kisanon nu faslan di kharid lai paani nahi mil riha.")
    hi = detect_script_and_language("Hamare gaon ke kisanon ko fasal ki sinchai ke liye paani nahi mil raha.")
    assert pa["detected_language"] == "pa-Latn"
    assert hi["detected_language"] == "hi-Latn"


def test_spelling_variants_and_number_preservation():
    norm = normalize_text(
        "Mere gav mein srk khrab hai aur 2026 mein NH44 par 3 saal se bht pareshani hai.",
        language="hi-Latn",
        method="language_aware",
    )
    out = norm["normalized_text"]
    assert "गांव" in out
    assert "सड़क" in out
    assert "खराब" in out
    assert "2026" in out
    assert "3" in out


def test_both_approaches_are_distinct():
    text = "Mere gaon mein hospital aur dawaiyan nahi hain."
    a = normalize_text(text, language="hi-Latn", method="transliteration")["normalized_text"]
    b = normalize_text(text, language="hi-Latn", method="language_aware")["normalized_text"]
    assert a != b
    assert "अस्पताल" in b


def test_detect_and_normalize_endpoints(client):
    r_det = client.post("/api/detect-language", json={"text": "Sade pind di sadak bahut kharab hai."})
    assert r_det.status_code == 200
    assert r_det.get_json()["detected_language"] == "pa-Latn"

    r_norm = client.post(
        "/api/normalize",
        json={"text": "Mere gaon mein hospital nahi hai.", "language": "auto", "method": "language_aware"},
    )
    assert r_norm.status_code == 200
    data = r_norm.get_json()
    assert "अस्पताल" in data["normalized_text"]
    assert data["detection"]["detected_language"] == "hi-Latn"


def test_roman_predict_and_explain_with_exact_xai(client):
    samples = [
        ("Mere gaon mein kisanon ki fasal aur sinchai ke liye urvarak subsidy chahiye.", "hi-Latn", "Agriculture"),
        ("Sade pind de kisanon nu faslan di kharid te sinchai lai beej subsidy chahidi hai.", "pa-Latn", "Agriculture"),
        ("Mere shehar ke railway station par paani nahi hai aur train deri se chalti hai.", "hi-Latn", "Railways"),
        ("Humare district hospital mein doctors aur medicines ki kami hai, emergency treatment nahi mil raha.", "hi-Latn", "Health"),
    ]
    for text, lang, expected in samples:
        p = client.post("/api/predict", json={"text": text, "language": lang}).get_json()
        e = client.post("/api/explain", json={"text": text, "language": lang}).get_json()

        assert p["predicted_ministry"] == expected
        assert e["predicted_ministry"] == expected
        assert e["faithfulness"]["is_exact"] is True
        assert e["original_text"] == text
        assert e["normalized_text"] == p["normalized_text"]


def test_manual_language_override_wins(client):
    # Even if input looks Hinglish, manual override pa-Latn is respected
    res = client.post(
        "/api/predict",
        json={
            "text": "Mere gaon mein sadak bahut kharab hai.",
            "language": "pa-Latn",
            "normalization_method": "language_aware",
        },
    )
    assert res.status_code == 200
    assert res.get_json()["effective_language"] == "pa-Latn"


def test_language_endpoint_validation_errors(client):
    assert client.post("/api/detect-language", json={}).status_code == 400
    assert client.post("/api/normalize", json={"text": "hello", "method": "invalid"}).status_code == 400
    assert client.post("/api/normalize", json={"text": "hello", "language": "zz"}).status_code == 400
