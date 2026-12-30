"""Comprehensive pytest suite for SahiVibhag Phase 1 (Explainable AI & API compatibility)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import create_app
from services.explainability_service import explain_prediction
from services.model_service import get_model_bundle

HI_AGRI = "खरीफ फसलों की बुवाई और सिंचाई सहायता बढ़ाने के लिए किसानों को न्यूनतम समर्थन मूल्य तथा उर्वरक सब्सिडी का सीधा लाभ दिया जाएगा।"
HI_RAIL = "मेरे क्षेत्र में रेलवे स्टेशन पर पानी की व्यवस्था नहीं है और नई ट्रेन सेवा शुरू करने की आवश्यकता है।"
HI_HEALTH = "सरकारी अस्पताल में डॉक्टर और दवाइयों की भारी कमी है जिससे मरीजों के स्वास्थ्य पर गंभीर प्रभाव पड़ रहा है।"
PA_AGRI = "ਕਿਸਾਨਾਂ ਦੀ ਆਮਦਨ ਵਧਾਉਣ ਲਈ ਫ਼ਸਲਾਂ ਦੀ ਖ਼ਰੀਦ ਅਤੇ ਬੀਜ ਸਬਸਿਡੀ ਦੀ ਨਵੀਂ ਯੋਜਨਾ ਲਾਗੂ ਕੀਤੀ ਜਾਵੇਗੀ।"


@pytest.fixture(scope="module")
def bundle():
    return get_model_bundle()


@pytest.fixture(scope="module")
def client():
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


def test_health_endpoint(client):
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.get_json()
    assert data["status"] == "ok"
    assert data["train_samples"] == 897
    assert data["vocabulary_size"] == 12562
    assert len(data["classes"]) == 8
    assert "model_version" in data


@pytest.mark.parametrize(
    "text,lang,expected_ministry",
    [
        (HI_AGRI, "hi", "Agriculture"),
        (HI_RAIL, "hi", "Railways"),
        (HI_HEALTH, "hi", "Health"),
        (PA_AGRI, "pa", "Agriculture"),
    ],
)
def test_predict_and_explain_agree(client, text, lang, expected_ministry):
    pred_res = client.post("/api/predict", json={"text": text, "language": lang})
    exp_res = client.post("/api/explain", json={"text": text, "language": lang})

    assert pred_res.status_code == 200
    assert exp_res.status_code == 200

    pred = pred_res.get_json()
    exp = exp_res.get_json()

    # Exact backward-compatible keys preserved
    for key in [
        "predicted_ministry",
        "confidence",
        "probabilities",
        "detected_language",
        "selected_language",
        "used_transliteration",
        "token_count",
        "model",
    ]:
        assert key in pred

    assert pred["predicted_ministry"] == expected_ministry
    assert exp["predicted_ministry"] == pred["predicted_ministry"]
    assert exp["model_version"] == pred["model_version"]
    assert exp["scores"]["calibration_status"] == "uncalibrated"
    assert abs(exp["scores"]["decision_score"] - pred["decision_score"]) < 1e-3
    assert abs(exp["scores"]["normalized_comparative_score"] - pred["confidence"]) < 1e-3


def test_exact_complementnb_reconstruction(bundle):
    for text, lang in [(HI_AGRI, "hi"), (HI_RAIL, "hi"), (HI_HEALTH, "hi"), (PA_AGRI, "pa")]:
        prepared = bundle.prepare_input(text, language=lang)
        exp = explain_prediction(bundle, prepared, top_k=20)
        faith = exp["faithfulness"]

        assert faith["is_exact"] is True
        assert faith["score_abs_error"] < 1e-9
        assert faith["margin_abs_error"] < 1e-9
        assert faith["mean_contrast_abs_error"] < 1e-9

        # Direct check against sklearn's internal _joint_log_likelihood
        jll = bundle.classifier._joint_log_likelihood(prepared.vector)[0]
        top_idx = int(np.argmax(jll))
        assert abs(faith["actual_decision_score"] - float(jll[top_idx])) < 1e-9
        assert exp["technical_explanation"]["prior_used_in_multiclass"] is False


def test_supporting_and_opposing_signs(bundle):
    prepared = bundle.prepare_input(HI_RAIL, language="hi")
    exp = explain_prediction(bundle, prepared, top_k=15)

    for item in exp["supporting_features"]:
        assert item["margin_contribution"] > 0
        assert item["direction"] == "support"

    for item in exp["opposing_features"]:
        assert item["margin_contribution"] < 0
        assert item["direction"] == "oppose"

    assert len(exp["alternative_predictions"]) == 8
    ranks = [a["rank"] for a in exp["alternative_predictions"]]
    assert ranks == list(range(1, 9))
    assert exp["alternative_predictions"][0]["margin_vs_top"] == 0.0


def test_deterministic_explanations(client):
    r1 = client.post("/api/explain", json={"text": HI_AGRI, "language": "hi"}).get_json()
    r2 = client.post("/api/explain", json={"text": HI_AGRI, "language": "hi"}).get_json()
    assert r1 == r2


def test_punjabi_triggers_transliteration(client):
    res = client.post("/api/explain", json={"text": PA_AGRI, "language": "pa"})
    assert res.status_code == 200
    data = res.get_json()
    assert data["detected_language"] == "pa"
    assert data["used_transliteration"] is True
    assert data["faithfulness"]["is_exact"] is True


@pytest.mark.parametrize(
    "payload",
    [
        None,
        {},
        {"text": ""},
        {"text": "छोटा"},
        {"text": 12345},
        {"text": "123456789012345"},  # digits only -> no valid Indic tokens
        {"text": HI_AGRI, "top_k": "not-an-int"},
    ],
)
def test_explain_validation_errors(client, payload):
    if payload is None:
        res = client.post("/api/explain", data="not-json", content_type="application/json")
    else:
        res = client.post("/api/explain", json=payload)
    assert res.status_code == 400
    assert "error" in res.get_json()


def test_predict_validation_errors(client):
    res_empty = client.post("/api/predict", json={"text": ""})
    assert res_empty.status_code == 400
    res_bad = client.post("/api/predict", data="invalid", content_type="application/json")
    assert res_bad.status_code == 400
