"""Regression tests for the reported Health vs Labour misclassification and paraphrases."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import create_app


@pytest.fixture(scope="module")
def client():
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


@pytest.mark.parametrize(
    "text,expected_ministry",
    [
        # Exact reported bug
        ("Humare district hospital mein doctors aur medicines ki kami hai, emergency treatment nahi mil raha.", "Health"),
        # Healthcare paraphrases (Hinglish & Roman Hindi)
        ("Sarkari hospital mein doctor nahi hain aur dawa bhi nahi mil rahi.", "Health"),
        ("District hospital mein emergency treatment ki suvidha nahi hai.", "Health"),
        ("Hamare aspatal mein doctors ki bahut kami hai.", "Health"),
        ("Hospital mein patients ko time par ilaaj nahi mil raha.", "Health"),
        ("Aspatal mein nurse aur medicines ki kami hai, patients pareshan hain.", "Health"),
        # Devanagari & Mixed equivalents
        ("हमारे जिला अस्पताल में डॉक्टरों और दवाओं की कमी है तथा मरीजों को समय पर उपचार नहीं मिल रहा।", "Health"),
        ("Government hospital mein patients ke liye emergency treatment aur nursing staff nahi hai.", "Health"),
        # Hard Labour negatives (ensure no Health bias introduced!)
        ("Factory mein kaam karne wale workers ko 4 mahine se salary nahi mili hai.", "Labour"),
        ("Workers ke liye EPFO aur ESIC hospital ki suvidha aur staff ki kami hai.", "Labour"),
        ("Majdooron ka PF aur EPFO account update nahi hua hai, berozgar shramik pareshan hain.", "Labour"),
    ],
)
def test_healthcare_and_labour_regressions(client, text, expected_ministry):
    pred = client.post("/api/predict", json={"text": text, "language": "auto"})
    exp = client.post("/api/explain", json={"text": text, "language": "auto"})
    assert pred.status_code == 200
    assert exp.status_code == 200
    p_data = pred.get_json()
    e_data = exp.get_json()

    assert p_data["predicted_ministry"] == expected_ministry
    assert e_data["predicted_ministry"] == expected_ministry
    assert e_data["faithfulness"]["is_exact"] is True
    assert e_data["normalized_text"] == p_data["normalized_text"]
