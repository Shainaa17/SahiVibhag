"""Deterministic, factually faithful multilingual complaint letter generator for SahiVibhag 2.0.

Supports:
  - Output languages: English (`en`), Hindi (`hi`), Punjabi Gurmukhi (`pa`)
  - Exact 8 ministry labels from `hindi_train.csv` (validated strictly)
  - Zero invented personal details, dates, emails, phone numbers, portals, or legal provisions
  - Clear distinction between predicted ministry recommendation and verified grievance authority
  - Unicode-capable PDF export via ReportLab (using Nirmala.ttc when available)
"""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any

# Exact 8 labels from UCS551_SahiVibhag/02_processed_dataset/hindi_train.csv
MINISTRY_REGISTRY: dict[str, dict[str, Any]] = {
    "Agriculture": {
        "official_en": "Ministry of Agriculture and Farmers Welfare, Government of India",
        "official_hi": "कृषि एवं किसान कल्याण मंत्रालय, भारत सरकार",
        "official_pa": "ਖੇਤੀਬਾੜੀ ਅਤੇ ਕਿਸਾਨ ਭਲਾਈ ਮੰਤਰਾਲਾ, ਭਾਰਤ ਸਰਕਾਰ",
        "recipient_en": "The Grievance Redressal Officer / Concerned Authority",
        "recipient_hi": "शिकायत निवारण अधिकारी / संबंधित प्राधिकारी",
        "recipient_pa": "ਸ਼ਿਕਾਇਤ ਨਿਵਾਰਣ ਅਧਿਕਾਰੀ / ਸਬੰਧਤ ਅਥਾਰਟੀ",
        "subject_en": "Grievance regarding agriculture and farmer welfare issue",
        "subject_hi": "कृषि एवं किसान कल्याण से संबंधित शिकायत",
        "subject_pa": "ਖੇਤੀਬਾੜੀ ਅਤੇ ਕਿਸਾਨ ਭਲਾਈ ਸਬੰਧੀ ਸ਼ਿਕਾਇਤ",
    },
    "Education": {
        "official_en": "Ministry of Education, Government of India",
        "official_hi": "शिक्षा मंत्रालय, भारत सरकार",
        "official_pa": "ਸਿੱਖਿਆ ਮੰਤਰਾਲਾ, ਭਾਰਤ ਸਰਕਾਰ",
        "recipient_en": "The Grievance Redressal Officer / Concerned Authority",
        "recipient_hi": "शिकायत निवारण अधिकारी / संबंधित प्राधिकारी",
        "recipient_pa": "ਸ਼ਿਕਾਇਤ ਨਿਵਾਰਣ ਅਧਿਕਾਰੀ / ਸਬੰਧਤ ਅਥਾਰਟੀ",
        "subject_en": "Grievance regarding education services and institutions",
        "subject_hi": "शिक्षा सेवाओं एवं संस्थानों से संबंधित शिकायत",
        "subject_pa": "ਸਿੱਖਿਆ ਸੇਵਾਵਾਂ ਅਤੇ ਸੰਸਥਾਵਾਂ ਸਬੰਧੀ ਸ਼ਿਕਾਇਤ",
    },
    "Finance": {
        "official_en": "Ministry of Finance, Government of India",
        "official_hi": "वित्त मंत्रालय, भारत सरकार",
        "official_pa": "ਵਿੱਤ ਮੰਤਰਾਲਾ, ਭਾਰਤ ਸਰਕਾਰ",
        "recipient_en": "The Grievance Redressal Officer / Concerned Authority",
        "recipient_hi": "शिकायत निवारण अधिकारी / संबंधित प्राधिकारी",
        "recipient_pa": "ਸ਼ਿਕਾਇਤ ਨਿਵਾਰਣ ਅਧਿਕਾਰੀ / ਸਬੰਧਤ ਅਥਾਰਟੀ",
        "subject_en": "Grievance regarding banking, taxation, or financial services",
        "subject_hi": "बैंकिंग, कराधान अथवा वित्तीय सेवाओं से संबंधित शिकायत",
        "subject_pa": "ਬੈਂਕਿੰਗ, ਟੈਕਸ ਜਾਂ ਵਿੱਤੀ ਸੇਵਾਵਾਂ ਸਬੰਧੀ ਸ਼ਿਕਾਇਤ",
    },
    "Health": {
        "official_en": "Ministry of Health and Family Welfare, Government of India",
        "official_hi": "स्वास्थ्य एवं परिवार कल्याण मंत्रालय, भारत सरकार",
        "official_pa": "ਸਿਹਤ ਅਤੇ ਪਰਿਵਾਰ ਭਲਾਈ ਮੰਤਰਾਲਾ, ਭਾਰਤ ਸਰਕਾਰ",
        "recipient_en": "The Grievance Redressal Officer / Concerned Authority",
        "recipient_hi": "शिकायत निवारण अधिकारी / संबंधित प्राधिकारी",
        "recipient_pa": "ਸ਼ਿਕਾਇਤ ਨਿਵਾਰਣ ਅਧਿਕਾਰੀ / ਸਬੰਧਤ ਅਥਾਰਟੀ",
        "subject_en": "Grievance regarding public health and medical facilities",
        "subject_hi": "सार्वजनिक स्वास्थ्य एवं चिकित्सा सुविधाओं से संबंधित शिकायत",
        "subject_pa": "ਜਨਤਕ ਸਿਹਤ ਅਤੇ ਡਾਕਟਰੀ ਸਹੂਲਤਾਂ ਸਬੰਧੀ ਸ਼ਿਕਾਇਤ",
    },
    "Labour": {
        "official_en": "Ministry of Labour and Employment, Government of India",
        "official_hi": "श्रम एवं रोजगार मंत्रालय, भारत सरकार",
        "official_pa": "ਕਿਰਤ ਅਤੇ ਰੋਜ਼ਗਾਰ ਮੰਤਰਾਲਾ, ਭਾਰਤ ਸਰਕਾਰ",
        "recipient_en": "The Grievance Redressal Officer / Concerned Authority",
        "recipient_hi": "शिकायत निवारण अधिकारी / संबंधित प्राधिकारी",
        "recipient_pa": "ਸ਼ਿਕਾਇਤ ਨਿਵਾਰਣ ਅਧਿਕਾਰੀ / ਸਬੰਧਤ ਅਥਾਰਟੀ",
        "subject_en": "Grievance regarding labour welfare, wages, or employment",
        "subject_hi": "श्रम कल्याण, वेतन अथवा रोजगार से संबंधित शिकायत",
        "subject_pa": "ਕਿਰਤ ਭਲਾਈ, ਤਨਖਾਹ ਜਾਂ ਰੋਜ਼ਗਾਰ ਸਬੰਧੀ ਸ਼ਿਕਾਇਤ",
    },
    "Railways": {
        "official_en": "Ministry of Railways, Government of India",
        "official_hi": "रेल मंत्रालय, भारत सरकार",
        "official_pa": "ਰੇਲ ਮੰਤਰਾਲਾ, ਭਾਰਤ ਸਰਕਾਰ",
        "recipient_en": "The Grievance Redressal Officer / Concerned Railway Authority",
        "recipient_hi": "शिकायत निवारण अधिकारी / संबंधित रेल प्राधिकारी",
        "recipient_pa": "ਸ਼ਿਕਾਇਤ ਨਿਵਾਰਣ ਅਧਿਕਾਰੀ / ਸਬੰਧਤ ਰੇਲ ਅਥਾਰਟੀ",
        "subject_en": "Grievance regarding railway services and station facilities",
        "subject_hi": "रेल सेवाओं एवं स्टेशन सुविधाओं से संबंधित शिकायत",
        "subject_pa": "ਰੇਲ ਸੇਵਾਵਾਂ ਅਤੇ ਸਟੇਸ਼ਨ ਸਹੂਲਤਾਂ ਸਬੰਧੀ ਸ਼ਿਕਾਇਤ",
    },
    "Road Transport": {
        "official_en": "Ministry of Road Transport and Highways, Government of India",
        "official_hi": "सड़क परिवहन एवं राजमार्ग मंत्रालय, भारत सरकार",
        "official_pa": "ਸੜਕੀ ਆਵਾਜਾਈ ਅਤੇ ਰਾਜਮਾਰਗ ਮੰਤਰਾਲਾ, ਭਾਰਤ ਸਰਕਾਰ",
        "recipient_en": "The Grievance Redressal Officer / Concerned Highway Authority",
        "recipient_hi": "शिकायत निवारण अधिकारी / संबंधित राजमार्ग प्राधिकारी",
        "recipient_pa": "ਸ਼ਿਕਾਇਤ ਨਿਵਾਰਣ ਅਧਿਕਾਰੀ / ਸਬੰਧਤ ਰਾਜਮਾਰਗ ਅਥਾਰਟੀ",
        "subject_en": "Grievance regarding road transport and highway condition",
        "subject_hi": "सड़क परिवहन एवं राजमार्ग की स्थिति से संबंधित शिकायत",
        "subject_pa": "ਸੜਕੀ ਆਵਾਜਾਈ ਅਤੇ ਰਾਜਮਾਰਗ ਦੀ ਸਥਿਤੀ ਸਬੰਧੀ ਸ਼ਿਕਾਇਤ",
    },
    "Rural Development": {
        "official_en": "Ministry of Rural Development, Government of India",
        "official_hi": "ग्रामीण विकास मंत्रालय, भारत सरकार",
        "official_pa": "ਪੇਂਡੂ विकास ਮੰਤਰਾਲਾ, ਭਾਰਤ ਸਰਕਾਰ".replace("विकास", "ਵਿਕਾਸ"),
        "recipient_en": "The Grievance Redressal Officer / Concerned Rural Development Authority",
        "recipient_hi": "शिकायत निवारण अधिकारी / संबंधित ग्रामीण विकास प्राधिकारी",
        "recipient_pa": "ਸ਼ਿਕਾਇਤ ਨਿਵਾਰਣ ਅਧਿਕਾਰੀ / ਸਬੰਧਤ ਪੇਂਡੂ ਵਿਕਾਸ ਅਥਾਰਟੀ",
        "subject_en": "Grievance regarding rural development and civic infrastructure",
        "subject_hi": "ग्रामीण विकास एवं बुनियादी सुविधाओं से संबंधित शिकायत",
        "subject_pa": "ਪੇਂਡੂ ਵਿਕਾਸ ਅਤੇ ਬੁਨਿਆਦੀ ਸਹੂਲਤਾਂ ਸਬੰਧੀ ਸ਼ਿਕਾਇਤ",
    },
}

SUPPORTED_OUTPUT_LANGUAGES = {"en", "hi", "pa"}

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")


def _val_or_placeholder(applicant: dict[str, Any], key: str, placeholder: str) -> tuple[str, bool]:
    raw = str(applicant.get(key) or "").strip()
    if raw:
        return raw, False
    return placeholder, True


def generate_complaint_letter(
    complaint_text: str,
    predicted_ministry: str,
    output_language: str = "en",
    applicant: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate a structured, factually faithful formal complaint draft."""
    complaint = str(complaint_text or "").strip()
    if len(complaint) < 10:
        raise ValueError("Complaint text must be at least 10 characters long.")

    if predicted_ministry not in MINISTRY_REGISTRY:
        raise ValueError(
            f"Unsupported ministry label '{predicted_ministry}'. "
            f"Must be one of: {', '.join(sorted(MINISTRY_REGISTRY))}."
        )

    lang = str(output_language or "en").strip().lower()
    if lang not in SUPPORTED_OUTPUT_LANGUAGES:
        raise ValueError("Unsupported output_language. Choose from: en, hi, pa.")

    meta = MINISTRY_REGISTRY[predicted_ministry]
    app_data = applicant if isinstance(applicant, dict) else {}

    placeholders_used: list[str] = []

    def field(key: str, placeholder: str) -> str:
        val, is_ph = _val_or_placeholder(app_data, key, placeholder)
        if is_ph:
            placeholders_used.append(placeholder)
        return val

    if lang == "en":
        date_str = field("date", "[Date]")
        name_str = field("name", "[Applicant Name]")
        village_str = field("village", "[Village/Locality]")
        city_str = field("city", "[City]")
        district_str = field("district", "[District]")
        state_str = field("state", "[State]")
        pin_str = field("pin_code", "[PIN Code]")
        contact_str = field("contact", "[Phone/Email — Optional]")
        extra = str(app_data.get("additional_details") or "").strip()
        loc_line = f"{village_str}, {city_str}, District {district_str}, {state_str} - {pin_str}"
        extra_block = f"\n\nAdditional Context Provided by Applicant:\n{extra}" if extra else ""

        letter_text = (
            f"Date: {date_str}\n\n"
            f"To,\n"
            f"{meta['recipient_en']},\n"
            f"{meta['official_en']},\n"
            f"[Office Address — Please verify before submission]\n\n"
            f"Subject: {meta['subject_en']} ({loc_line})\n\n"
            f"Respected Sir/Madam,\n\n"
            f"I respectfully submit this formal grievance to bring to your kind attention an issue "
            f"affecting residents of {loc_line}.\n\n"
            f"Description of the Issue:\n"
            f"\"{complaint}\"{extra_block}\n\n"
            f"Impact on Citizens:\n"
            f"This issue is causing inconvenience and hardship to affected citizens in the area. "
            f"Only the facts stated above are submitted here; supporting documents may be attached "
            f"by the applicant if available.\n\n"
            f"Requested Action:\n"
            f"I kindly request the concerned authority to review this grievance, verify the facts at "
            f"the local level, and take appropriate corrective action at the earliest.\n\n"
            f"Thank you for your time and consideration.\n\n"
            f"Yours sincerely,\n"
            f"{name_str}\n"
            f"Location: {loc_line}\n"
            f"Contact: {contact_str}"
        )
        disclaimer = (
            "This is an AI-assisted complaint draft based on the predicted ministry routing "
            f"suggestion ({predicted_ministry}). It is NOT a guarantee that this ministry handles "
            "every aspect of the complaint. Please verify the recipient authority and all details before submission."
        )

    elif lang == "hi":
        date_str = field("date", "[दिनांक]")
        name_str = field("name", "[आवेदक का नाम]")
        village_str = field("village", "[गाँव/मोहल्ला]")
        city_str = field("city", "[शहर]")
        district_str = field("district", "[जिला]")
        state_str = field("state", "[राज्य]")
        pin_str = field("pin_code", "[पिन कोड]")
        contact_str = field("contact", "[फोन/ईमेल — वैकल्पिक]")
        extra = str(app_data.get("additional_details") or "").strip()
        loc_line = f"{village_str}, {city_str}, जिला {district_str}, {state_str} - {pin_str}"
        extra_block = f"\n\nआवेदक द्वारा दिया गया अतिरिक्त विवरण:\n{extra}" if extra else ""

        letter_text = (
            f"दिनांक: {date_str}\n\n"
            f"सेवा में,\n"
            f"{meta['recipient_hi']},\n"
            f"{meta['official_hi']},\n"
            f"[कार्यालय का पता — जमा करने से पहले सत्यापित करें]\n\n"
            f"विषय: {meta['subject_hi']} ({loc_line})\n\n"
            f"महोदय/महोदया,\n\n"
            f"मैं सादर आपका ध्यान {loc_line} क्षेत्र से संबंधित निम्नलिखित समस्या की ओर आकर्षित करना चाहता/चाहती हूँ:\n\n"
            f"समस्या का विवरण:\n"
            f"\"{complaint}\"{extra_block}\n\n"
            f"नागरिकों पर प्रभाव:\n"
            f"इस समस्या के कारण स्थानीय नागरिकों को असुविधा एवं कठिनाई का सामना करना पड़ रहा है। "
            f"यहाँ केवल ऊपर उल्लिखित तथ्य प्रस्तुत किए गए हैं; यदि कोई सहायक दस्तावेज उपलब्ध हो तो आवेदक उसे संलग्न कर सकते हैं।\n\n"
            f"अनुरोधित कार्यवाही:\n"
            f"अतः आपसे विनम्र अनुरोध है कि कृपया इस शिकायत की जांच कर स्थानीय स्तर पर तथ्यों का सत्यापन करें "
            f"तथा शीघ्र उचित सुधारात्मक कार्यवाही करने की कृपा करें।\n\n"
            f"धन्यवाद।\n\n"
            f"भवदीय,\n"
            f"{name_str}\n"
            f"पता: {loc_line}\n"
            f"संपर्क: {contact_str}"
        )
        disclaimer = (
            f"यह पूर्वानुमानित मंत्रालय सुझाव ({predicted_ministry}) के आधार पर तैयार किया गया एआई-सहायता प्राप्त शिकायत प्रारूप है। "
            "जमा करने से पहले कृपया प्राप्तकर्ता प्राधिकारी और सभी विवरणों को सत्यापित करें।"
        )

    else:  # Punjabi (Gurmukhi)
        date_str = field("date", "[ਮਿਤੀ]")
        name_str = field("name", "[ਬਿਨੈਕਾਰ ਦਾ ਨਾਮ]")
        village_str = field("village", "[ਪਿੰਡ/ਇਲਾਕਾ]")
        city_str = field("city", "[ਸ਼ਹਿਰ]")
        district_str = field("district", "[ਜ਼ਿਲ੍ਹਾ]")
        state_str = field("state", "[ਰਾਜ]")
        pin_str = field("pin_code", "[ਪਿੰਨ ਕੋਡ]")
        contact_str = field("contact", "[ਫ਼ੋਨ/ਈਮੇਲ — ਵਿਕਲਪਿਕ]")
        extra = str(app_data.get("additional_details") or "").strip()
        loc_line = f"{village_str}, {city_str}, ਜ਼ਿਲ੍ਹਾ {district_str}, {state_str} - {pin_str}"
        extra_block = f"\n\nਬਿਨੈਕਾਰ ਵੱਲੋਂ ਦਿੱਤਾ ਵਾਧੂ ਵੇਰਵਾ:\n{extra}" if extra else ""

        letter_text = (
            f"ਮਿਤੀ: {date_str}\n\n"
            f"ਸੇਵਾ ਵਿਖੇ,\n"
            f"{meta['recipient_pa']},\n"
            f"{meta['official_pa']},\n"
            f"[ਦਫ਼ਤਰ ਦਾ ਪਤਾ — ਜਮ੍ਹਾਂ ਕਰਨ ਤੋਂ ਪਹਿਲਾਂ ਪੁਸ਼ਟੀ ਕਰੋ]\n\n"
            f"ਵਿਸ਼ਾ: {meta['subject_pa']} ({loc_line})\n\n"
            f"ਸਤਿਕਾਰਯੋਗ ਸ਼੍ਰੀਮਾਨ/ਸ਼੍ਰੀਮਤੀ ਜੀ,\n\n"
            f"ਮੈਂ ਨਿਮਰਤਾ ਸਹਿਤ ਤੁਹਾਡਾ ਧਿਆਨ {loc_line} ਖੇਤਰ ਨਾਲ ਸਬੰਧਤ ਹੇਠ ਲਿਖੀ ਸਮੱਸਿਆ ਵੱਲ ਦਿਵਾਉਣਾ ਚਾਹੁੰਦਾ/ਚਾਹੁੰਦੀ ਹਾਂ:\n\n"
            f"ਸਮੱਸਿਆ ਦਾ ਵੇਰਵਾ:\n"
            f"\"{complaint}\"{extra_block}\n\n"
            f"ਨਾਗਰਿਕਾਂ ਉੱਤੇ ਪ੍ਰਭਾਵ:\n"
            f"ਇਸ ਸਮੱਸਿਆ ਕਾਰਨ ਇਲਾਕੇ ਦੇ ਨਾਗਰਿਕਾਂ ਨੂੰ ਅਸੁਵਿਧਾ ਅਤੇ ਮੁਸ਼ਕਲਾਂ ਦਾ ਸਾਹਮਣਾ ਕਰਨਾ ਪੈ ਰਿਹਾ ਹੈ। "
            f"ਇੱਥੇ ਸਿਰਫ਼ ਉੱਪਰ ਦਿੱਤੇ ਤੱਥ ਹੀ ਪੇਸ਼ ਕੀਤੇ ਗਏ ਹਨ; ਜੇ ਕੋਈ ਸਹਾਇਕ ਦਸਤਾਵੇਜ਼ ਉਪਲਬਧ ਹੋਵੇ ਤਾਂ ਬਿਨੈਕਾਰ ਨੱਥੀ ਕਰ ਸਕਦੇ ਹਨ।\n\n"
            f"ਬੇਨਤੀ ਕੀਤੀ ਕਾਰਵਾਈ:\n"
            f"ਕਿਰਪਾ ਕਰਕੇ ਇਸ ਸ਼ਿਕਾਇਤ ਦੀ ਜਾਂਚ ਕਰਕੇ ਸਥਾਨਕ ਪੱਧਰ ਉੱਤੇ ਤੱਥਾਂ ਦੀ ਪੁਸ਼ਟੀ ਕੀਤੀ ਜਾਵੇ ਅਤੇ ਜਲਦੀ ਤੋਂ ਜਲਦੀ ਢੁਕਵੀਂ ਸੁਧਾਰਾਤਮਕ ਕਾਰਵਾਈ ਕੀਤੀ ਜਾਵੇ।\n\n"
            f"ਧੰਨਵਾਦ।\n\n"
            f"ਆਪ ਜੀ ਦਾ ਵਿਸ਼ਵਾਸਪਾਤਰ,\n"
            f"{name_str}\n"
            f"ਪਤਾ: {loc_line}\n"
            f"ਸੰਪਰਕ: {contact_str}"
        )
        disclaimer = (
            f"ਇਹ ਅੰਦਾਜ਼ਨ ਮੰਤਰਾਲਾ ਸੁਝਾਅ ({predicted_ministry}) ਦੇ ਆਧਾਰ ਉੱਤੇ ਤਿਆਰ ਕੀਤਾ ਏਆਈ-ਸਹਾਇਤਾ ਪ੍ਰਾਪਤ ਸ਼ਿਕਾਇਤ ਖਰੜਾ ਹੈ। "
            "ਜਮ੍ਹਾਂ ਕਰਨ ਤੋਂ ਪਹਿਲਾਂ ਕਿਰਪਾ ਕਰਕੇ ਪ੍ਰਾਪਤਕਰਤਾ ਅਥਾਰਟੀ ਅਤੇ ਸਾਰੇ ਵੇਰਵਿਆਂ ਦੀ ਪੁਸ਼ਟੀ ਕਰੋ।"
        )

    validation = validate_letter_facts(complaint, letter_text, app_data)

    return {
        "letter_text": letter_text,
        "predicted_ministry": predicted_ministry,
        "official_ministry_name": meta[f"official_{lang}"],
        "output_language": lang,
        "generation_method": "deterministic_template",
        "is_verified_authority": False,
        "disclaimer": disclaimer,
        "placeholders_used": sorted(set(placeholders_used)),
        "sections_included": [
            "recipient", "subject", "salutation", "introduction",
            "problem_description", "location_context", "citizen_impact",
            "requested_action", "closing", "applicant_details",
        ],
        "factual_validation": validation,
    }


def validate_letter_facts(
    complaint: str,
    letter_text: str,
    applicant: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify the generated letter preserves the complaint verbatim and introduces no fabricated facts."""
    app_data = applicant if isinstance(applicant, dict) else {}
    complaint_preserved = complaint in letter_text

    # Ensure no emails or URLs appear unless present in user input
    allowed_source = complaint + " " + " ".join(str(v or "") for v in app_data.values())
    letter_emails = set(_EMAIL_RE.findall(letter_text))
    allowed_emails = set(_EMAIL_RE.findall(allowed_source))
    unsupported_emails = sorted(letter_emails - allowed_emails)

    letter_urls = set(_URL_RE.findall(letter_text))
    allowed_urls = set(_URL_RE.findall(allowed_source))
    unsupported_urls = sorted(letter_urls - allowed_urls)

    return {
        "complaint_verbatim_preserved": complaint_preserved,
        "unsupported_emails_found": unsupported_emails,
        "unsupported_urls_found": unsupported_urls,
        "passed": bool(complaint_preserved and not unsupported_emails and not unsupported_urls),
    }


def _register_unicode_font() -> tuple[str, str]:
    """Register Nirmala UI (Latin + Devanagari + Gurmukhi) if available."""
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    candidates = [
        Path("C:/Windows/Fonts/Nirmala.ttc"),
        Path("/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf"),
        Path("/usr/share/fonts/truetype/freefont/FreeSans.ttf"),
    ]
    font_name = "SahiVibhagUnicode"
    if font_name in pdfmetrics.getRegisteredFontNames():
        return font_name, "registered"

    for path in candidates:
        if path.exists():
            try:
                if path.suffix.lower() == ".ttc":
                    pdfmetrics.registerFont(TTFont(font_name, str(path), subfontIndex=0))
                else:
                    pdfmetrics.registerFont(TTFont(font_name, str(path)))
                return font_name, str(path)
            except Exception:
                continue

    return "Helvetica", "fallback_latin_only"


def render_letter_pdf(letter_text: str, title: str = "Government Grievance Draft") -> tuple[bytes, str]:
    """Render a complaint letter draft to a selectable-text PDF using ReportLab."""
    from xml.sax.saxutils import escape
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    font_name, font_source = _register_unicode_font()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=0.85 * inch,
        rightMargin=0.85 * inch,
        topMargin=0.8 * inch,
        bottomMargin=0.8 * inch,
        title=title,
    )

    body_style = ParagraphStyle(
        "LetterBody",
        fontName=font_name,
        fontSize=10.5,
        leading=15.5,
        spaceAfter=6,
    )
    heading_style = ParagraphStyle(
        "LetterHeading",
        fontName=font_name,
        fontSize=13,
        leading=17,
        spaceAfter=10,
    )
    note_style = ParagraphStyle(
        "LetterNote",
        fontName=font_name,
        fontSize=8.0,
        leading=11,
        spaceBefore=12,
    )

    story = [Paragraph(escape(title), heading_style)]
    for para in str(letter_text or "").split("\n\n"):
        clean_para = escape(para.strip()).replace("\n", "<br/>")
        if clean_para:
            story.append(Paragraph(clean_para, body_style))

    story.append(Spacer(1, 0.15 * inch))
    story.append(Paragraph(
        escape("Draft generated by SahiVibhag 2.0 (AI-assisted routing suggestion). Please verify the recipient and all details before submission."),
        note_style,
    ))

    doc.build(story)
    return buf.getvalue(), font_source
