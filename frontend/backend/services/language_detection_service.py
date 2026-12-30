"""Modular 4-script language and script detection service for SahiVibhag 2.0.

Distinguishes:
  - hi          : Devanagari Hindi
  - pa          : Gurmukhi Punjabi
  - hi-Latn     : Hinglish (Roman Hindi)
  - pa-Latn     : Roman Punjabi
  - mixed       : Mixed Indic + Latin / multi-script input
  - en          : Primarily English (Latin without strong Hindi/Punjabi markers)
  - unknown     : Too short, digits/punctuation only, or unsupported script

Note: Heuristic marker scores are returned strictly as uncalibrated
relative confidence indicators (`heuristic_score`), NOT calibrated probabilities.
"""

from __future__ import annotations

import re
from typing import Any

WORD_RE = re.compile(r"[A-Za-z']+")

# Distinctive high-signal Roman Hindi function words & common complaint markers
ROMAN_HINDI_MARKERS: dict[str, float] = {
    "mein": 2.2, "me": 0.9, "mai": 1.2, "ka": 1.6, "ki": 1.6, "ke": 1.6,
    "ko": 1.6, "se": 1.3, "hai": 1.8, "hain": 2.0, "tha": 1.8, "thi": 1.8,
    "the": 0.3, "nahi": 2.0, "nahin": 2.2, "nhi": 2.0, "kya": 1.8, "aur": 1.8,
    "hum": 1.6, "hamare": 2.4, "hamari": 2.4, "hamara": 2.4, "mera": 2.0,
    "mere": 1.5, "meri": 2.0, "gaon": 2.5, "gav": 2.2, "shehar": 1.8,
    "bahut": 2.2, "kharab": 1.6, "sadak": 1.8, "paani": 1.8, "pani": 1.4,
    "bijli": 1.8, "shikayat": 2.0, "kripya": 2.4, "chahiye": 2.4, "chahie": 2.2,
    "kisan": 1.2, "kisano": 2.0, "kisanon": 2.2, "fasal": 1.8, "faslon": 2.0,
    "hospital": 0.4, "aspatal": 1.8, "dawa": 1.6, "dawai": 2.0, "dawaiyan": 2.2,
    "school": 0.4, "shiksha": 2.0, "padhai": 2.0, "bachon": 2.0, "bacchon": 2.0,
    "chhatra": 2.0, "naukri": 1.8, "berozgar": 2.0, "mazdoor": 1.8, "majdoor": 1.8,
    "vetan": 2.2, "karj": 1.8, "bima": 1.4, "yojana": 1.4, "sarkar": 1.5,
    "sarkari": 1.5, "mantralaya": 2.0, "suvidha": 1.6, "vyavastha": 2.4,
    "samasya": 2.2, "pareshani": 2.0, "diya": 1.6, "kiya": 1.6, "gaya": 1.8,
    "gayi": 2.0, "ho": 0.8, "raha": 1.8, "rahi": 1.8, "rahe": 1.8, "liye": 2.0,
    "bhi": 1.8, "wale": 1.8, "wala": 1.6, "wali": 1.6, "kuch": 1.6, "yahan": 2.2,
    "wahan": 2.2, "kyunki": 2.2, "abhi": 1.8, "kabhi": 1.8, "apne": 1.8,
    "apna": 1.8, "sabhi": 1.8, "hoga": 2.0, "hogi": 2.0, "jaega": 2.0,
    "jayega": 2.0, "di": 0.0, "da": 0.0, "nu": 0.0,
}

# Distinctive high-signal Roman Punjabi function words & common complaint markers
ROMAN_PUNJABI_MARKERS: dict[str, float] = {
    "sade": 2.8, "saade": 2.8, "sada": 2.8, "saada": 2.8, "sadi": 2.8,
    "tuhade": 2.8, "tuhada": 2.8, "tuhadi": 2.8, "tusi": 2.6, "tussi": 2.8,
    "assi": 2.6, "asi": 2.2, "mainu": 2.6, "sanu": 2.8, "saanu": 2.8,
    "ohna": 2.6, "ehna": 2.6, "da": 2.4, "di": 2.3, "de": 1.7, "diyan": 2.6,
    "dian": 2.4, "nu": 2.6, "noo": 2.4, "vich": 2.8, "vch": 2.2, "wich": 2.6,
    "ton": 2.6, "toh": 1.6, "han": 1.8, "ne": 1.1, "si": 2.2, "c": 0.8,
    "te": 2.2, "ate": 2.6, "atte": 2.6, "naal": 2.8, "nal": 2.2, "lai": 2.4,
    "layi": 2.6, "vi": 2.2, "wi": 2.0, "v": 0.6, "nahi": 0.8, "nahin": 0.6,
    "ni": 1.5, "nai": 1.6, "pind": 3.0, "pinda": 2.8, "shehar": 0.8, "shehr": 1.6,
    "kisan": 0.8, "kisana": 2.4, "kisanon": 0.2, "kheti": 2.2, "khetibadi": 2.8,
    "fasal": 1.2, "faslan": 2.6, "bijli": 1.0, "paani": 1.0, "pani": 0.8,
    "sadak": 1.0, "sadkan": 2.6, "pull": 1.6, "gaddi": 2.6, "gaddiyan": 2.6,
    "haspatal": 2.2, "dawaian": 2.4, "dawaiyan": 0.8, "ilaj": 1.4, "marij": 1.6,
    "mariz": 1.4, "sehmat": 1.0, "sehat": 1.8, "padhai": 0.8, "sikhiya": 2.6,
    "vidyarthi": 1.6, "bache": 1.4, "bachiyan": 2.6, "rozgar": 1.2, "naukri": 0.8,
    "mazdoor": 0.8, "mazdooran": 2.6, "tankhah": 2.2, "karza": 2.2, "karz": 0.6,
    "paise": 1.4, "rakam": 1.2, "bima": 0.6, "yojna": 1.4, "sarkar": 0.8,
    "mantralay": 1.2, "halat": 1.4, "bohat": 2.4, "bahut": 0.6, "zyada": 1.0,
    "vadh": 2.4, "ghatt": 2.6, "kharab": 1.0, "theek": 1.2, "chahidi": 2.8,
    "chahida": 2.8, "chahide": 2.8, "karo": 1.0, "karni": 2.0, "karna": 1.4,
    "ditta": 2.6, "ditti": 2.6, "dite": 2.4, "kita": 2.6, "kiti": 2.6, "kite": 2.2,
    "gaya": 0.5, "gayi": 0.5, "hoya": 2.6, "hoi": 2.4, "hoye": 2.4, "rahe": 0.8,
    "riha": 2.6, "rahi": 0.8, "hunda": 2.6, "hundi": 2.6, "hunde": 2.6,
    "mil": 1.0, "mile": 1.0, "milya": 2.6, "miliya": 2.6, "nah": 0.6, "ji": 1.4,
    "ethe": 2.6, "ithe": 2.6, "othe": 2.6, "uthe": 2.6, "sabh": 1.8, "kujh": 2.6,
    "kuchh": 1.2, "koi": 1.0, "kyonki": 1.2, "kyunki": 0.5, "hun": 2.6, "ajj": 2.6,
    "kal": 0.8, "pichle": 1.6, "saal": 1.0, "mahine": 1.0, "vadda": 2.6, "vaddi": 2.6,
    "chhota": 1.0, "nikki": 2.4, "loka": 2.6, "lokan": 2.8, "loki": 2.6, "ghar": 1.0,
    "gharan": 2.6, "bina": 1.2, "band": 1.0, "chalu": 1.0, "jaldi": 1.2, "kamm": 2.6,
    "kam": 0.8, "punjab": 2.2, "amritsar": 2.0, "ludhiana": 2.0, "jalandhar": 2.0,
    "patiala": 2.0, "bathinda": 2.0, "mohali": 2.0,
}

# Common English words to avoid misclassifying plain English as Roman Hindi/Punjabi
COMMON_ENGLISH_MARKERS: set[str] = {
    "the", "is", "are", "was", "were", "have", "has", "had", "not", "been",
    "this", "that", "these", "those", "with", "from", "there", "their", "they",
    "would", "could", "should", "will", "shall", "please", "request", "kindly",
    "complaint", "regarding", "ministry", "government", "department", "district",
    "village", "road", "water", "electricity", "hospital", "school", "railway",
    "station", "train", "farmer", "farmers", "salary", "workers", "loan", "bank",
    "poor", "condition", "problem", "issue", "service", "services", "public",
    "repair", "repaired", "years", "months", "since", "very", "no", "in", "of",
    "for", "and", "to", "on", "at", "by", "our", "my", "we", "need", "needs",
}

LANGUAGE_LABELS = {
    "hi": "Hindi (Devanagari)",
    "pa": "Punjabi (Gurmukhi)",
    "hi-Latn": "Hinglish (Roman Hindi)",
    "pa-Latn": "Roman Punjabi",
    "mixed": "Mixed-Script / Code-Switched",
    "en": "English (Latin)",
    "unknown": "Unknown / Unsupported",
}


def count_scripts(text: str) -> dict[str, int]:
    dev = gur = lat = digits = other = 0
    for ch in text or "":
        c = ord(ch)
        if 0x0900 <= c <= 0x097F:
            dev += 1
        elif 0x0A00 <= c <= 0x0A7F:
            gur += 1
        elif (0x41 <= c <= 0x5A) or (0x61 <= c <= 0x7A):
            lat += 1
        elif ch.isdigit():
            digits += 1
        elif not ch.isspace():
            other += 1
    return {
        "devanagari": dev,
        "gurmukhi": gur,
        "latin": lat,
        "digits": digits,
        "other": other,
    }


def _score_roman_tokens(tokens: list[str]) -> tuple[float, float, float, list[str], list[str]]:
    hi_score = 0.0
    pa_score = 0.0
    en_score = 0.0
    hi_hits: list[str] = []
    pa_hits: list[str] = []

    for tok in tokens:
        if tok in ROMAN_HINDI_MARKERS and ROMAN_HINDI_MARKERS[tok] > 0:
            hi_score += ROMAN_HINDI_MARKERS[tok]
            hi_hits.append(tok)
        if tok in ROMAN_PUNJABI_MARKERS and ROMAN_PUNJABI_MARKERS[tok] > 0:
            pa_score += ROMAN_PUNJABI_MARKERS[tok]
            pa_hits.append(tok)
        if tok in COMMON_ENGLISH_MARKERS:
            en_score += 1.0

    # Distinctive bigram clues
    joined = " ".join(tokens)
    if re.search(r"\b(mere|humare|hamare|apne)\s+(gaon|shehar|kshetra)\s+mein\b", joined):
        hi_score += 3.0
    if re.search(r"\b(ki\s+halat|nahi\s+hai|nahin\s+hai|kar\s+rahe|ke\s+liye)\b", joined):
        hi_score += 2.2
    if re.search(r"\b(sade|saade|mere|tuhade)\s+pind\s+(di|da|de|vich)\b", joined):
        pa_score += 3.2
    if re.search(r"\b(nahi\s+han|kita\s+gaya|ditta\s+jave|chahida\s+hai|chahidi\s+hai|di\s+halat)\b", joined):
        pa_score += 2.5

    return hi_score, pa_score, en_score, hi_hits, pa_hits


def detect_script_and_language(text: str) -> dict[str, Any]:
    """Detect language, script, and uncalibrated heuristic indicator."""
    raw = str(text or "").strip()
    if not raw:
        return {
            "detected_language": "unknown",
            "language_label": LANGUAGE_LABELS["unknown"],
            "detected_script": "none",
            "heuristic_score": 0.0,
            "uncertainty": "high",
            "detection_method": "empty_input",
            "script_counts": count_scripts(""),
            "roman_marker_scores": {"hi-Latn": 0.0, "pa-Latn": 0.0, "en": 0.0},
            "is_mixed_script": False,
            "calibration_note": "Heuristic indicator only — not a calibrated probability.",
        }

    counts = count_scripts(raw)
    dev, gur, lat = counts["devanagari"], counts["gurmukhi"], counts["latin"]
    alpha_total = dev + gur + lat

    if alpha_total == 0:
        return {
            "detected_language": "unknown",
            "language_label": LANGUAGE_LABELS["unknown"],
            "detected_script": "digits_or_symbols",
            "heuristic_score": 0.0,
            "uncertainty": "high",
            "detection_method": "no_alphabetic_chars",
            "script_counts": counts,
            "roman_marker_scores": {"hi-Latn": 0.0, "pa-Latn": 0.0, "en": 0.0},
            "is_mixed_script": False,
            "calibration_note": "Heuristic indicator only — not a calibrated probability.",
        }

    dev_ratio = dev / alpha_total
    gur_ratio = gur / alpha_total
    lat_ratio = lat / alpha_total

    # Detect true multi-script mixing (e.g., Devanagari + significant English/Latin)
    is_mixed_script = (
        (dev_ratio >= 0.15 and gur_ratio >= 0.15)
        or (dev_ratio >= 0.20 and lat_ratio >= 0.25)
        or (gur_ratio >= 0.20 and lat_ratio >= 0.25)
    )

    if gur_ratio >= 0.35:
        uncertainty = "low" if gur_ratio >= 0.70 else "medium"
        return {
            "detected_language": "pa",
            "language_label": LANGUAGE_LABELS["pa"],
            "detected_script": "Gurmukhi" if not is_mixed_script else "Gurmukhi+Latin",
            "heuristic_score": round(gur_ratio, 4),
            "uncertainty": uncertainty,
            "detection_method": "unicode_script_ratio",
            "script_counts": counts,
            "roman_marker_scores": {"hi-Latn": 0.0, "pa-Latn": 0.0, "en": 0.0},
            "is_mixed_script": is_mixed_script,
            "calibration_note": "Script character ratio — not a calibrated probability.",
        }

    if dev_ratio >= 0.35:
        uncertainty = "low" if dev_ratio >= 0.70 else "medium"
        return {
            "detected_language": "hi",
            "language_label": LANGUAGE_LABELS["hi"],
            "detected_script": "Devanagari" if not is_mixed_script else "Devanagari+Latin",
            "heuristic_score": round(dev_ratio, 4),
            "uncertainty": uncertainty,
            "detection_method": "unicode_script_ratio",
            "script_counts": counts,
            "roman_marker_scores": {"hi-Latn": 0.0, "pa-Latn": 0.0, "en": 0.0},
            "is_mixed_script": is_mixed_script,
            "calibration_note": "Script character ratio — not a calibrated probability.",
        }

    if is_mixed_script:
        return {
            "detected_language": "mixed",
            "language_label": LANGUAGE_LABELS["mixed"],
            "detected_script": "Mixed",
            "heuristic_score": round(max(dev_ratio, gur_ratio, lat_ratio), 4),
            "uncertainty": "medium",
            "detection_method": "unicode_mixed_ratio",
            "script_counts": counts,
            "roman_marker_scores": {"hi-Latn": 0.0, "pa-Latn": 0.0, "en": 0.0},
            "is_mixed_script": True,
            "calibration_note": "Script character ratio — not a calibrated probability.",
        }

    # Latin-script text: distinguish Roman Punjabi, Roman Hindi, English, or mixed
    tokens = [t.lower() for t in WORD_RE.findall(raw)]
    hi_score, pa_score, en_score, hi_hits, pa_hits = _score_roman_tokens(tokens)
    total_signal = hi_score + pa_score

    scores_dict = {
        "hi-Latn": round(hi_score, 3),
        "pa-Latn": round(pa_score, 3),
        "en": round(en_score, 3),
    }

    if total_signal < 1.5:
        if en_score >= 2.0:
            lang, method = "en", "latin_english_markers"
            heur = round(en_score / max(len(tokens), 1), 4)
            unc = "medium"
        else:
            lang, method = "unknown", "latin_insufficient_markers"
            heur = 0.0
            unc = "high"
        return {
            "detected_language": lang,
            "language_label": LANGUAGE_LABELS[lang],
            "detected_script": "Latin",
            "heuristic_score": min(heur, 1.0),
            "uncertainty": unc,
            "detection_method": method,
            "script_counts": counts,
            "roman_marker_scores": scores_dict,
            "is_mixed_script": False,
            "matched_markers": {"hi-Latn": hi_hits[:8], "pa-Latn": pa_hits[:8]},
            "calibration_note": "Heuristic marker score — not a calibrated probability.",
        }

    diff = abs(pa_score - hi_score)
    dominance = max(pa_score, hi_score) / max(total_signal, 1e-6)

    if pa_score > hi_score and (diff >= 1.2 or pa_score >= 1.35 * max(hi_score, 0.1)):
        lang = "pa-Latn"
        method = "roman_punjabi_lexical_and_bigram_markers"
    elif hi_score > pa_score and (diff >= 1.2 or hi_score >= 1.35 * max(pa_score, 0.1)):
        lang = "hi-Latn"
        method = "roman_hindi_lexical_and_bigram_markers"
    else:
        lang = "mixed"
        method = "ambiguous_roman_indic_markers"

    if dominance >= 0.72 and diff >= 3.0:
        unc = "low"
    elif dominance >= 0.58 and diff >= 1.2:
        unc = "medium"
    else:
        unc = "high"

    return {
        "detected_language": lang,
        "language_label": LANGUAGE_LABELS[lang],
        "detected_script": "Latin",
        "heuristic_score": round(dominance, 4),
        "uncertainty": unc,
        "detection_method": method,
        "script_counts": counts,
        "roman_marker_scores": scores_dict,
        "is_mixed_script": False,
        "matched_markers": {"hi-Latn": hi_hits[:8], "pa-Latn": pa_hits[:8]},
        "calibration_note": "Heuristic marker score — not a calibrated probability.",
    }
