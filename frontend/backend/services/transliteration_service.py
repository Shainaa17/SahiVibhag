"""Modular transliteration and language-aware normalization service for SahiVibhag 2.0.

Implements two comparable approaches for Roman Hindi (Hinglish) and Roman Punjabi:
  - Approach A (`transliteration`):
      Rule-based phonetic Roman -> Devanagari transliteration applied uniformly
      to Latin words (with zero domain-lexicon rewriting).
  - Approach B (`language_aware`):
      Language-specific spelling/informal-variant normalization + curated
      canonical Devanagari lexicon mapping for government, agriculture, health,
      railways, education, finance, roads, rural development, and labour terms,
      with phonetic fallback for unknown words. Preserves numbers and original
      proper nouns/place names when flagged.

Note: Devanagari (`hi`) and Gurmukhi (`pa`) preserve the exact original
Phase 0/1 pipeline (`clean_text` and `gurmukhi_to_devanagari`).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_DIR.parents[1]
PREPROC_DIR = REPO_ROOT / "UCS551_SahiVibhag" / "04_preprocessing_notebook"
if str(PREPROC_DIR) not in sys.path:
    sys.path.insert(0, str(PREPROC_DIR))

from text_utils import gurmukhi_to_devanagari, normalize_unicode

TOKEN_SPLIT_RE = re.compile(r"([\u0900-\u097F\u0A00-\u0A7F]+|[A-Za-z]+|\d+|[^\w\s])")

# ---------------------------------------------------------------------------
# Approach A: Generic Phonetic Roman -> Devanagari Transliterator
# ---------------------------------------------------------------------------
_DIGRAPH_CONS = [
    ("chh", "छ"), ("sh", "श"), ("kh", "ख"), ("gh", "घ"), ("ch", "च"),
    ("jh", "झ"), ("th", "थ"), ("dh", "ध"), ("ph", "फ"), ("bh", "भ"),
    ("ng", "ंग"), ("ny", "न्य"),
]
_SINGLE_CONS = {
    "k": "क", "g": "ग", "j": "ज", "t": "त", "d": "द", "n": "न",
    "p": "प", "b": "ब", "m": "म", "y": "य", "r": "र", "l": "ल",
    "v": "व", "w": "व", "s": "स", "h": "ह", "f": "फ", "z": "ज",
    "c": "क", "q": "क", "x": "क्स",
}
_INDEP_VOWELS = [
    ("aa", "आ"), ("ee", "ई"), ("oo", "ऊ"), ("ai", "ऐ"), ("au", "औ"),
    ("a", "अ"), ("i", "इ"), ("u", "उ"), ("e", "ए"), ("o", "ओ"),
]
_MATRAS = [
    ("aa", "ा"), ("ee", "ी"), ("oo", "ू"), ("ai", "ै"), ("au", "ौ"),
    ("a", ""), ("i", "ि"), ("u", "ु"), ("e", "े"), ("o", "ो"),
]


def _match_prefix(word: str, pos: int, table: list[tuple[str, str]]) -> tuple[str, int] | None:
    for latin, dev in table:
        if word.startswith(latin, pos):
            return dev, len(latin)
    return None


def phonetic_roman_to_devanagari(word: str) -> str:
    """Rule-based phonetic Roman-to-Devanagari transliterator (Approach A)."""
    w = word.lower()
    if not w.isalpha():
        return word

    out: list[str] = []
    i = 0
    n = len(w)
    prev_was_cons = False

    while i < n:
        c_match = _match_prefix(w, i, _DIGRAPH_CONS)
        if c_match:
            dev, step = c_match
            if prev_was_cons:
                out.append("्")
            out.append(dev)
            i += step
            prev_was_cons = True
            continue

        ch = w[i]
        if ch in _SINGLE_CONS:
            if prev_was_cons:
                out.append("्")
            out.append(_SINGLE_CONS[ch])
            i += 1
            prev_was_cons = True
            continue

        if prev_was_cons:
            v_match = _match_prefix(w, i, _MATRAS)
            if v_match:
                dev, step = v_match
                if dev:
                    out.append(dev)
                i += step
                prev_was_cons = False
                continue
        else:
            v_match = _match_prefix(w, i, _INDEP_VOWELS)
            if v_match:
                dev, step = v_match
                out.append(dev)
                i += step
                prev_was_cons = False
                continue

        out.append(ch)
        i += 1
        prev_was_cons = False

    return "".join(out)


# ---------------------------------------------------------------------------
# Approach B: Language-Aware Normalization Lexicons (Roman -> Canonical Devanagari)
# ---------------------------------------------------------------------------
SPELLING_VARIANTS: dict[str, str] = {
    "nhi": "nahi", "nhin": "nahin", "ni": "nahi", "nai": "nahi",
    "bht": "bahut", "bohot": "bahut", "bohat": "bahut",
    "khrab": "kharab", "kharaab": "kharab",
    "srk": "sadak", "sarak": "sadak", "sadakain": "sadak", "sadkan": "sadak",
    "pani": "paani", "paanee": "paani", "biji": "bijli", "bijlee": "bijli",
    "gav": "gaon", "gaav": "gaon", "gaw": "gaon",
    "schl": "school", "skool": "school", "skul": "school",
    "hsp": "hospital", "hasptal": "hospital", "haspatal": "hospital",
    "aspatal": "hospital", "aspataal": "hospital",
    "railwy": "railway", "relwe": "railway", "relve": "railway", "rel": "rail",
    "kisanon": "kisan", "kisano": "kisan", "kisana": "kisan", "kisaan": "kisan",
    "faslon": "fasal", "faslan": "fasal", "faslen": "fasal",
    "mazdooron": "mazdoor", "mazdooran": "mazdoor", "majdoor": "mazdoor", "majdur": "mazdoor",
    "shramik": "shramik", "shramikon": "shramik", "shramika": "shramik",
    "dawaiyan": "dawai", "dawaian": "dawai", "davai": "dawai", "davaiyan": "dawai", "dawa": "dawai",
    "bachon": "bachche", "bacchon": "bachche", "bachiyan": "bachche", "bache": "bachche",
    "chhatron": "chhatra", "chatra": "chhatra", "vidyarthi": "vidyarthi", "vidyarthiyon": "vidyarthi",
    "karza": "karz", "qarza": "karz", "karj": "karz",
    "tankhwah": "vetan", "tankhah": "vetan", "pagar": "vetan", "vetanman": "vetan",
    "yojna": "yojana", "yojnaon": "yojana",
    "sarkari": "sarkari", "srkari": "sarkari",
    "mgnrega": "manrega", "mnrega": "manrega", "narega": "manrega",
    "chahie": "chahiye", "chahiyen": "chahiye", "chahida": "chahiye", "chahidi": "chahiye",
    "noo": "nu", "wich": "vich", "vch": "vich",
    "saade": "sade", "saada": "sada", "saadi": "sadi",
    "tussi": "tusi", "nal": "naal", "layi": "lai",
    "humare": "hamare", "humara": "hamara", "humari": "hamari",
    "doctors": "doctor", "hospitals": "hospitals", "nurses": "nurses",
    "clinics": "clinic", "medicines": "medicines", "patients": "patients",
    "schools": "school", "colleges": "college", "universities": "university",
    "districts": "district", "villages": "village", "stations": "station",
    "highways": "highway", "bridges": "bridge", "banks": "bank",
    "loans": "loan", "factories": "factory", "salaries": "salary",
}

# Shared government/domain terms mapped to canonical Devanagari matching PIB vocabulary
DOMAIN_ROMAN_TO_DEV: dict[str, str] = {
    # Agriculture
    "kisan": "किसान", "kheti": "खेती", "khetibadi": "खेती", "krishi": "कृषि",
    "fasal": "फसल", "kharif": "खरीफ", "rabi": "रबी", "sinchai": "सिंचाई",
    "beej": "बीज", "urvarak": "उर्वरक", "khad": "खाद", "mandi": "मंडी",
    "msp": "समर्थन मूल्य", "subsidy": "सब्सिडी", "khet": "खेत", "anaj": "अनाज",
    "gehu": "गेहूं", "dhan": "धान", "farmer": "किसान", "farmers": "किसान",
    "crop": "फसल", "crops": "फसल", "irrigation": "सिंचाई", "fertilizer": "उर्वरक",
    "agriculture": "कृषि", "seed": "बीज", "seeds": "बीज",
    # Health
    "hospital": "अस्पताल", "swasthya": "स्वास्थ्य", "sehat": "स्वास्थ्य",
    "doctor": "डॉक्टर", "daktor": "डॉक्टर", "dawai": "दवा", "dawaiya": "दवा",
    "ilaj": "इलाज", "ilaaj": "इलाज", "marij": "मरीज", "mariz": "मरीज",
    "mareez": "मरीज", "bimari": "बीमारी", "beemari": "बीमारी", "teeka": "टीका",
    "tika": "टीका", "tikakaran": "टीकाकरण", "vaccination": "टीकाकरण",
    "ambulance": "एम्बुलेंस", "health": "स्वास्थ्य", "medicine": "दवा",
    "medicines": "दवा", "patient": "मरीज", "patients": "मरीज", "clinic": "क्लिनिक",
    "ayushman": "आयुष्मान", "nurse": "नर्सों", "nursing": "नर्सिंग",
    "treatment": "उपचार", "emergency": "आपातकालीन", "shortage": "कमी",
    "kami": "कमी", "district": "जिला", "health": "स्वास्थ्य",
    "medical": "चिकित्सा", "operation": "ऑपरेशन", "surgery": "सर्जरी",
    "diseases": "बीमारियों", "disease": "बीमारी", "nurses": "नर्सों",
    "available": "उपलब्ध", "time": "समय", "staff": "कर्मचारी",
    "wale": "वाले", "mili": "मिली", "mila": "मिला",
    "dawaiyan": "दवाओं", "dawaian": "दवाओं", "medicines": "दवाओं",
    "patients": "मरीजों", "patient": "मरीज", "bed": "बिस्तर", "beds": "बिस्तर",
    "hospital": "अस्पताल", "hospitals": "अस्पतालों",
    "doctor": "चिकित्सा", "doctors": "चिकित्सा",
    # Railways
    "rail": "रेल", "railway": "रेलवे", "train": "ट्रेन", "trains": "ट्रेन",
    "station": "स्टेशन", "platform": "प्लेटफॉर्म", "ticket": "टिकट",
    "patri": "पटरी", "patari": "पटरी", "gaddi": "ट्रेन", "gadi": "ट्रेन",
    "dibba": "कोच", "coach": "कोच", "engine": "इंजन", "track": "ट्रैक",
    "express": "एक्सप्रेस", "reservation": "आरक्षण", "yatri": "यात्री",
    "kiraya": "किराया", "deri": "देरी", "late": "देरी", "crossing": "क्रॉसिंग",
    "overbridge": "ओवरब्रिज", "irctc": "रेलवे", "railways": "रेलवे",
    # Education
    "school": "स्कूल", "vidyalaya": "विद्यालय", "shiksha": "शिक्षा",
    "sikhiya": "शिक्षा", "padhai": "पढ़ाई", "college": "कॉलेज",
    "university": "विश्वविद्यालय", "shikshak": "शिक्षक", "teacher": "शिक्षक",
    "teachers": "शिक्षक", "master": "शिक्षक", "chhatra": "छात्र",
    "vidyarthi": "छात्र", "student": "छात्र", "students": "छात्र",
    "kitab": "किताब", "kitaben": "किताब", "pariksha": "परीक्षा", "exam": "परीक्षा",
    "scholarship": "छात्रवृत्ति", "chhatravritti": "छात्रवृत्ति",
    "education": "शिक्षा", "degree": "डिग्री", "syllabus": "पाठ्यक्रम",
    "admission": "प्रवेश", "hostel": "छात्रावास", "coaching": "कोचिंग",
    # Finance
    "bank": "बैंक", "banking": "बैंकिंग", "paisa": "रुपये", "paise": "रुपये",
    "rupaya": "रुपये", "rupaye": "रुपये", "tax": "कर", "gst": "जीएसटी",
    "income": "आय", "aay": "आय", "budget": "बजट", "karz": "ऋण", "loan": "ऋण",
    "rin": "ऋण", "byaj": "ब्याज", "vyaj": "ब्याज", "interest": "ब्याज",
    "bima": "बीमा", "insurance": "बीमा", "khata": "खाता", "account": "खाता",
    "pension": "पेंशन", "upi": "यूपीआई", "payment": "भुगतान", "bhugtan": "भुगतान",
    "finance": "वित्त", "vitt": "वित्त", "atm": "एटीएम", "refund": "रिफंड",
    # Road Transport
    "sadak": "सड़क", "road": "सड़क", "roads": "सड़क", "highway": "राजमार्ग",
    "rajmarg": "राजमार्ग", "nh": "राष्ट्रीय राजमार्ग", "pul": "पुल",
    "pull": "पुल", "bridge": "पुल", "toll": "टोल", "bus": "बस",
    "traffic": "यातायात", "yatayat": "यातायात", "accident": "दुर्घटना",
    "durghatna": "दुर्घटना", "gaddhe": "गड्ढे", "gadda": "गड्ढे",
    "parivahan": "परिवहन", "transport": "परिवहन", "license": "लाइसेंस",
    "challan": "चालान", "marg": "मार्ग", "marammat": "मरम्मत", "repair": "मरम्मत",
    "construction": "निर्माण", "nirman": "निर्माण",
    # Rural Development
    "gaon": "गांव", "pind": "गांव", "gram": "ग्राम", "gramin": "ग्रामीण",
    "panchayat": "पंचायत", "manrega": "मनरेगा", "makan": "आवास", "awas": "आवास",
    "pmay": "आवास योजना", "pmgsy": "ग्रामीण सड़क", "rozgar": "रोजगार",
    "rojgar": "रोजगार", "paani": "पानी", "shauchalaya": "शौचालय",
    "bijli": "बिजली", "vikas": "विकास", "village": "गांव", "rural": "ग्रामीण",
    "sanitation": "स्वच्छता", "swachhata": "स्वच्छता", "nali": "नाली",
    "ghar": "आवास", "aanganwadi": "आंगनवाड़ी",
    # Labour
    "mazdoor": "श्रमिक", "shramik": "श्रमिक", "karmchari": "कर्मचारी",
    "worker": "श्रमिक", "workers": "श्रमिक", "labour": "श्रम", "shram": "श्रम",
    "vetan": "वेतन", "salary": "वेतन", "majdoori": "मजदूरी", "mazdoori": "मजदूरी",
    "bhavishya": "भविष्य निधि", "pf": "भविष्य निधि", "epf": "ईपीएफ",
    "epfo": "ईपीएफओ", "esic": "ईएसआईसी", "naukri": "रोजगार", "factory": "कारखाना",
    "karkhana": "कारखाना", "company": "कंपनी", "contract": "संविदा",
    "suraksha": "सुरक्षा", "kaam": "काम", "kamm": "काम", "berozgar": "बेरोजगार",
    "bhatta": "भत्ता", "wages": "मजदूरी", "wage": "मजदूरी",
    # Common government / complaint vocabulary
    "yojana": "योजना", "sarkar": "सरकार", "sarkari": "सरकारी",
    "suvidha": "सुविधा", "vyavastha": "व्यवस्था", "samasya": "समस्या",
    "pareshani": "परेशानी", "shikayat": "शिकायत", "halat": "हालत",
    "kharab": "खराब", "band": "बंद", "chalu": "चालू", "zaroorat": "आवश्यकता",
    "avashyakta": "आवश्यकता", "madad": "सहायता", "sahayata": "सहायता",
    "seva": "सेवा", "laabh": "लाभ", "labh": "लाभ", "rashi": "राशि",
    "bharti": "भर्ती", "niyukti": "नियुक्ति", "zila": "जिला", "jila": "जिला",
    "kshetra": "क्षेत्र", "ilaka": "क्षेत्र", "shehar": "शहर", "desh": "देश",
    "scheme": "योजना", "facility": "सुविधा", "service": "सेवा", "services": "सेवा",
    "government": "सरकार", "money": "राशि", "fund": "निधि", "funds": "निधि",
}

HINDI_FUNCTION_TO_DEV: dict[str, str] = {
    "mere": "मेरे", "mera": "मेरा", "meri": "मेरी", "hamare": "हमारे",
    "hamari": "हमारी", "hamara": "हमारा", "mein": "में", "me": "में",
    "ka": "का", "ki": "की", "ke": "के", "ko": "को", "se": "से",
    "hai": "है", "hain": "हैं", "nahi": "नहीं", "nahin": "नहीं",
    "aur": "और", "ya": "या", "bahut": "बहुत", "chahiye": "चाहिए",
    "liye": "लिए", "par": "पर", "bhi": "भी", "kuch": "कुछ",
    "karne": "करने", "kiya": "किया", "diya": "दिया", "gaya": "गया",
    "gayi": "गई", "hoga": "होगा", "ho": "हो", "raha": "रहा",
    "rahi": "रही", "rahe": "रहे", "kripya": "कृपया", "abhi": "अभी",
    "saal": "साल", "sal": "साल", "mahine": "महीने",
}

PUNJABI_FUNCTION_TO_DEV: dict[str, str] = {
    "sade": "हमारे", "sada": "हमारा", "sadi": "हमारी", "tuhade": "आपके",
    "tuhada": "आपका", "tuhadi": "आपकी", "mere": "मेरे", "da": "का",
    "di": "की", "de": "के", "diyan": "की", "nu": "को", "vich": "में",
    "ton": "से", "han": "हैं", "hai": "है", "si": "था", "te": "और",
    "ate": "और", "naal": "साथ", "lai": "लिए", "vi": "भी", "nahi": "नहीं",
    "chahiye": "चाहिए", "kita": "किया", "kiti": "की", "ditta": "दिया",
    "ditti": "दी", "hoya": "हुआ", "hoi": "हुई", "riha": "रहा",
    "bahut": "बहुत", "vadh": "अधिक", "ghatt": "कम", "saal": "साल",
    "mahine": "महीने", "ethe": "यहाँ", "ithe": "यहाँ", "hun": "अब",
    "ajj": "आज", "lokan": "लोगों", "loka": "लोगों", "loki": "लोगों",
}


def _preserve_entity(token: str) -> bool:
    """Keep numbers, acronyms in ALL CAPS (length>=2), and pure codes unchanged."""
    if token.isdigit():
        return True
    if len(token) >= 2 and token.isupper() and token.isalpha():
        return token.lower() not in DOMAIN_ROMAN_TO_DEV
    return False


def normalize_text(
    text: str,
    language: str,
    method: str = "language_aware",
) -> dict[str, Any]:
    """Normalize input text into Devanagari compatible with the trained classifier.

    Args:
        text: Input string (Hindi, Punjabi, Hinglish, Roman Punjabi, or mixed).
        language: One of `"hi"`, `"pa"`, `"hi-Latn"`, `"pa-Latn"`, `"mixed"`, `"en"`.
        method: `"none"` | `"transliteration"` (Approach A) | `"language_aware"` (Approach B).
    """
    raw = normalize_unicode(str(text or "").strip())

    # Preserve existing pipelines verbatim for native Indic scripts
    if language == "hi":
        return {
            "original_text": raw,
            "normalized_text": raw,
            "method": "native_devanagari",
            "language": "hi",
            "mapped_tokens": 0,
            "phonetic_fallback_tokens": 0,
            "preserved_entities": 0,
        }

    if language == "pa":
        trans = gurmukhi_to_devanagari(raw)
        return {
            "original_text": raw,
            "normalized_text": trans,
            "method": "gurmukhi_to_devanagari",
            "language": "pa",
            "mapped_tokens": 0,
            "phonetic_fallback_tokens": 0,
            "preserved_entities": 0,
        }

    if method == "none":
        return {
            "original_text": raw,
            "normalized_text": raw,
            "method": "none",
            "language": language,
            "mapped_tokens": 0,
            "phonetic_fallback_tokens": 0,
            "preserved_entities": 0,
        }

    tokens = TOKEN_SPLIT_RE.findall(raw)
    out_tokens: list[str] = []
    mapped = 0
    fallback = 0
    preserved = 0

    func_lexicon = (
        PUNJABI_FUNCTION_TO_DEV if language == "pa-Latn"
        else HINDI_FUNCTION_TO_DEV if language == "hi-Latn"
        else {**HINDI_FUNCTION_TO_DEV, **PUNJABI_FUNCTION_TO_DEV}
    )

    for tok in tokens:
        # Native Devanagari kept as-is
        if any(0x0900 <= ord(c) <= 0x097F for c in tok):
            out_tokens.append(tok)
            continue
        # Native Gurmukhi transliterated via existing UCS551 pipeline
        if any(0x0A00 <= ord(c) <= 0x0A7F for c in tok):
            out_tokens.append(gurmukhi_to_devanagari(tok))
            mapped += 1
            continue
        # Numbers and unmapped acronyms preserved verbatim
        if _preserve_entity(tok):
            out_tokens.append(tok)
            preserved += 1
            continue
        # Non-Latin punctuation preserved
        if not tok.isalpha():
            out_tokens.append(tok)
            continue

        low = tok.lower()
        if method == "transliteration":
            # Approach A: pure phonetic transliteration (no domain dictionary)
            out_tokens.append(phonetic_roman_to_devanagari(low))
            fallback += 1
        else:
            # Approach B: spelling normalization -> domain/function lexicon -> phonetic fallback
            canon = SPELLING_VARIANTS.get(low, low)
            if canon in DOMAIN_ROMAN_TO_DEV:
                out_tokens.append(DOMAIN_ROMAN_TO_DEV[canon])
                mapped += 1
            elif canon in func_lexicon:
                out_tokens.append(func_lexicon[canon])
                mapped += 1
            elif low in DOMAIN_ROMAN_TO_DEV:
                out_tokens.append(DOMAIN_ROMAN_TO_DEV[low])
                mapped += 1
            else:
                out_tokens.append(phonetic_roman_to_devanagari(canon))
                fallback += 1

    normalized = " ".join(out_tokens)
    normalized = re.sub(r"\s+([,.!?;:])", r"\1", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()

    return {
        "original_text": raw,
        "normalized_text": normalized,
        "method": method,
        "language": language,
        "mapped_tokens": mapped,
        "phonetic_fallback_tokens": fallback,
        "preserved_entities": preserved,
    }
