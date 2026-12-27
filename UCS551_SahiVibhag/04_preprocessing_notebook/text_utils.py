import html
import re
import unicodedata

MINISTRY_PATTERNS = [
    r"कृषि\s*एवं\s*किसान\s*कल्याण\s*मंत्रालय",
    r"कृषि\s*और\s*किसान\s*कल्याण\s*मंत्रालय",
    r"कृषि\s*मंत्रालय",
    r"स्वास्थ्य\s*एवं\s*परिवार\s*कल्याण\s*मंत्रालय",
    r"स्वास्थ्य\s*और\s*परिवार\s*कल्याण\s*मंत्रालय",
    r"स्वास्थ्य\s*मंत्रालय",
    r"रेल\s*मंत्रालय",
    r"भारतीय\s*रेल",
    r"शिक्षा\s*मंत्रालय",
    r"वित्त\s*मंत्रालय",
    r"सड़क\s*परिवहन\s*एवं\s*राजमार्ग\s*मंत्रालय",
    r"सड़क\s*परिवहन\s*और\s*राजमार्ग\s*मंत्रालय",
    r"ग्रामीण\s*विकास\s*मंत्रालय",
    r"श्रम\s*और\s*रोजगार\s*मंत्रालय",
    r"श्रम\s*एवं\s*रोजगार\s*मंत्रालय",
    r"जल\s*शक्ति\s*मंत्रालय",
    r"उपभोक्ता\s*कार्य,?\s*खाद्य\s*एवं\s*सार्वजनिक\s*वित्त?रण\s*मंत्रालय",
    r"ਖੇਤੀਬਾੜੀ\s*(?:ਅਤੇ|ਤੇ)?\s*(?:ਕਿਸਾਨ\s*ਭਲਾਈ\s*)?ਮੰਤਰਾਲਾ",
    r"ਸਿਹਤ\s*(?:ਅਤੇ|ਤੇ)?\s*ਪਰਿਵਾਰ\s*ਭਲਾਈ\s*ਮੰਤਰਾਲਾ",
    r"ਰੇਲ\s*ਮੰਤਰਾਲਾ",
    r"ਸਿੱਖਿਆ\s*ਮੰਤਰਾਲਾ",
    r"ਵਿੱਤ\s*ਮੰਤਰਾਲਾ",
    r"ਸੜਕੀ\s*ਆਵਾਜਾਈ\s*(?:ਅਤੇ|ਤੇ)?\s*ਰਾਜਮਾਰਗ\s*ਮੰਤਰਾਲਾ",
    r"ਪੇਂਡੂ\s*ਵਿਕਾਸ\s*ਮੰਤਰਾਲਾ",
    r"ਕਿਰਤ\s*(?:ਅਤੇ|ਤੇ)?\s*ਰੋ[ਜ਼ਜ਼]ਗਾਰ\s*ਮੰਤਰਾਲਾ",
    r"ਜਲ\s*ਸ਼ਕਤੀ\s*ਮੰਤਰਾਲਾ",
    r"ਜਲ\s*ਸ਼ਕਤੀ\s*ਮੰਤਰਾਲਾ",
    r"ਖਪਤਕਾਰ\s*ਮਾਮਲੇ,?\s*ਖੁਰਾਕ\s*ਅਤੇ\s*ਜਨਤਕ\s*ਵੰਡ\s*ਮੰਤਰਾਲਾ",
    r"ministry\s+of\s+agriculture\s*(?:and|&)?\s*farmers?\s*welfare",
    r"ministry\s+of\s+health\s*(?:and|&)?\s*family\s*welfare",
    r"ministry\s+of\s+railways",
    r"ministry\s+of\s+education",
    r"ministry\s+of\s+finance",
    r"ministry\s+of\s+road\s+transport\s*(?:and|&)?\s*highways?",
    r"ministry\s+of\s+rural\s+development",
    r"ministry\s+of\s+labour\s*(?:and|&)?\s*employment",
]

MINISTER_PATTERNS = [
    r"शिवराज\s*सिंह\s*चौहान",
    r"नरेंद्र\s*सिंह\s*तोमर",
    r"अर्जुन\s*मुंडा",
    r"जगत\s*प्रकाश\s*नड्डा",
    r"जे\.?\s*पी\.?\s*नड्डा",
    r"मनसुख\s*मांडविया",
    r"अश्विनी\s*वैष्णव",
    r"धर्मेंद्र\s*प्रधान",
    r"निर्मला\s*सीतारमण",
    r"नितिन\s*गडकरी",
    r"नितिन\s*जयराम\s*गडकरी",
    r"गिरिराज\s*सिंह",
    r"भूपेंद्र\s*यादव",
    r"सी\.?\s*आर\.?\s*पाटिल",
    r"गजेंद्र\s*सिंह\s*शेखावत",
    r"प्रह्लाद\s*जोशी",
    r"पीयूष\s*गोयल",
    r"ਸ਼ਿਵਰਾਜ\s*ਸਿੰਘ\s*ਚੌਹਾਨ",
    r"ਨਰਿੰਦਰ\s*ਸਿੰਘ\s*ਤੋਮਰ",
    r"ਜੇ\.?\s*ਪੀ\.?\s*ਨੱਡਾ",
    r"ਮਨਸੁਖ\s*ਮਾਂਡਵੀਆ",
    r"ਅਸ਼ਵਨੀ\s*ਵੈਸ਼ਨਵ",
    r"ਅਸ਼ਵਨੀ\s*ਵੈਸ਼ਨਵ",
    r"ਧਰਮਿੰਦਰ\s*ਪ੍ਰਧਾਨ",
    r"ਨਿਰਮਲਾ\s*ਸੀਤਾਰਮਨ",
    r"ਨਿਤਿਨ\s*ਗਡਕਰੀ",
    r"ਗਿਰੀਰਾਜ\s*ਸਿੰਘ",
    r"ਭੂਪਿੰਦਰ\s*ਯਾਦਵ",
]

DATELINE_PATTERNS = [
    r"प्रविष्टि\s*तिथि\s*:.*?(?:PIB\s*\w+)?",
    r"नई\s*दिल्ली\s*[,:\-–—]?\s*\d{1,2}\s+\S+\s*,?\s*\d{4}",
    r"ਨਵੀਂ\s*ਦਿੱਲੀ\s*[,:\-–—]?\s*\d{1,2}\s+\S+\s*,?\s*\d{4}",
    r"by\s+PIB\s+[A-Za-z]+",
    r"PIB\s+(?:Delhi|Chandigarh|Headquarters)",
    r"\*{3,}",
    r"[-–—]{4,}",
]

SIGNATURE_PATTERNS = [
    r"(?:एमजी|एमएस|पीके|केपी|एसएस|एआर|वाईबी|एमआर|आरके|एसके)\s*/\s*[क-हअ-औ\s/]{1,25}$",
    r"[A-Z]{2,4}\s*/\s*[A-Z]{2,4}(?:\s*/\s*[A-Z0-9]{1,6})*\s*$",
    r"\(\s*रिलीज\s*आईडी\s*:?\s*\d+\s*\)",
    r"Release\s*ID\s*:?\s*\d+",
]

HINDI_STOPWORDS = {
    "के", "का", "की", "को", "में", "से", "है", "हैं", "था", "थी", "थे", "पर",
    "और", "या", "एक", "यह", "वह", "इस", "उस", "इन", "उन", "ने", "भी", "ही",
    "तो", "कि", "जो", "कर", "करने", "किया", "गया", "गई", "गए", "होगा", "होगी",
    "होंगे", "हो", "रहा", "रही", "रहे", "लिए", "साथ", "द्वारा", "तक", "बाद",
    "पहले", "अब", "जब", "तब", "अगर", "एवं", "तथा", "एवम", "अपनी", "अपने",
    "अपना", "सभी", "कोई", "कुछ", "बहुत", "अधिक", "कम", "रूप", "होता", "होती",
    "होते", "जाता", "जाती", "जाते", "सकता", "सकती", "सकते", "जा", "दी", "दिया",
    "दिए", "हुए", "हुई", "हुआ", "रखने", "होने", "करता", "करती", "करते", "नहीं",
    "ना", "वाले", "वाली", "वाला", "उन्हें", "उनके", "उनकी", "उनका", "इसके",
    "इसकी", "इसका", "जिन्हें", "जिसके", "जिसकी", "जिसका", "ये", "वे", "मैं",
    "हम", "आप", "तुम", "आज", "कल", "कहा", "बताया", "गयी", "किये", "जाएगा",
    "जाएगी", "श्री", "श्रीमती", "डॉ", "सुश्री",
}

PUNJABI_STOPWORDS = {
    "ਦੇ", "ਦਾ", "ਦੀ", "ਦੀਆਂ", "ਨੂੰ", "ਵਿੱਚ", "ਵਿਚ", "ਤੋਂ", "ਹੈ", "ਹਨ", "ਸੀ",
    "ਸਨ", "ਤੇ", "ਅਤੇ", "ਜਾਂ", "ਇੱਕ", "ਇਕ", "ਇਹ", "ਉਹ", "ਇਸ", "ਉਸ", "ਨੇ", "ਵੀ",
    "ਹੀ", "ਤਾਂ", "ਕਿ", "ਜੋ", "ਕਰ", "ਕਰਨ", "ਕੀਤਾ", "ਕੀਤੀ", "ਕੀਤੇ", "ਗਿਆ", "ਗਈ",
    "ਗਏ", "ਹੋਵੇਗਾ", "ਹੋਵੇਗੀ", "ਹੋ", "ਰਿਹਾ", "ਰਹੀ", "ਰਹੇ", "ਲਈ", "ਨਾਲ", "ਦੁਆਰਾ",
    "ਤੱਕ", "ਬਾਅਦ", "ਪਹਿਲਾਂ", "ਹੁਣ", "ਜਦੋਂ", "ਤਦ", "ਜੇ", "ਆਪਣੀ", "ਆਪਣੇ", "ਆਪਣਾ",
    "ਸਭ", "ਕੋਈ", "ਕੁਝ", "ਬਹੁਤ", "ਵੱਧ", "ਘੱਟ", "ਹੁੰਦਾ", "ਹੁੰਦੀ", "ਹੁੰਦੇ", "ਜਾਂਦਾ",
    "ਜਾਂਦੀ", "ਜਾਂਦੇ", "ਸਕਦਾ", "ਸਕਦੀ", "ਸਕਦੇ", "ਦਿੱਤਾ", "ਦਿੱਤੀ", "ਦਿੱਤੇ", "ਹੋਏ",
    "ਹੋਈ", "ਹੋਇਆ", "ਨਹੀਂ", "ਵਾਲੇ", "ਵਾਲੀ", "ਵਾਲਾ", "ਉਨ੍ਹਾਂ", "ਇਨ੍ਹਾਂ", "ਅੱਜ",
    "ਕਿਹਾ", "ਦੱਸਿਆ", "ਸ਼੍ਰੀ", "ਸ਼੍ਰੀ", "ਡਾ",
}

STOPWORDS = HINDI_STOPWORDS | PUNJABI_STOPWORDS

MINISTRY_RE = re.compile("|".join(MINISTRY_PATTERNS), re.IGNORECASE)
MINISTER_RE = re.compile("|".join(MINISTER_PATTERNS), re.IGNORECASE)
DATELINE_RE = re.compile("|".join(DATELINE_PATTERNS), re.IGNORECASE)
SIGNATURE_RE = re.compile("|".join(SIGNATURE_PATTERNS), re.IGNORECASE)
HTML_TAG_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
ZW_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\xa0]")
TOKEN_RE = re.compile(r"[\u0900-\u097F\u0A00-\u0A7F]+|[A-Za-z]+|\d+")


def strip_html(text):
    text = html.unescape(text or "")
    text = HTML_TAG_RE.sub(" ", text)
    return text


def normalize_unicode(text):
    text = unicodedata.normalize("NFC", text or "")
    text = ZW_RE.sub(" ", text)
    return text


def split_sentences(text):
    if not text:
        return []
    parts = re.split(r"[।॥!?]+|\.(?=\s|$)", text)
    out = []
    for p in parts:
        s = " ".join(p.split())
        if len(s) >= 12:
            out.append(s)
    return out


def clean_text(title, body, mask_ministry=True, mask_minister=False, max_sentences=5):
    t = normalize_unicode(strip_html(title))
    b = normalize_unicode(strip_html(body))
    b = URL_RE.sub(" ", b)
    t = URL_RE.sub(" ", t)
    b = DATELINE_RE.sub(" ", b)
    b = SIGNATURE_RE.sub(" ", b)
    sents = split_sentences(b)[:max_sentences]
    combined = f"{t} . {' '.join(sents)}" if sents else t
    combined = SIGNATURE_RE.sub(" ", combined)
    if mask_ministry:
        combined = MINISTRY_RE.sub(" ", combined)
    if mask_minister:
        combined = MINISTER_RE.sub(" ", combined)
    combined = re.sub(r"\s+", " ", combined).strip()
    return combined


def indic_tokenize(text, remove_stopwords=True, min_len=2):
    text = normalize_unicode(text)
    tokens = TOKEN_RE.findall(text)
    out = []
    for tok in tokens:
        t = tok.lower() if tok.isascii() else tok
        if t.isdigit():
            continue
        if len(t) < min_len:
            continue
        if remove_stopwords and t in STOPWORDS:
            continue
        out.append(t)
    return out


def detect_language(text):
    dev = 0
    gur = 0
    lat = 0
    for ch in text or "":
        c = ord(ch)
        if 0x0900 <= c <= 0x097F:
            dev += 1
        elif 0x0A00 <= c <= 0x0A7F:
            gur += 1
        elif (0x41 <= c <= 0x5A) or (0x61 <= c <= 0x7A):
            lat += 1
    tot = dev + gur + lat
    if tot == 0:
        return "unknown"
    if gur / tot >= 0.35:
        return "pa"
    if dev / tot >= 0.35:
        return "hi"
    if lat / tot >= 0.50:
        return "en"
    return "mixed"


GURMUKHI_SPECIAL = {
    "\u0A70": "\u0902",
    "\u0A71": "\u094D",
    "\u0A72": "\u0907",
    "\u0A73": "\u0909",
    "\u0A74": "ॐ",
    "\u0A59": "ख़",
    "\u0A5A": "ग़",
    "\u0A5B": "ज़",
    "\u0A5C": "ड़",
    "\u0A5E": "फ़",
}


def gurmukhi_to_devanagari(text):
    text = normalize_unicode(text)
    out = []
    for ch in text:
        if ch in GURMUKHI_SPECIAL:
            out.append(GURMUKHI_SPECIAL[ch])
        else:
            c = ord(ch)
            if 0x0A01 <= c <= 0x0A6F:
                mapped = c - 0x0100
                if 0x0901 <= mapped <= 0x096F:
                    out.append(chr(mapped))
                else:
                    out.append(ch)
            else:
                out.append(ch)
    return unicodedata.normalize("NFC", "".join(out))


def token_shingles(tokens, k=3):
    if len(tokens) < k:
        return set(tokens)
    return set(" ".join(tokens[i:i + k]) for i in range(len(tokens) - k + 1))


def jaccard_sim(a, b):
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / len(a | b)
