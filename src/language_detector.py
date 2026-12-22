import re

GEEZ_PATTERN = re.compile(r"[\u1200-\u137F]")
LATIN_PATTERN = re.compile(r"[A-Za-z]")

OROMO_MARKERS = {
    "akkam", "nagaa", "biyya", "oromiyaa", "jira", "jirti", "kan",
    "fi", "itti", "nama", "galatoomi", "waa'ee", "si", "ana",
}

ENGLISH_MARKERS = {
    "the", "and", "is", "are", "of", "to", "in", "for", "with",
    "hello", "this", "that", "from", "ethiopia",
}


def detect_language_rules(text: str) -> str:
    """
    Identify Amharic, Afaan Oromo, or English using script ranges and starter markers.
    """
    if not text or not text.strip():
        return "unknown"

    geez_count = len(GEEZ_PATTERN.findall(text))
    latin_count = len(LATIN_PATTERN.findall(text))

    # If Ge'ez characters dominate, classify as Amharic.
    if geez_count > latin_count and geez_count > 0:
        return "amharic"

    # Otherwise score Latin-script tokens for Afaan Oromo vs. English.
    tokens = re.findall(r"[a-zA-Z']+", text.lower())
    oromo_score = sum(1 for token in tokens if token in OROMO_MARKERS)
    english_score = sum(1 for token in tokens if token in ENGLISH_MARKERS)

    if oromo_score > english_score:
        return "oromo"
    if english_score > oromo_score:
        return "english"

    return "unknown" if latin_count == 0 else "latin_ambiguous"
def detect_language_details(text: str) -> dict:
    """
    Return the predicted language along with script and marker counts for debugging.
    """
    cleaned = text.strip() if text else ""
    geez_count = len(GEEZ_PATTERN.findall(cleaned))
    latin_count = len(LATIN_PATTERN.findall(cleaned))
    tokens = re.findall(r"[a-zA-Z']+", cleaned.lower())

    oromo_hits = [token for token in tokens if token in OROMO_MARKERS]
    english_hits = [token for token in tokens if token in ENGLISH_MARKERS]

    return {
        "language": detect_language_rules(cleaned),
        "geez_chars": geez_count,
        "latin_chars": latin_count,
        "oromo_hits": oromo_hits,
        "english_hits": english_hits,
    }

def score_latin_confidence(text: str) -> dict:
    """
    Compute a simple token-ratio confidence estimate for Latin-script detection.
    """
    details = detect_language_details(text)
    tokens = re.findall(r"[a-zA-Z']+", text.lower()) if text else []
    total_tokens = len(tokens)

    if total_tokens == 0:
        return {"language": details["language"], "confidence": 0.0, "total_tokens": 0}

    oromo_ratio = len(details["oromo_hits"]) / total_tokens
    english_ratio = len(details["english_hits"]) / total_tokens
    confidence = round(max(oromo_ratio, english_ratio), 2)

    return {
        "language": details["language"],
        "confidence": confidence,
        "total_tokens": total_tokens,
    }