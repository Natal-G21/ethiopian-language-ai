import re

# Common punctuation across English, Afaan Oromo, and Ge'ez/Amharic.
# Note: keep ' and - out of this first pass so Afaan Oromo hudhaa (e.g. waa'ee)
# and hyphenated words are not broken before we design apostrophe rules.
PUNCTUATION_PATTERN = re.compile(r"([.,!?;:()\[\]{}\"“”።፣፤፥፦፧፨])")


def normalize_text(text: str) -> str:
    """
    Clean and normalize input text by trimming and collapsing whitespace.
    """
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    return text


def separate_punctuation(text: str) -> str:
    """
    Add spaces around common punctuation marks so they do not stay attached to words.
    """
    text = normalize_text(text)
    if not text:
        return ""
    text = PUNCTUATION_PATTERN.sub(r" \1 ", text)
    return normalize_text(text)


def tokenize_text(text: str, keep_punctuation: bool = False) -> list[str]:
    """
    Split text into tokens.
    Set keep_punctuation=True to keep standalone punctuation marks as tokens.
    """
    prepared = separate_punctuation(text)
    if not prepared:
        return []

    tokens = prepared.split(" ")
    if keep_punctuation:
        return tokens
    return [token for token in tokens if not PUNCTUATION_PATTERN.fullmatch(token)]

AMHARIC_CHAR_MAP = str.maketrans({
    # h-series -> ሀ series
    "ሐ": "ሀ", "ሑ": "ሁ", "ሒ": "ሂ", "ሓ": "ሃ", "ሔ": "ሄ", "ሕ": "ህ", "ሖ": "ሆ",
    "ኀ": "ሀ", "ኁ": "ሁ", "ኂ": "ሂ", "ኃ": "ሃ", "ኄ": "ሄ", "ኅ": "ህ", "ኆ": "ሆ",
    # s-series -> ሰ series
    "ሠ": "ሰ", "ሡ": "ሱ", "ሢ": "ሲ", "ሣ": "ሳ", "ሤ": "ሴ", "ሥ": "ስ", "ሦ": "ሶ",
    # a-series -> አ series
    "ዐ": "አ", "ዑ": "ኡ", "ዒ": "ኢ", "ዓ": "ኣ", "ኧ": "አ",
    # ts-series -> ጸ series
    "ፀ": "ጸ", "ፁ": "ጹ", "ፂ": "ጺ", "ፃ": "ጻ", "ፄ": "ጼ", "ፅ": "ጽ", "ጾ": "ጿ",
})


def normalize_amharic_chars(text: str) -> str:
    """
    Normalize common Amharic homophone character variants to canonical forms.
    """
    return text.translate(AMHARIC_CHAR_MAP)

def preprocess_text(
    text: str,
    normalize_amharic: bool = True,
    lowercase_latin: bool = False,
    keep_punctuation: bool = False,
) -> list[str]:
    """
    Run the full preprocessing pipeline and return tokens.
    """
    cleaned = normalize_text(text)
    if not cleaned:
        return []

    if normalize_amharic:
        cleaned = normalize_amharic_chars(cleaned)

    if lowercase_latin:
        # Lowercase only ASCII Latin letters so Ge'ez characters stay untouched.
        cleaned = re.sub(r"[A-Za-z]+", lambda m: m.group(0).lower(), cleaned)

    return tokenize_text(cleaned, keep_punctuation=keep_punctuation)

