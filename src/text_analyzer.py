from collections import Counter

from src.preprocessing import preprocess_text


def analyze_text(
    text: str,
    top_n: int = 10,
    normalize_amharic: bool = True,
    lowercase_latin: bool = True,
) -> dict:
    """
    Compute character counts, word counts, and top word frequencies.
    """
    raw_text = text or ""
    tokens = preprocess_text(
        raw_text,
        normalize_amharic=normalize_amharic,
        lowercase_latin=lowercase_latin,
        keep_punctuation=False,
    )

    counts = Counter(tokens)

    return {
        "char_count_with_spaces": len(raw_text),
        "char_count_no_spaces": len("".join(raw_text.split())),
        "word_count": len(tokens),
        "unique_word_count": len(counts),
        "top_words": counts.most_common(top_n),
    }
def summarize_statistics(text: str) -> dict:
    """
    Compute derived text statistics such as average word length and lexical diversity.
    """
    stats = analyze_text(text)
    word_count = stats["word_count"]
    unique_word_count = stats["unique_word_count"]

    tokens = text.split() if text else []
    avg_word_length = (
        round(sum(len(token) for token in tokens) / len(tokens), 2) if tokens else 0.0
    )
    lexical_diversity = (
        round(unique_word_count / word_count, 2) if word_count > 0 else 0.0
    )

    return {
        **stats,
        "avg_word_length": avg_word_length,
        "lexical_diversity": lexical_diversity,
    }