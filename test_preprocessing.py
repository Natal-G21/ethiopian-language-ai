from src.preprocessing import normalize_text, separate_punctuation, tokenize_text

samples = [
    ("English", "   Hello     Ethiopia!   "),
    ("Amharic", "  ሰላም   ኢትዮጵያ።  "),
    ("Oromo", "  Akkam   biyya   Oromiyaa!  "),
]

for label, text in samples:
    cleaned = normalize_text(text)
    spaced = separate_punctuation(text)
    words = tokenize_text(text)
    with_punct = tokenize_text(text, keep_punctuation=True)
    print(f"[{label}]")
    print("  Original:", repr(text))
    print("  Cleaned :", cleaned)
    print("  Spaced  :", spaced)
    print("  Words   :", words)
    print("  WithPunc:", with_punct)

from src.preprocessing import normalize_amharic_chars
print("Amharic norm:", normalize_amharic_chars("ሠላም ዓለም ሐሳብ"))
from src.preprocessing import preprocess_text

print("Pipeline AM:", preprocess_text("  ሠላም ዓለም ሐሳብ። "))
print("Pipeline OM:", preprocess_text("  Akkam   Biyya   Oromiyaa!  ", lowercase_latin=True))