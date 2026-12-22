from src.language_detector import detect_language_rules

samples = [
    "ሰላም ኢትዮጵያ።",
    "Akkam biyya Oromiyaa!",
    "Hello Ethiopia, this is a test.",
    "   ",
]

for sample in samples:
    print(repr(sample), "->", detect_language_rules(sample))

from src.language_detector import detect_language_details

ambiguous = "Barattoota Jimma University"
print("Details:", detect_language_details(ambiguous))    

from src.language_detector import score_latin_confidence

print("Confidence (ambiguous):", score_latin_confidence("Barattoota Jimma University"))
print("Confidence (Oromo):", score_latin_confidence("Akkam biyya Oromiyaa!"))