from src.text_analyzer import analyze_text

sample = "Akkam biyya Oromiyaa! Akkam Jimma, biyya koo."
result = analyze_text(sample, top_n=5)
print(result)

from src.text_analyzer import summarize_statistics

print("Summary:", summarize_statistics(sample))
print("Empty summary:", summarize_statistics("   "))