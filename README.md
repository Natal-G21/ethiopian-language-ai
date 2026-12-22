# Ethiopian Language Text Processing System

A modular multilingual NLP pipeline and interactive Streamlit web application supporting **Amharic**, **Afaan Oromo**, and **English**. Built to explore script-aware preprocessing, hybrid rule-based + ML language identification, lexical statistics, and baseline topic classification.

## Features

- **Script-Aware Preprocessing (`src/preprocessing.py`)**: Unicode whitespace/punctuation normalization, Ge'ez script detection, and optional Amharic homophone character normalization (`ሀ/ሐ/ኀ`, `ሰ/ሠ`, `አ/ዐ`, `ጸ/ፀ`).
- **Hybrid Language Detection (`src/language_detector.py`)**:
  - Rule-based detector using Ge'ez Unicode ranges (`U+1200–U+137F`), Qubee/Latin marker sets, and abstention (`latin_ambiguous`) with transparent signal breakdowns.
  - Machine learning detector (`TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))` + `LogisticRegression`) that generalizes to unseen Latin-script words where small marker dictionaries abstain.
- **Text Statistics & Lexical Analysis (`src/text_analyzer.py`)**: Character counts (with/without spaces), normalized word counts, unique token counts, average word length, type-token ratio (lexical diversity), and top-word frequency visualization.
- **Baseline Topic Classification (`src/classifier.py`, `train_models.py`)**: Multi-class topic classification (`greeting`, `education`, `technology`) trained and evaluated with stratified 5-fold cross-validation.
- **Interactive UI (`app.py`)**: Streamlit dashboard comparing rule-based and ML predictions side by side alongside text metrics and Matplotlib charts.

## Project Structure

```text
ethiopian_language_ai/
├── app.py                     # Streamlit web interface
├── train_models.py            # Stratified CV + hold-out training script
├── requirements.txt           # Pinned Python dependencies
├── data/
│   └── raw/
│       └── language_samples.csv   # 54-row balanced dataset (3 languages x 3 topics)
├── models/
│   ├── lang_clf.pkl           # Trained language classifier pipeline
│   └── topic_clf.pkl          # Trained topic classifier pipeline
├── src/
│   ├── preprocessing.py       # Text normalization & tokenization
│   ├── language_detector.py   # Rule-based detection & confidence heuristics
│   ├── text_analyzer.py       # Word/character frequency & diversity metrics
│   └── classifier.py          # TF-IDF + LogisticRegression training/persistence
└── test_*.py                  # Module verification scripts