from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import streamlit as st

from src.classifier import load_model
from src.language_detector import detect_language_details, score_latin_confidence
from src.text_analyzer import summarize_statistics

LANG_MODEL_PATH = Path("models/lang_clf.pkl")
TOPIC_MODEL_PATH = Path("models/topic_clf.pkl")

st.set_page_config(
    page_title="Ethiopian Language AI",
    layout="wide",
)

st.title("Ethiopian Language Text Processing System")
st.caption("Amharic, Afaan Oromo, and English — preprocessing, detection, analysis, and ML")

text = st.text_area(
    "Enter text to analyze",
    height=150,
    placeholder="Type or paste Amharic, Afaan Oromo, or English text here...",
)

if st.button("Analyze Text", type="primary"):
    if not text.strip():
        st.warning("Please enter some text first.")
    else:
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Language Detection")
            details = detect_language_details(text)
            st.write("Rule-based label:", details["language"])
            st.json(details)

            if details["language"] in {"oromo", "english", "latin_ambiguous"}:
                st.write("Latin confidence estimate:", score_latin_confidence(text))

        with col2:
            st.subheader("ML Predictions")
            if LANG_MODEL_PATH.exists():
                lang_model = load_model(LANG_MODEL_PATH)
                lang_pred = str(lang_model.predict([text])[0])
                st.success(f"Predicted language: {lang_pred}")
                if hasattr(lang_model, "predict_proba"):
                    probs = dict(
                        zip(
                            lang_model.classes_,
                            [round(float(p), 4) for p in lang_model.predict_proba([text])[0]],
                        )
                    )
                    st.write("Language probabilities:", probs)
            else:
                st.info("Train models/lang_clf.pkl first using train_models.py.")

            if TOPIC_MODEL_PATH.exists():
                topic_model = load_model(TOPIC_MODEL_PATH)
                topic_pred = str(topic_model.predict([text])[0])
                st.info(f"Predicted topic (baseline): {topic_pred}")
                st.caption("Note: Topic model trained on a tiny starter CSV; treat as a baseline.")

        st.subheader("Text Statistics")
        stats = summarize_statistics(text)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Words", stats["word_count"])
        m2.metric("Unique Words", stats["unique_word_count"])
        m3.metric("Avg Word Len", stats["avg_word_length"])
        m4.metric("Lexical Diversity", stats["lexical_diversity"])

        top_words = stats["top_words"]
        if top_words:
            labels = [w for w, _ in top_words]
            values = [c for _, c in top_words]
            fig, ax = plt.subplots(figsize=(6, max(2.0, len(labels) * 0.6)))
            ax.barh(labels[::-1], values[::-1])
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.set_xlabel("Frequency")
            ax.set_title("Top Words")
            fig.tight_layout()
            st.pyplot(fig, use_container_width=False)
            plt.close(fig)