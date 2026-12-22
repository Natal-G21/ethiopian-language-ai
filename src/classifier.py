import pickle
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline


def build_text_classifier() -> Pipeline:
    """
    Build a character n-gram TF-IDF + Logistic Regression pipeline.
    Character n-grams capture Amharic Ge'ez shapes and Afaan Oromo/English patterns.
    """
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    lowercase=True,
                ),
            ),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )


def train_and_evaluate(
    texts: list[str],
    labels: list[str],
    test_texts: list[str],
    test_labels: list[str],
) -> tuple[Pipeline, dict]:
    """
    Train the classifier and return the fitted pipeline plus evaluation metrics.
    """
    model = build_text_classifier()
    model.fit(texts, labels)

    predictions = model.predict(test_texts)
    accuracy = accuracy_score(test_labels, predictions)
    report = classification_report(test_labels, predictions, zero_division=0)

    return model, {
        "accuracy": round(float(accuracy), 4),
        "predictions": list(predictions),
        "report": report,
    }


def save_model(model: Pipeline, path: str | Path) -> Path:
    """
    Save a trained scikit-learn pipeline to disk.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as f:
        pickle.dump(model, f)
    return target


def load_model(path: str | Path) -> Pipeline:
    """
    Load a saved scikit-learn pipeline from disk.
    """
    target = Path(path)
    with target.open("rb") as f:
        return pickle.load(f)