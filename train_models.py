import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from src.classifier import build_text_classifier, save_model, train_and_evaluate

df = pd.read_csv("data/raw/language_samples.csv")
texts = df["text"].tolist()
languages = df["language"].tolist()
topics = df["topic"].tolist()

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# 1. Language detection model
lang_cv_scores = cross_val_score(build_text_classifier(), texts, languages, cv=cv, scoring="accuracy")
X_train, X_test, y_train, y_test = train_test_split(
    texts, languages, test_size=0.33, random_state=42, stratify=languages
)
lang_model, lang_metrics = train_and_evaluate(X_train, y_train, X_test, y_test)
print("=== Language Classifier ===")
print(f"5-Fold CV Accuracy: {np.mean(lang_cv_scores):.4f} (+/- {np.std(lang_cv_scores):.4f})")
print("Hold-out Test Accuracy:", lang_metrics["accuracy"])
print(lang_metrics["report"])
save_model(lang_model, "models/lang_clf.pkl")

# 2. Topic classification model
topic_cv_scores = cross_val_score(build_text_classifier(), texts, topics, cv=cv, scoring="accuracy")
X_train_t, X_test_t, y_train_t, y_test_t = train_test_split(
    texts, topics, test_size=0.33, random_state=42, stratify=topics
)
topic_model, topic_metrics = train_and_evaluate(X_train_t, y_train_t, X_test_t, y_test_t)
print("=== Topic Classifier ===")
print(f"5-Fold CV Accuracy: {np.mean(topic_cv_scores):.4f} (+/- {np.std(topic_cv_scores):.4f})")
print("Hold-out Test Accuracy:", topic_metrics["accuracy"])
print(topic_metrics["report"])
save_model(topic_model, "models/topic_clf.pkl")