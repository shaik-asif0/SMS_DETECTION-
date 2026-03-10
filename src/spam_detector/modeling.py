from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from .text_preprocessing import preprocess_message


@dataclass(frozen=True)
class ModelResult:
    name: str
    pipeline: Pipeline
    metrics: Dict[str, float]


def build_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        preprocessor=preprocess_message,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
    )


def build_models() -> Dict[str, Pipeline]:
    vectorizer = build_vectorizer()

    nb = Pipeline(
        steps=[
            ("tfidf", vectorizer),
            ("clf", MultinomialNB()),
        ]
    )

    lr = Pipeline(
        steps=[
            ("tfidf", vectorizer),
            (
                "clf",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    n_jobs=None,
                ),
            ),
        ]
    )

    return {
        "naive_bayes": nb,
        "logistic_regression": lr,
    }


def evaluate_model(pipeline: Pipeline, X_test, y_test) -> Dict[str, float]:
    from sklearn.metrics import accuracy_score, precision_score, recall_score

    y_pred = pipeline.predict(X_test)

    # Positive label: spam
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(
            precision_score(y_test, y_pred, pos_label="spam", zero_division=0)
        ),
        "recall": float(recall_score(y_test, y_pred, pos_label="spam", zero_division=0)),
    }


def select_best_model(results: Dict[str, ModelResult]) -> ModelResult:
    # Primary: highest recall for spam; secondary: highest precision; tertiary: highest accuracy
    items = list(results.values())

    def key(r: ModelResult) -> Tuple[float, float, float]:
        return (r.metrics.get("recall", 0.0), r.metrics.get("precision", 0.0), r.metrics.get("accuracy", 0.0))

    return sorted(items, key=key, reverse=True)[0]
