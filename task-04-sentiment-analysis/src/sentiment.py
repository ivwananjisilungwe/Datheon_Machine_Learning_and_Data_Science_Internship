"""Reusable utilities for Task 04 — Customer-review sentiment classification.

Design rules enforced here (see AGENTS.md):
* the TF-IDF vectoriser is fitted inside a pipeline, on training text only;
* the held-out test set is evaluated once;
* preprocessing preserves negation, because "not good" is not "good";
* all randomness is seeded, and every corpus used is documented.
"""

from __future__ import annotations

import html
import json
import re
import string
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
N_JOBS = 2
MAX_FEATURES = 5000  # required by the internship brief

LABELS = ("negative", "positive")

# Negation cues must survive stop-word removal, otherwise "not good" collapses
# into "good" and the classifier learns the opposite of the truth.
NEGATION_WORDS = {
    "not", "no", "never", "none", "nobody", "nothing", "neither", "nor",
    "nowhere", "cannot", "cant", "can't", "dont", "don't", "doesnt", "doesn't",
    "didnt", "didn't", "isnt", "isn't", "wasnt", "wasn't", "werent", "weren't",
    "wont", "won't", "wouldnt", "wouldn't", "shouldnt", "shouldn't", "without",
    "hardly", "barely", "scarcely", "n't",
}

NB_NAME = "MultinomialNB"
LR_NAME = "LogisticRegression"

HTML_TAG_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
WHITESPACE_RE = re.compile(r"\s+")


# --------------------------------------------------------------------------- #
# Text cleaning and tokenisation
# --------------------------------------------------------------------------- #
def strip_html(text: str) -> str:
    """Remove HTML tags and unescape entities (``&amp;`` -> ``&``)."""
    return html.unescape(HTML_TAG_RE.sub(" ", str(text)))


def strip_urls(text: str) -> str:
    return URL_RE.sub(" ", text)


def strip_punctuation(text: str) -> str:
    """Remove punctuation but keep intra-word apostrophes so "don't" survives."""
    table = str.maketrans("", "", string.punctuation.replace("'", ""))
    return text.translate(table)


def normalise(text: str) -> str:
    """Full clean: HTML, URLs, punctuation, lowercase, whitespace collapse."""
    text = strip_html(text)
    text = strip_urls(text)
    text = strip_punctuation(text)
    text = text.lower()
    return WHITESPACE_RE.sub(" ", text).strip()


def simple_tokenize(text: str) -> list[str]:
    """Whitespace tokeniser used when NLTK tokenizer data is unavailable."""
    return [t for t in text.split(" ") if t]


def _nltk_ready() -> bool:
    try:
        import nltk

        nltk.data.find("tokenizers/punkt_tab")
        nltk.data.find("corpora/stopwords")
        nltk.data.find("corpora/wordnet")
    except (ImportError, LookupError):
        return False
    return True


def get_stopwords() -> set[str]:
    """Stop-words with negation cues removed, so negation survives."""
    try:
        from nltk.corpus import stopwords

        base = set(stopwords.words("english"))
    except (ImportError, LookupError):
        base = {
            "a", "an", "the", "and", "or", "but", "if", "of", "at", "by", "for",
            "with", "about", "as", "into", "through", "is", "are", "was", "were",
            "be", "been", "being", "have", "has", "had", "do", "does", "did",
            "will", "would", "shall", "should", "may", "might", "must", "can",
            "this", "that", "these", "those", "i", "you", "he", "she", "it",
            "we", "they", "them", "his", "her", "its", "their", "our", "my",
            "to", "from", "in", "on", "so", "than", "too", "very", "just",
        }
    return base - NEGATION_WORDS


def lemmatize(tokens: list[str]) -> list[str]:
    """WordNet lemmatisation when available, otherwise unchanged tokens."""
    try:
        from nltk.stem import WordNetLemmatizer

        lemmatizer = WordNetLemmatizer()
        return [lemmatizer.lemmatize(token) for token in tokens]
    except (ImportError, LookupError):
        return tokens


def preprocess_text(text: str) -> str:
    """Clean -> tokenise -> drop stop-words -> lemmatise, keeping negation."""
    cleaned = normalise(text)
    if _nltk_ready():
        from nltk.tokenize import word_tokenize

        tokens = word_tokenize(cleaned)
    else:
        tokens = simple_tokenize(cleaned)

    stop = get_stopwords()
    kept = [t for t in tokens if t not in stop and len(t) > 1 and t.isalpha()]
    return " ".join(lemmatize(kept))


def preprocess_documents(texts):
    """Map :func:`preprocess_text` over an iterable, for use in a pipeline.

    ``FunctionTransformer`` passes the whole array to its function, so the
    transformer needs an element-wise wrapper rather than the scalar function.
    """
    if isinstance(texts, str):
        return preprocess_text(texts)
    return [preprocess_text(text) for text in texts]


def vectorize_corpus(texts: list[str]) -> list[str]:
    return [preprocess_text(t) for t in texts]


# --------------------------------------------------------------------------- #
# Corpus loading
# --------------------------------------------------------------------------- #
@dataclass
class Corpus:
    texts: list[str]
    labels: np.ndarray
    source: str
    n_documents: int


def load_movie_reviews() -> Corpus:
    """NLTK ``movie_reviews``: 2,000 documents, balanced positive/negative."""
    from nltk.corpus import movie_reviews

    texts, labels = [], []
    for label_index, category in enumerate(("neg", "pos")):
        for file_id in movie_reviews.fileids(category):
            texts.append(movie_reviews.raw(file_id))
            labels.append(label_index)
    return Corpus(
        texts=texts,
        labels=np.asarray(labels, dtype=int),
        source="NLTK movie_reviews (Pang & Lee 2004), 2,000 documents",
        n_documents=len(texts),
    )


def load_starter_reviews(path: str | Path = "datasets/sentiment_reviews.csv") -> Corpus:
    """Datheon's 10-row starter file.

    Too small for a meaningful model — retained so the pipeline can be exercised
    when the fuller corpus is unavailable, and always labelled as such.
    """
    frame = pd.read_csv(path)
    frame = frame[frame["sentiment"].isin(list(LABELS))]
    return Corpus(
        texts=frame["review_text"].astype(str).tolist(),
        labels=np.where(frame["sentiment"] == "positive", 1, 0).astype(int),
        source=f"Datheon starter file {Path(path).name} (10 reviews; NOT sufficient for training)",
        n_documents=len(frame),
    )


def load_corpus(prefer: str = "movie_reviews") -> Corpus:
    """Load the best available corpus, preferring the real one."""
    if prefer == "movie_reviews":
        try:
            return load_movie_reviews()
        except (ImportError, LookupError):
            pass
    return load_starter_reviews()


def split_corpus(
    corpus: Corpus, test_size: float = TEST_SIZE, random_state: int = RANDOM_STATE
) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    return train_test_split(
        corpus.texts,
        corpus.labels,
        test_size=test_size,
        random_state=random_state,
        stratify=corpus.labels,
    )


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
def build_vectorizer(**kwargs: Any) -> TfidfVectorizer:
    """TF-IDF with ``max_features=5000`` as required by the brief.

    ``ngram_range=(1, 2)`` keeps short negated phrases ("not good") as features,
    which is how negation is preserved *after* preprocessing.
    """
    params: dict[str, Any] = {
        "max_features": MAX_FEATURES,
        "ngram_range": (1, 2),
        "min_df": 1,
        "sublinear_tf": True,
    }
    params.update(kwargs)
    return TfidfVectorizer(**params)


def build_naive_bayes(**kwargs: Any) -> Pipeline:
    return Pipeline(
        steps=[
            # Preprocessing lives INSIDE the pipeline so training and prediction
            # see identical text transformations (negation preserved).
            ("clean", FunctionTransformer(preprocess_documents)),
            ("tfidf", build_vectorizer()),
            ("model", MultinomialNB(**kwargs)),
        ]
    )


def build_logistic(**kwargs: Any) -> Pipeline:
    params: dict[str, Any] = {"max_iter": 2000, "random_state": RANDOM_STATE}
    params.update(kwargs)
    return Pipeline(
        steps=[
            ("clean", FunctionTransformer(preprocess_documents)),
            ("tfidf", build_vectorizer()),
            ("model", LogisticRegression(**params)),
        ]
    )


def make_cv(random_state: int = RANDOM_STATE, n_splits: int = CV_FOLDS) -> StratifiedKFold:
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def tune_model(
    model_name: str,
    X_train: list[str],
    y_train: np.ndarray,
    n_jobs: int = N_JOBS,
) -> GridSearchCV:
    """Bounded alpha search for the linear model; smoothing for Naive Bayes."""
    if model_name == LR_NAME:
        estimator = build_logistic()
        grid = {"model__C": [0.1, 1.0, 10.0]}
    elif model_name == NB_NAME:
        estimator = build_naive_bayes()
        grid = {"model__alpha": [0.1, 0.5, 1.0]}
    else:
        raise ValueError(f"unsupported model: {model_name!r}")

    search = GridSearchCV(
        estimator=estimator,
        param_grid=grid,
        scoring="roc_auc",
        cv=make_cv(),
        n_jobs=n_jobs,
        refit=True,
    )
    search.fit(X_train, y_train)
    return search


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def evaluate_classifier(
    model: Pipeline, X_test: list[str], y_test: np.ndarray, model_name: str
) -> dict[str, Any]:
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    report = classification_report(
        y_test, y_pred, labels=[0, 1], target_names=list(LABELS),
        output_dict=True, zero_division=0,
    )
    return {
        "model": model_name,
        "n_test": int(len(y_test)),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist(),
        "per_class": {
            name: {k: float(report[name][k]) for k in ("precision", "recall", "f1-score")}
            | {"support": int(report[name]["support"])}
            for name in LABELS
        },
    }


def metrics_table(results: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "model": r["model"],
                "accuracy": r["accuracy"],
                "precision": r["precision"],
                "recall": r["recall"],
                "f1": r["f1"],
                "roc_auc": r["roc_auc"],
            }
            for r in results
        ]
    ).sort_values("f1", ascending=False, ignore_index=True)


# --------------------------------------------------------------------------- #
# Prediction helper
# --------------------------------------------------------------------------- #
class InvalidReview(ValueError):
    """Raised when review input is malformed."""


def validate_review(text: Any) -> str:
    if not isinstance(text, str):
        raise InvalidReview(f"expected a string review, got {type(text).__name__}")
    if not text.strip():
        raise InvalidReview("review text is empty")
    if len(text.strip()) < 3:
        raise InvalidReview("review text is too short to classify meaningfully")
    return text


def predict_sentiment(
    model: Pipeline, text: str, model_name: str = "sentiment"
) -> dict[str, Any]:
    """Classify one review.

    Returns the label, both class probabilities and the cleaned text that was
    actually classified, so the preprocessing is inspectable.
    """
    cleaned_input = validate_review(text)
    processed = preprocess_text(cleaned_input)
    # The pipeline preprocesses internally; pass the raw review so training and
    # inference apply exactly the same transformation chain.
    probabilities = model.predict_proba([cleaned_input])[0]
    index = int(np.argmax(probabilities))
    return {
        "label": LABELS[index],
        "probabilities": {name: float(p) for name, p in zip(LABELS, probabilities, strict=True)},
        "preprocessed_text": processed,
        "model": model_name,
        "probability_is_calibrated": False,
    }


def top_features(model: Pipeline, top_n: int = 10) -> pd.DataFrame:
    """Most positive and most negative TF-IDF coefficients (logistic model)."""
    vectorizer = model.named_steps["tfidf"]
    estimator = model.named_steps["model"]
    if not hasattr(estimator, "coef_"):
        raise TypeError("top_features requires a linear model with coef_")
    names = vectorizer.get_feature_names_out()
    coefs = estimator.coef_[0]
    frame = pd.DataFrame({"term": names, "coefficient": coefs})
    top_positive = frame.nlargest(top_n, "coefficient")
    top_negative = frame.nsmallest(top_n, "coefficient")
    return pd.concat([top_positive, top_negative], ignore_index=True)


# --------------------------------------------------------------------------- #
# Artifacts
# --------------------------------------------------------------------------- #
@dataclass
class ExperimentArtifacts:
    metadata: dict[str, Any] = field(default_factory=dict)

    def write_json(self, path: Path, payload: dict[str, Any]) -> Path:
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path


def environment_info() -> dict[str, Any]:
    import platform
    import sys

    import sklearn

    info = {
        "python": platform.python_version(),
        "executable": sys.executable,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "cv_folds": CV_FOLDS,
        "max_features": MAX_FEATURES,
        "nltk_corpora_ready": _nltk_ready(),
    }
    try:
        import nltk

        info["nltk"] = nltk.__version__
    except ImportError:
        info["nltk"] = "not installed"
    return info
