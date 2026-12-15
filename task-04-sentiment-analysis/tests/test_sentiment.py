"""Tests for Task 04 — sentiment analysis utilities."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

TASK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_DIR / "src"))

import sentiment as s  # noqa: E402

STARTER = TASK_DIR.parent / "datasets" / "sentiment_reviews.csv"


@pytest.fixture(scope="module")
def synthetic_corpus() -> s.Corpus:
    """Clearly synthetic reviews - not a substitute for the real corpus."""
    positives = [
        "This product is excellent and works perfectly every day",
        "I love it, the quality is great and delivery was fast",
        "Fantastic value, would definitely buy again",
        "The support team was helpful and solved my issue quickly",
        "Great build quality and a very clean interface",
        "Works flawlessly, highly recommended for students",
    ] * 6
    negatives = [
        "Terrible quality, it broke after two days",
        "The service was awful and nobody answered my emails",
        "Do not buy this, it is a complete waste of money",
        "Poor packaging and the item arrived damaged",
        "Not good at all, I regret this purchase",
        "Slow delivery and the product feels cheap",
    ] * 6
    texts = positives + negatives
    labels = np.array([1] * len(positives) + [0] * len(negatives))
    return s.Corpus(
        texts=texts,
        labels=labels,
        source="SYNTHETIC test corpus",
        n_documents=len(texts),
    )


@pytest.fixture(scope="module")
def split(synthetic_corpus):
    return s.split_corpus(synthetic_corpus)


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
def test_html_tags_are_removed():
    assert "<" not in s.strip_html("<p>Hello <b>world</b></p>")
    assert "Hello" in s.strip_html("<p>Hello <b>world</b></p>")


def test_html_entities_are_unescaped():
    assert s.strip_html("Tom &amp; Jerry") == "Tom & Jerry"


def test_urls_are_removed():
    assert "http" not in s.strip_urls("see https://example.com/x now")


def test_punctuation_removed_but_apostrophes_kept():
    out = s.strip_punctuation("It's great! Really...")
    assert "!" not in out and "." not in out
    assert "it's" in out.lower()


def test_normalise_lowercases_and_collapses_whitespace():
    out = s.normalise("  <b>Hello</b>   WORLD  ")
    assert out == "hello world"


# --------------------------------------------------------------------------- #
# Negation preservation (the subtlest requirement)
# --------------------------------------------------------------------------- #
def test_negation_words_are_not_stopwords():
    stop = s.get_stopwords()
    for word in ("not", "no", "never", "don't", "isn't"):
        assert word not in stop, f"negation cue {word!r} would be removed"


def test_negation_survives_full_preprocessing():
    processed = s.preprocess_text("This is not good")
    assert "not" in processed.split()
    assert "good" in processed.split()


def test_stopword_removal_still_happens():
    processed = s.preprocess_text("this is a very good product")
    assert "this" not in processed.split()
    assert "good" in processed.split()


def test_preprocess_is_deterministic():
    text = "<p>Great product, but not perfect!</p>"
    assert s.preprocess_text(text) == s.preprocess_text(text)


def test_short_tokens_are_dropped():
    processed = s.preprocess_text("I a b good c xy")
    assert all(len(t) > 1 for t in processed.split())


# --------------------------------------------------------------------------- #
# Vectoriser
# --------------------------------------------------------------------------- #
def test_vectorizer_uses_5000_max_features():
    vectorizer = s.build_vectorizer()
    assert vectorizer.max_features == 5000
    assert vectorizer.ngram_range == (1, 2)


def test_vectorizer_is_fit_on_training_text_only(split):
    X_train, X_test, y_train, _ = split
    model = s.build_naive_bayes().fit(X_train, y_train)
    vocabulary = set(model.named_steps["tfidf"].vocabulary_)
    train_words = set(" ".join(s.vectorize_corpus(X_train)).split())

    # vocabulary entries may be unigrams or bigrams; every *word* inside them
    # must come from the training text.
    vocab_words = {word for entry in vocabulary for word in entry.split()}
    assert vocab_words <= train_words

    # and no term may be composed only of words that appear solely in the test text
    test_words = set(" ".join(s.vectorize_corpus(X_test)).split())
    test_only = test_words - train_words
    assert not any(set(entry.split()) <= test_only for entry in vocabulary)


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("builder", [s.build_naive_bayes, s.build_logistic],
                         ids=["naive_bayes", "logistic"])
def test_models_fit_predict_and_return_probabilities(builder, split):
    X_train, X_test, y_train, _ = split
    model = builder().fit(X_train, y_train)
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)
    assert pred.shape == (len(X_test),)
    assert set(np.unique(pred)).issubset({0, 1})
    assert proba.shape == (len(X_test), 2)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_naive_bayes_differs_from_logistic(split):
    X_train, X_test, y_train, _ = split
    nb = s.build_naive_bayes().fit(X_train, y_train)
    lr = s.build_logistic().fit(X_train, y_train)
    assert nb.named_steps["model"].__class__.__name__ == "MultinomialNB"
    assert lr.named_steps["model"].__class__.__name__ == "LogisticRegression"


def test_linear_model_exposes_top_features(split):
    X_train, _, y_train, _ = split
    model = s.build_logistic().fit(X_train, y_train)
    frame = s.top_features(model, top_n=5)
    assert len(frame) == 10
    assert {"term", "coefficient"} <= set(frame.columns)


def test_naive_bayes_has_no_coefficients_for_top_features(split):
    X_train, _, y_train, _ = split
    model = s.build_naive_bayes().fit(X_train, y_train)
    with pytest.raises(TypeError):
        s.top_features(model)


def test_tuning_selects_from_bounded_grid(split):
    X_train, _, y_train, _ = split
    search = s.tune_model(s.LR_NAME, X_train, y_train, n_jobs=1)
    assert search.best_params_["model__C"] in (0.1, 1.0, 10.0)


def test_tuning_rejects_unknown_model(split):
    X_train, _, y_train, _ = split
    with pytest.raises(ValueError):
        s.tune_model("SVM", X_train, y_train)


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def test_evaluation_reports_expected_keys(split):
    X_train, X_test, y_train, y_test = split
    model = s.build_logistic().fit(X_train, y_train)
    result = s.evaluate_classifier(model, X_test, y_test, "lr")
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        assert 0.0 <= result[key] <= 1.0
    matrix = np.asarray(result["confusion_matrix"])
    assert matrix.sum() == len(X_test)


def test_metrics_table_sorts_by_f1(split):
    X_train, X_test, y_train, y_test = split
    results = [
        s.evaluate_classifier(s.build_naive_bayes().fit(X_train, y_train), X_test, y_test, "nb"),
        s.evaluate_classifier(s.build_logistic().fit(X_train, y_train), X_test, y_test, "lr"),
    ]
    table = s.metrics_table(results)
    assert table["f1"].is_monotonic_decreasing


# --------------------------------------------------------------------------- #
# predict_sentiment helper
# --------------------------------------------------------------------------- #
def test_predict_sentiment_returns_label_and_probabilities(split):
    X_train, _, y_train, _ = split
    model = s.build_logistic().fit(X_train, y_train)
    out = s.predict_sentiment(model, "This product is excellent")
    assert out["label"] in s.LABELS
    assert set(out["probabilities"]) == set(s.LABELS)
    assert np.isclose(sum(out["probabilities"].values()), 1.0)
    assert out["preprocessed_text"]
    assert out["probability_is_calibrated"] is False


def test_predict_sentiment_learns_polarity(split):
    """A sanity check on a trivially separable synthetic corpus."""
    X_train, _, y_train, _ = split
    model = s.build_logistic().fit(X_train, y_train)
    positive = s.predict_sentiment(model, "excellent quality love it")
    negative = s.predict_sentiment(model, "terrible awful broke waste")
    assert positive["label"] == "positive"
    assert negative["label"] == "negative"


@pytest.mark.parametrize("bad", ["", "   ", "ab"])
def test_validate_review_rejects_too_short(bad):
    with pytest.raises(s.InvalidReview):
        s.validate_review(bad)


@pytest.mark.parametrize("bad", [None, 42, ["a", "b"]])
def test_validate_review_rejects_non_string(bad):
    with pytest.raises(s.InvalidReview):
        s.validate_review(bad)


# --------------------------------------------------------------------------- #
# Corpora
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not STARTER.exists(), reason="starter file not present")
def test_starter_file_loads_but_is_flagged_small():
    corpus = s.load_starter_reviews(STARTER)
    assert corpus.n_documents <= 10
    assert "NOT sufficient" in corpus.source
    assert set(np.unique(corpus.labels)) <= {0, 1}


def test_environment_info_records_versions():
    info = s.environment_info()
    for key in ("python", "numpy", "pandas", "scikit_learn", "max_features"):
        assert info[key]
    assert info["max_features"] == 5000
