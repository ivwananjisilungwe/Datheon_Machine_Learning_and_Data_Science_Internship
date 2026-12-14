"""Tests for Task 01 — Iris classification utilities.

These verify *behaviour* (shapes, invariants, reproducibility, validation
errors), never arbitrary performance numbers.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

import classification as c  # noqa: E402


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return c.load_iris_frame()


@pytest.fixture(scope="module")
def clean_frame(frame: pd.DataFrame) -> pd.DataFrame:
    clean, _ = c.drop_duplicates(frame)
    return clean


@pytest.fixture(scope="module")
def split(clean_frame: pd.DataFrame):
    return c.split_dataset(clean_frame)


@pytest.fixture(scope="module")
def logreg(split):
    X_train, _, y_train, _ = split
    return c.tune_logistic_regression(X_train, y_train)


# --------------------------------------------------------------------------- #
# Dataset loading and consistency
# --------------------------------------------------------------------------- #
def test_dataset_loads_with_expected_columns(frame):
    assert list(frame.columns) == list(c.FEATURE_NAMES) + ["target", "species"]
    assert len(frame) == 150


def test_feature_and_target_consistency(frame):
    assert frame[list(c.FEATURE_NAMES)].shape[1] == 4
    assert frame["target"].between(0, 2).all()
    # species is a pure relabelling of target
    assert frame.groupby("target")["species"].nunique().max() == 1
    assert set(frame["species"]) == set(c.TARGET_NAMES)


def test_features_are_numeric_and_complete(frame):
    assert all(pd.api.types.is_numeric_dtype(frame[col]) for col in c.FEATURE_NAMES)
    assert frame[list(c.FEATURE_NAMES) + ["target"]].isna().sum().sum() == 0
    assert np.isfinite(frame[list(c.FEATURE_NAMES)].to_numpy()).all()


def test_duplicate_detection_matches_deduplication(frame):
    duplicates = c.find_duplicates(frame)
    clean, n_dropped = c.drop_duplicates(frame)
    assert n_dropped == len(duplicates)
    assert len(clean) == len(frame) - n_dropped
    # after cleaning there can be no exact duplicate observation left
    assert clean.duplicated(subset=list(c.FEATURE_NAMES) + ["target"]).sum() == 0


# --------------------------------------------------------------------------- #
# Splitting
# --------------------------------------------------------------------------- #
def test_split_sizes_follow_80_20(split):
    X_train, X_test, y_train, y_test = split
    total = len(X_train) + len(X_test)
    assert len(X_test) == round(total * c.TEST_SIZE)
    assert len(X_train) == total - len(X_test)


def test_split_is_reproducible(clean_frame):
    first = c.split_dataset(clean_frame)
    second = c.split_dataset(clean_frame)
    for a, b in zip(first, second, strict=True):
        assert np.array_equal(np.asarray(a), np.asarray(b))


def test_split_is_stratified(split):
    _, _, y_train, y_test = split
    assert set(y_train.unique()) == {0, 1, 2}
    assert set(y_test.unique()) == {0, 1, 2}
    # every class appears in the test set with roughly the expected share
    test_share = y_test.value_counts(normalize=True).sort_index()
    train_share = y_train.value_counts(normalize=True).sort_index()
    assert np.allclose(test_share.to_numpy(), train_share.to_numpy(), atol=0.05)


def test_train_and_test_rows_do_not_overlap(split):
    X_train, X_test, _, _ = split
    train_rows = {tuple(row) for row in X_train.to_numpy()}
    test_rows = {tuple(row) for row in X_test.to_numpy()}
    assert train_rows.isdisjoint(test_rows), "identical observations crossed the split"


def test_split_preserves_feature_order(split):
    X_train, X_test, _, _ = split
    assert list(X_train.columns) == list(c.FEATURE_NAMES)
    assert list(X_test.columns) == list(c.FEATURE_NAMES)


# --------------------------------------------------------------------------- #
# Pipelines and fitting
# --------------------------------------------------------------------------- #
def test_logistic_regression_pipeline_scales_before_classifying():
    pipeline = c.build_logistic_regression_pipeline()
    assert [name for name, _ in pipeline.steps] == ["scaler", "clf"]
    assert isinstance(pipeline.named_steps["scaler"], c.StandardScaler)
    assert isinstance(pipeline.named_steps["clf"], c.LogisticRegression)


def test_decision_tree_pipeline_has_no_scaler():
    pipeline = c.build_decision_tree_pipeline()
    assert [name for name, _ in pipeline.steps] == ["clf"]


def test_models_fit_and_predict_valid_shapes(split, logreg):
    X_train, X_test, y_train, _ = split
    tree = c.build_decision_tree_pipeline(max_depth=3).fit(X_train, y_train)
    for model in (logreg.best_estimator_, tree):
        predictions = model.predict(X_test)
        assert predictions.shape == (len(X_test),)
        assert set(np.unique(predictions)).issubset({0, 1, 2})


def test_probabilities_are_shaped_and_normalised(split, logreg):
    _, X_test, _, _ = split
    tree = c.build_decision_tree_pipeline(max_depth=3)
    tree.fit(split[0], split[2])
    for model in (logreg.best_estimator_, tree):
        probabilities = model.predict_proba(X_test)
        assert probabilities.shape == (len(X_test), 3)
        assert np.allclose(probabilities.sum(axis=1), 1.0)
        assert (probabilities >= 0).all()


def test_scaler_fitted_on_training_data_only(split, clean_frame):
    """The scaler's statistics must come from train, not from test or the full data."""
    from sklearn.preprocessing import StandardScaler

    X_train, X_test, y_train, _ = split
    pipeline = c.build_logistic_regression_pipeline().fit(X_train, y_train)
    scaler = pipeline.named_steps["scaler"]

    train_mean = X_train.mean().to_numpy()
    test_mean = X_test.mean().to_numpy()
    full_mean = clean_frame[list(c.FEATURE_NAMES)].mean().to_numpy()

    # 1. exactly the training statistics, and nothing else
    assert np.allclose(scaler.mean_, train_mean)
    assert np.allclose(scaler.mean_, StandardScaler().fit(X_train).mean_)

    # 2. demonstrably not the test statistics, nor the whole-dataset statistics
    assert not np.allclose(scaler.mean_, test_mean)
    assert not np.allclose(scaler.mean_, full_mean)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def test_evaluation_reports_expected_metric_keys(split, logreg):
    _, X_test, _, y_test = split
    result = c.evaluate_classifier(logreg.best_estimator_, X_test, y_test, "logreg")
    for key in (
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_precision",
        "weighted_recall",
        "weighted_f1",
    ):
        assert 0.0 <= result[key] <= 1.0
    assert len(result["confusion_matrix"]) == 3
    assert set(result["per_class"]) == set(c.TARGET_NAMES)
    assert sum(v["support"] for v in result["per_class"].values()) == len(y_test)


def test_confusion_matrix_totals_match_test_size(split, logreg):
    _, X_test, _, y_test = split
    result = c.evaluate_classifier(logreg.best_estimator_, X_test, y_test, "logreg")
    matrix = np.asarray(result["confusion_matrix"])
    assert matrix.shape == (3, 3)
    assert matrix.sum() == len(y_test)


def test_metrics_table_has_one_row_per_model(split, logreg):
    _, X_test, _, y_test = split
    dummy = c.build_dummy_baseline().fit(split[0], split[2])
    results = [
        c.evaluate_classifier(dummy, X_test, y_test, "dummy"),
        c.evaluate_classifier(logreg.best_estimator_, X_test, y_test, "logreg"),
    ]
    table = c.metrics_table(results)
    assert len(table) == 2
    assert set(table["model"]) == {"dummy", "logreg"}


def test_cross_validation_returns_mean_and_std(split, logreg):
    summary = c.cross_validate_model(logreg.best_estimator_, split[0], split[2])
    assert 0.0 <= summary["cv_accuracy_mean"] <= 1.0
    assert 0.0 <= summary["cv_macro_f1_mean"] <= 1.0
    assert summary["cv_accuracy_std"] >= 0.0
    assert summary["cv_macro_f1_std"] >= 0.0


# --------------------------------------------------------------------------- #
# Prediction helper and input validation
# --------------------------------------------------------------------------- #
def test_predict_species_returns_label_and_probabilities(logreg):
    result = c.predict_species(logreg.best_estimator_, 5.1, 3.5, 1.4, 0.2, "logreg")
    assert result["predicted_species"] in c.TARGET_NAMES
    assert set(result["probabilities"]) == set(c.TARGET_NAMES)
    assert np.isclose(sum(result["probabilities"].values()), 1.0)
    assert result["model"] == "logreg"
    assert result["probabilities_are_calibrated"] is False


@pytest.mark.parametrize(
    "measurements",
    [
        [5.1, 3.5, 1.4],  # too few
        [5.1, 3.5, 1.4, 0.2, 9.9],  # too many
    ],
)
def test_validate_measurements_rejects_wrong_shape(measurements):
    with pytest.raises(c.InvalidMeasurementError):
        c.validate_measurements(measurements)


@pytest.mark.parametrize(
    "measurements",
    [
        [5.1, 3.5, 1.4, float("nan")],
        [5.1, 3.5, 1.4, float("inf")],
        [5.1, 3.5, 1.4, -0.2],
        ["a", 3.5, 1.4, 0.2],
    ],
)
def test_validate_measurements_rejects_invalid_values(measurements):
    with pytest.raises(c.InvalidMeasurementError):
        c.validate_measurements(measurements)


def test_validate_measurements_accepts_valid_observation():
    values = c.validate_measurements([5.1, 3.5, 1.4, 0.2])
    assert values.shape == (1, 4)


def test_out_of_range_values_produce_warning_not_error(logreg):
    result = c.predict_species(logreg.best_estimator_, 12.0, 3.5, 1.4, 0.2, "logreg")
    assert result["warnings"]
    assert "outside the observed training range" in result["warnings"][0]


# --------------------------------------------------------------------------- #
# Environment metadata
# --------------------------------------------------------------------------- #
def test_environment_info_records_required_versions():
    info = c.collect_environment_info()
    for key in ("python", "numpy", "pandas", "scikit_learn", "matplotlib", "seaborn"):
        assert info[key]
    assert info["random_state"] == c.RANDOM_STATE