"""Reusable utilities for Task 01 — Iris multi-class classification.

The notebook in ``notebooks/classification.ipynb`` is the deliverable; this
module holds the logic it calls so that the same code can be unit-tested and
reused without copy-paste drift.

Design rules enforced here (see AGENTS.md):
* every preprocessing step is fitted inside a scikit-learn ``Pipeline`` so it
  can only ever see training data;
* the held-out test set is never used for fitting, tuning or model selection;
* all randomness is seeded with ``RANDOM_STATE``.
"""

from __future__ import annotations

import json
import platform
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

FEATURE_NAMES = ("sepal_length", "sepal_width", "petal_length", "petal_width")
TARGET_NAMES = ("setosa", "versicolor", "virginica")

# Ranges observed in the training data, used only to warn about unusual input.
# Values are centimetres (scikit-learn's bundled copy of Fisher's measurements).
_OBSERVED_RANGES = {
    "sepal_length": (4.0, 8.0),
    "sepal_width": (2.0, 4.5),
    "petal_length": (1.0, 7.0),
    "petal_width": (0.1, 2.6),
}


# --------------------------------------------------------------------------- #
# Dataset loading and inspection
# --------------------------------------------------------------------------- #
def load_iris_frame() -> pd.DataFrame:
    """Return the Iris dataset as a DataFrame with readable columns.

    Columns are the four measurements in centimetres plus:
    ``target`` (0/1/2) and ``species`` (the human-readable class name).
    """
    bunch = load_iris(as_frame=True)
    frame = bunch.frame.copy()
    frame.columns = list(FEATURE_NAMES) + ["target"]
    frame["species"] = frame["target"].map(dict(enumerate(TARGET_NAMES)))
    return frame


def find_duplicates(frame: pd.DataFrame) -> pd.DataFrame:
    """Return rows that duplicate an earlier row (same measurements AND label)."""
    duplicated = frame.duplicated(subset=list(FEATURE_NAMES) + ["target"], keep="first")
    return frame[duplicated]


def drop_duplicates(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop exact duplicate observations. Returns (clean_frame, n_dropped).

    Identical feature vectors with the same label carry no extra information,
    but if they were allowed to straddle the train/test split they would let
    the model "recognise" a test row it effectively saw in training — an
    optimistic bias. Removing them before splitting prevents that.
    """
    n_before = len(frame)
    clean = frame.drop_duplicates(subset=list(FEATURE_NAMES) + ["target"], keep="first")
    clean = clean.reset_index(drop=True)
    return clean, n_before - len(clean)


def describe_dataset(frame: pd.DataFrame) -> dict[str, Any]:
    """Summarise the dataset (dimensions, dtypes, missingness, balance)."""
    return {
        "n_rows": int(len(frame)),
        "n_features": len(FEATURE_NAMES),
        "n_classes": int(frame["target"].nunique()),
        "feature_dtypes": {c: str(frame[c].dtype) for c in FEATURE_NAMES},
        "missing_values": {c: int(frame[c].isna().sum()) for c in frame.columns},
        "class_counts": {
            k: int(v) for k, v in frame["species"].value_counts().sort_index().items()
        },
        "feature_ranges": {
            c: {"min": float(frame[c].min()), "max": float(frame[c].max())}
            for c in FEATURE_NAMES
        },
    }


def split_dataset(
    frame: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified 80/20 split; returns X_train, X_test, y_train, y_test.

    ``stratify`` keeps the class proportions identical in both partitions,
    which matters when classes are small: a plain random split could leave a
    class with too few (or zero) test examples.
    """
    X = frame[list(FEATURE_NAMES)].to_numpy(dtype=float)
    y = frame["target"].to_numpy(dtype=int)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return (
        pd.DataFrame(X_train, columns=FEATURE_NAMES),
        pd.DataFrame(X_test, columns=FEATURE_NAMES),
        pd.Series(y_train, name="target"),
        pd.Series(y_test, name="target"),
    )


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
def build_logistic_regression_pipeline(**clf_kwargs: Any) -> Pipeline:
    """StandardScaler → LogisticRegression.

    The scaler lives *inside* the pipeline, so ``fit`` computes the mean and
    standard deviation from training folds only and ``predict`` reuses them.
    """
    params: dict[str, Any] = {"max_iter": 1000, "random_state": RANDOM_STATE}
    params.update(clf_kwargs)
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(**params)),
        ]
    )


def build_decision_tree_pipeline(**clf_kwargs: Any) -> Pipeline:
    """DecisionTreeClassifier, deliberately without scaling.

    Trees split on order statistics (``x <= threshold``), which is invariant
    to monotonic rescaling, so standardisation changes nothing for them. A
    bare pipeline keeps that distinction explicit and testable.
    """
    params: dict[str, Any] = {"criterion": "gini", "random_state": RANDOM_STATE}
    params.update(clf_kwargs)
    return Pipeline(steps=[("clf", DecisionTreeClassifier(**params))])


def build_dummy_baseline() -> Pipeline:
    """Reference baseline: always predicts the most frequent training class."""
    return Pipeline(
        steps=[("clf", DummyClassifier(strategy="most_frequent", random_state=RANDOM_STATE))]
    )


def make_cv(random_state: int = RANDOM_STATE, n_splits: int = CV_FOLDS) -> StratifiedKFold:
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def tune_logistic_regression(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    c_values: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0),
    n_splits: int = CV_FOLDS,
) -> GridSearchCV:
    """Grid search over the inverse regularisation strength ``C``.

    Tuning is scored with macro-F1 under stratified K-fold on the *training*
    data. The test set is not passed to this function at all.
    """
    search = GridSearchCV(
        estimator=build_logistic_regression_pipeline(),
        param_grid={"clf__C": list(c_values)},
        scoring="f1_macro",
        cv=make_cv(n_splits=n_splits),
        n_jobs=1,
        refit=True,
    )
    search.fit(X_train, y_train)
    return search


def tune_decision_tree(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    max_depths: tuple[int | None, ...] = (2, 3, 4, 5, None),
    min_samples_leaf: tuple[int, ...] = (1, 2, 4),
    n_splits: int = CV_FOLDS,
) -> GridSearchCV:
    """Bounded grid search over tree depth and leaf size (macro-F1, training CV)."""
    search = GridSearchCV(
        estimator=build_decision_tree_pipeline(),
        param_grid={
            "clf__max_depth": list(max_depths),
            "clf__min_samples_leaf": list(min_samples_leaf),
        },
        scoring="f1_macro",
        cv=make_cv(n_splits=n_splits),
        n_jobs=1,
        refit=True,
    )
    search.fit(X_train, y_train)
    return search


def cross_validate_model(
    model: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = CV_FOLDS,
) -> dict[str, float]:
    """Cross-validated accuracy and macro-F1 on the training set only."""
    scores = cross_validate(
        model,
        X_train,
        y_train,
        cv=make_cv(n_splits=n_splits),
        scoring={"accuracy": "accuracy", "f1_macro": "f1_macro"},
        n_jobs=1,
    )
    return {
        "cv_accuracy_mean": float(scores["test_accuracy"].mean()),
        "cv_accuracy_std": float(scores["test_accuracy"].std()),
        "cv_macro_f1_mean": float(scores["test_f1_macro"].mean()),
        "cv_macro_f1_std": float(scores["test_f1_macro"].std()),
    }


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def evaluate_classifier(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
) -> dict[str, Any]:
    """Compute the full metric set for one fitted model on held-out data."""
    started = time.perf_counter()
    y_pred = model.predict(X_test)
    elapsed = time.perf_counter() - started

    report = classification_report(
        y_test,
        y_pred,
        labels=list(range(len(TARGET_NAMES))),
        target_names=list(TARGET_NAMES),
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_test, y_pred, labels=list(range(len(TARGET_NAMES))))

    macro = ["precision", "recall", "f1-score"]
    result: dict[str, Any] = {
        "model": model_name,
        "n_test": int(len(y_test)),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "macro_precision": float(precision_score(y_test, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_test, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "weighted_precision": float(
            precision_score(y_test, y_pred, average="weighted", zero_division=0)
        ),
        "weighted_recall": float(recall_score(y_test, y_pred, average="weighted", zero_division=0)),
        "weighted_f1": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
        "confusion_matrix": matrix.tolist(),
        "per_class": {
            name: {metric: float(report[name][metric]) for metric in macro}
            | {"support": int(report[name]["support"])}
            for name in TARGET_NAMES
        },
        "predict_seconds": float(elapsed),
    }
    return result


def metrics_table(results: list[dict[str, Any]]) -> pd.DataFrame:
    """Flatten evaluation dictionaries into the reportable comparison table."""
    return pd.DataFrame(
        [
            {
                "model": r["model"],
                "accuracy": r["accuracy"],
                "macro_precision": r["macro_precision"],
                "macro_recall": r["macro_recall"],
                "macro_f1": r["macro_f1"],
                "weighted_precision": r["weighted_precision"],
                "weighted_recall": r["weighted_recall"],
                "weighted_f1": r["weighted_f1"],
            }
            for r in results
        ]
    ).sort_values("macro_f1", ascending=False, ignore_index=True)


def collect_environment_info() -> dict[str, Any]:
    """Record the interpreter and library versions used for the experiment."""
    import sys

    import matplotlib
    import scipy
    import seaborn
    import sklearn

    return {
        "python": platform.python_version(),
        "executable": sys.executable,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "matplotlib": matplotlib.__version__,
        "seaborn": seaborn.__version__,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "cv_folds": CV_FOLDS,
    }


# --------------------------------------------------------------------------- #
# Prediction helper
# --------------------------------------------------------------------------- #
class InvalidMeasurementError(ValueError):
    """Raised when measurements are not four finite, positive numbers."""


def validate_measurements(measurements: Any) -> np.ndarray:
    """Validate a single 4-feature observation and return it as shape (1, 4).

    Checks numeric type, shape, finiteness and positivity. Out-of-range but
    plausible values are allowed (they may simply be unusual flowers); callers
    receive a warning via :func:`check_observed_range` instead.
    """
    array = np.asarray(measurements, dtype=object)
    if array.shape != (4,):
        raise InvalidMeasurementError(
            f"expected 4 measurements "
            f"(sepal_length, sepal_width, petal_length, petal_width), got shape {array.shape}"
        )
    try:
        values = array.astype(float)
    except (TypeError, ValueError) as exc:
        raise InvalidMeasurementError(f"measurements must be numeric: {exc}") from exc
    if not np.all(np.isfinite(values)):
        raise InvalidMeasurementError("measurements must be finite (no NaN or inf)")
    if np.any(values <= 0):
        raise InvalidMeasurementError("measurements must be positive centimetres")
    return values.reshape(1, 4)


def check_observed_range(values: np.ndarray) -> list[str]:
    """Return human-readable warnings for values outside the training range."""
    warnings: list[str] = []
    for name, value in zip(FEATURE_NAMES, np.ravel(values), strict=True):
        low, high = _OBSERVED_RANGES[name]
        if not low <= float(value) <= high:
            warnings.append(
                f"{name}={value:.2f} cm is outside the observed training range "
                f"[{low}, {high}] — the prediction is an extrapolation"
            )
    return warnings


def predict_species(
    model: Pipeline,
    sepal_length: float,
    sepal_width: float,
    petal_length: float,
    petal_width: float,
    model_name: str = "model",
) -> dict[str, Any]:
    """Predict the Iris species for one observation.

    Returns the predicted label, the class probabilities, every class name and
    a list of range warnings. Probabilities come from the pipeline's own
    ``predict_proba`` and are *not* calibrated confidence estimates.
    """
    values = validate_measurements([sepal_length, sepal_width, petal_length, petal_width])
    # Pass a DataFrame so the fitted pipeline sees the same feature names it
    # was trained on (avoids a scikit-learn feature-name warning).
    observation = pd.DataFrame(values, columns=list(FEATURE_NAMES))
    probabilities = model.predict_proba(observation)[0]
    index = int(np.argmax(probabilities))
    return {
        "predicted_species": TARGET_NAMES[index],
        "predicted_class_index": index,
        "probabilities": {
            name: float(prob) for name, prob in zip(TARGET_NAMES, probabilities, strict=True)
        },
        "model": model_name,
        "warnings": check_observed_range(values),
        "probabilities_are_calibrated": False,
    }


@dataclass
class ExperimentArtifacts:
    """Container for the objects the notebook persists to ``results/``."""

    results: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def write_metrics_csv(self, path: Path, cv_rows: dict[str, dict[str, float]]) -> Path:
        table = metrics_table(self.results)
        table["cv_accuracy_mean"] = table["model"].map(
            lambda m: cv_rows.get(m, {}).get("cv_accuracy_mean")
        )
        table["cv_accuracy_std"] = table["model"].map(
            lambda m: cv_rows.get(m, {}).get("cv_accuracy_std")
        )
        table["cv_macro_f1_mean"] = table["model"].map(
            lambda m: cv_rows.get(m, {}).get("cv_macro_f1_mean")
        )
        table["cv_macro_f1_std"] = table["model"].map(
            lambda m: cv_rows.get(m, {}).get("cv_macro_f1_std")
        )
        table.to_csv(path, index=False, float_format="%.6f")
        return path

    def write_reports_json(self, path: Path) -> Path:
        payload = {r["model"]: r for r in self.results}
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path