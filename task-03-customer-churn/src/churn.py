"""Reusable utilities for Task 03 — Telco Customer Churn classification.

Design rules enforced here (see AGENTS.md):
* every fitted transformation lives inside a pipeline, so it can only ever see
  training data — including SMOTE, which must never touch validation/test rows;
* the held-out test set is evaluated once;
* imbalance is handled with class weighting (and SMOTE inside training folds),
  never by resampling the whole dataset;
* all randomness is seeded with ``RANDOM_STATE``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_JOBS = 2
CV_FOLDS = 5

TARGET = "Churn"
ID_COLUMN = "customerID"
TARGET_THRESHOLD = 0.80  # the internship's stated ROC-AUC goal

CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]
NUMERIC_FEATURES = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
FEATURE_NAMES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

RF_NAME = "RandomForest"
XGB_NAME = "XGBoost"


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_churn_dataframe(path: str | Path = "datasets/Telco-Customer-Churn.csv") -> pd.DataFrame:
    """Load the Telco churn file and repair the known schema problems.

    The published file stores ``TotalCharges`` as text with blank entries for
    customers who have not been billed yet. Those blanks are coerced to ``NaN``
    (counted, not silently dropped) so the imputer inside the pipeline can handle
    them from training statistics only.
    """
    frame = pd.read_csv(path)
    missing = [c for c in FEATURE_NAMES + [TARGET] if c not in frame.columns]
    if missing:
        raise ValueError(f"dataset is missing expected columns: {missing}")

    frame["TotalCharges"] = pd.to_numeric(frame["TotalCharges"], errors="coerce")
    frame[TARGET] = (frame[TARGET].astype(str).str.strip().str.lower() == "yes").astype(int)
    return frame


def dataset_report(frame: pd.DataFrame) -> dict[str, Any]:
    """Summarise rows, missingness, imbalance and the coerced column."""
    churn = frame[TARGET]
    return {
        "n_rows": int(len(frame)),
        "n_columns": int(frame.shape[1]),
        "numeric_features": list(NUMERIC_FEATURES),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "missing_values": {c: int(frame[c].isna().sum()) for c in FEATURE_NAMES + [TARGET]},
        "missing_total": int(frame[FEATURE_NAMES + [TARGET]].isna().sum().sum()),
        "total_charges_coerced_nan": int(frame["TotalCharges"].isna().sum()),
        "duplicate_rows": int(frame.duplicated().sum()),
        "class_counts": {str(k): int(v) for k, v in churn.value_counts().sort_index().items()},
        "churn_rate": float(churn.mean()),
        "imbalance_ratio": float((churn == 0).sum() / max((churn == 1).sum(), 1)),
    }


def split_dataset(
    frame: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified 80/20 split — stratification matters because churn is 26.5%."""
    X = frame[FEATURE_NAMES].copy()
    y = frame[TARGET].astype(int).copy()
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


# --------------------------------------------------------------------------- #
# Preprocessing
# --------------------------------------------------------------------------- #
def build_preprocessor() -> ColumnTransformer:
    """Numeric: median impute + scale. Categorical: most frequent + one-hot."""
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric, list(NUMERIC_FEATURES)),
            ("cat", categorical, list(CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
    )


def build_pipeline(estimator: Any, sampler: Any = None) -> Pipeline:
    """Preprocessing + optional resampler + estimator as one object.

    When a sampler is supplied (e.g. SMOTE) the pipeline must be the
    ``imblearn`` variant so that resampling happens *inside* each training fold
    and never on validation data.
    """
    steps: list[tuple[str, Any]] = [("preprocess", build_preprocessor())]
    if sampler is not None:
        steps.append(("sampler", sampler))
    steps.append(("model", estimator))
    if sampler is None:
        return Pipeline(steps=steps)
    from imblearn.pipeline import Pipeline as ImbPipeline

    return ImbPipeline(steps=steps)


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
def _random_forest(**kwargs: Any) -> Any:
    from sklearn.ensemble import RandomForestClassifier

    params: dict[str, Any] = {
        "n_estimators": 400,
        "class_weight": "balanced",   # handles imbalance without resampling the data
        "random_state": RANDOM_STATE,
        "n_jobs": N_JOBS,
    }
    params.update(kwargs)
    return RandomForestClassifier(**params)


def _xgboost(**kwargs: Any) -> Any:
    from xgboost import XGBClassifier

    params: dict[str, Any] = {
        "n_estimators": 400,
        "learning_rate": 0.05,
        "max_depth": 4,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "eval_metric": "logloss",
        "tree_method": "hist",
        "random_state": RANDOM_STATE,
        "n_jobs": N_JOBS,
    }
    params.update(kwargs)
    return XGBClassifier(**params)


def xgboost_available() -> bool:
    try:
        import xgboost  # noqa: F401
    except ImportError:
        return False
    return True


def build_random_forest(sampler: Any = None, **kwargs: Any) -> Pipeline:
    return build_pipeline(_random_forest(**kwargs), sampler=sampler)


def build_xgboost(
    scale_pos_weight: float | None = None, sampler: Any = None, **kwargs: Any
) -> Pipeline:
    """XGBoost with ``scale_pos_weight`` as the imbalance control."""
    if scale_pos_weight is not None:
        kwargs.setdefault("scale_pos_weight", scale_pos_weight)
    return build_pipeline(_xgboost(**kwargs), sampler=sampler)


def build_smote(random_state: int = RANDOM_STATE) -> Any:
    """SMOTE for use *inside* a pipeline (training folds only)."""
    from imblearn.over_sampling import SMOTE

    return SMOTE(random_state=random_state)


def build_logistic_reference() -> Pipeline:
    """Cheap interpretable reference, useful as a sanity anchor."""
    return build_pipeline(
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)
    )


def make_cv(random_state: int = RANDOM_STATE, n_splits: int = CV_FOLDS) -> StratifiedKFold:
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def tune_hyperparameters(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_jobs: int = N_JOBS,
) -> GridSearchCV:
    """Small, bounded grid scored by ROC-AUC on training folds only."""
    if model_name == RF_NAME:
        estimator = build_random_forest()
        grid = {
            "model__max_depth": [None, 10],
            "model__min_samples_leaf": [1, 4],
        }
    elif model_name == XGB_NAME:
        estimator = build_xgboost()
        grid = {
            "model__max_depth": [3, 4, 6],
            "model__learning_rate": [0.05, 0.1],
        }
    else:
        raise ValueError(f"unsupported model for tuning: {model_name!r}")

    search = GridSearchCV(
        estimator=estimator,
        param_grid=grid,
        scoring="roc_auc",
        cv=make_cv(),
        n_jobs=n_jobs,
        refit=True,
        error_score="raise",
    )
    search.fit(X_train, y_train)
    return search


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def evaluate_classifier(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
) -> dict[str, Any]:
    """Full metric set plus the data needed to draw ROC and confusion figures."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    report = classification_report(
        y_test, y_pred, labels=[0, 1], target_names=["no churn", "churn"],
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
        "pr_auc": float(average_precision_score(y_test, y_proba)),
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist(),
        "per_class": {
            name: {k: float(report[name][k]) for k in ("precision", "recall", "f1-score")}
            | {"support": int(report[name]["support"])}
            for name in ("no churn", "churn")
        },
        "roc_points": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
    }


def cross_validate_model(
    model: Pipeline, X_train: pd.DataFrame, y_train: pd.Series, n_jobs: int = N_JOBS
) -> dict[str, float]:
    scores = cross_validate(
        model, X_train, y_train, cv=make_cv(),
        scoring={"roc_auc": "roc_auc", "f1": "f1", "accuracy": "accuracy"},
        n_jobs=n_jobs,
    )
    return {
        "cv_roc_auc_mean": float(scores["test_roc_auc"].mean()),
        "cv_roc_auc_std": float(scores["test_roc_auc"].std()),
        "cv_f1_mean": float(scores["test_f1"].mean()),
        "cv_f1_std": float(scores["test_f1"].std()),
        "cv_accuracy_mean": float(scores["test_accuracy"].mean()),
        "cv_accuracy_std": float(scores["test_accuracy"].std()),
    }


def metrics_table(results: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "model": r["model"],
                "roc_auc": r["roc_auc"],
                "pr_auc": r["pr_auc"],
                "accuracy": r["accuracy"],
                "precision": r["precision"],
                "recall": r["recall"],
                "f1": r["f1"],
            }
            for r in results
        ]
    ).sort_values("roc_auc", ascending=False, ignore_index=True)


def meets_target(result: dict[str, Any], threshold: float = TARGET_THRESHOLD) -> bool:
    """Whether the internship's ROC-AUC goal was actually met (0.80)."""
    return bool(result["roc_auc"] >= threshold)


# --------------------------------------------------------------------------- #
# Feature importance
# --------------------------------------------------------------------------- #
def feature_importance_frame(model: Pipeline, top_n: int = 10) -> pd.DataFrame:
    """Impurity/gain importance aligned with the transformed feature names."""
    names = model.named_steps["preprocess"].get_feature_names_out()
    importances = model.named_steps["model"].feature_importances_
    frame = pd.DataFrame({"feature": names, "importance": importances})
    frame["feature"] = (
        frame["feature"].str.replace("num__", "", regex=False)
        .str.replace("cat__", "", regex=False)
    )
    return frame.sort_values("importance", ascending=False, ignore_index=True).head(top_n)


# --------------------------------------------------------------------------- #
# Prediction helper
# --------------------------------------------------------------------------- #
class InvalidCustomerInput(ValueError):
    """Raised when a customer record is malformed."""


def validate_customer(record: dict[str, Any]) -> pd.DataFrame:
    if not isinstance(record, dict):
        raise InvalidCustomerInput(f"expected a dict, got {type(record).__name__}")
    missing = [c for c in FEATURE_NAMES if c not in record]
    if missing:
        raise InvalidCustomerInput(f"missing features: {missing}")
    unexpected = [k for k in record if k not in FEATURE_NAMES]
    if unexpected:
        raise InvalidCustomerInput(f"unexpected features: {unexpected}")

    row: dict[str, Any] = {}
    for name in NUMERIC_FEATURES:
        value = record[name]
        if isinstance(value, bool) or not isinstance(
            value, (int, float, np.integer, np.floating)
        ):
            raise InvalidCustomerInput(
                f"{name} must be numeric, got {type(value).__name__}"
            )
        if not np.isfinite(float(value)):
            raise InvalidCustomerInput(f"{name} must be finite, got {value!r}")
        if float(value) < 0:
            raise InvalidCustomerInput(f"{name} must be non-negative, got {value!r}")
        row[name] = float(value)

    for name in CATEGORICAL_FEATURES:
        value = record[name]
        if not isinstance(value, str) or not value.strip():
            raise InvalidCustomerInput(f"{name} must be a non-empty string, got {value!r}")
        row[name] = value.strip()

    return pd.DataFrame([row], columns=FEATURE_NAMES)


def predict_churn(model: Pipeline, model_name: str, record: dict[str, Any]) -> dict[str, Any]:
    """Predict churn probability for one customer.

    Returns the probability, the decision at the model's default 0.5 threshold,
    and a note that the probability is not a calibrated risk estimate.
    """
    frame = validate_customer(record)
    probability = float(model.predict_proba(frame)[0, 1])
    return {
        "churn_probability": probability,
        "predicted_label": int(probability >= 0.5),
        "predicted_outcome": "churn" if probability >= 0.5 else "no churn",
        "model": model_name,
        "probability_is_calibrated": False,
        "note": (
            "probabilities are model outputs, not calibrated risk; the 0.5 cut-off "
            "is arbitrary and should be chosen from the cost of a missed churner"
        ),
    }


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

    import matplotlib
    import sklearn

    info = {
        "python": platform.python_version(),
        "executable": sys.executable,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "matplotlib": matplotlib.__version__,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "cv_folds": CV_FOLDS,
        "n_jobs": N_JOBS,
        "xgboost": None,
    }
    try:
        import xgboost

        info["xgboost"] = xgboost.__version__
    except ImportError:
        info["xgboost"] = "not installed"
    try:
        import imblearn

        info["imbalanced_learn"] = imblearn.__version__
    except ImportError:
        info["imbalanced_learn"] = "not installed"
    return info
