"""Reusable utilities for Task 02 — California Housing regression.

The notebook in ``notebooks/housing_prediction.ipynb`` is the deliverable; this
module holds the logic it calls so the same behaviour can be unit-tested.

Design rules enforced here (see AGENTS.md):
* every fitted transformation lives inside a scikit-learn ``Pipeline``, so it can
  only ever see training data;
* the held-out test partition is used once, for the final evaluation;
* all randomness is seeded with ``RANDOM_STATE``;
* CPU parallelism is bounded by ``N_JOBS``.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_JOBS = 2
CV_FOLDS = 5

TARGET = "median_house_value"

# The Datheon-supplied California Housing file carries eight numeric features
# plus one categorical attribute. sklearn's bundled loader would drop
# ocean_proximity, so the local file is used and the schema is validated here.
NUMERIC_FEATURES = [
    "longitude",
    "latitude",
    "housing_median_age",
    "total_rooms",
    "total_bedrooms",
    "population",
    "households",
    "median_income",
]
CATEGORICAL_FEATURES = ["ocean_proximity"]
FEATURE_NAMES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

ENGINEERED_FEATURES = [
    "rooms_per_household",
    "bedrooms_ratio",
    "population_per_household",
    "income_x_age",
    "income_x_rooms",
]

# Ridge and Lasso use different objective conventions, so their grids differ.
# The Lasso grid is expressed in standardised-target units: Lasso is fitted
# through a TransformedTargetRegressor (see build_lasso) because the raw target
# is in USD ~2e5, which inflates scikit-learn's duality-gap tolerance and
# prevents convergence at small alpha even after 50,000 sweeps.
RIDGE_ALPHAS = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
LASSO_ALPHAS = (0.0001, 0.001, 0.01, 0.1, 1.0)
LASSO_MAX_ITER = 5000

BASELINE_NAME = "DummyRegressor"
OLS_NAME = "OLS"
RIDGE_NAME = "Ridge"
LASSO_NAME = "Lasso"


# --------------------------------------------------------------------------- #
# Dataset loading and inspection
# --------------------------------------------------------------------------- #
def load_housing_dataframe(path: str | Path = "datasets/housing.csv") -> pd.DataFrame:
    """Load and validate the California Housing file.

    Raises ``ValueError`` if the schema is not the expected one, so a wrong file
    can never silently produce a plausible-looking experiment.
    """
    frame = pd.read_csv(path)
    missing = [c for c in FEATURE_NAMES + [TARGET] if c not in frame.columns]
    if missing:
        raise ValueError(f"dataset is missing expected columns: {missing}")
    frame[TARGET] = frame[TARGET].astype(float)
    return frame


def dataset_report(frame: pd.DataFrame) -> dict[str, Any]:
    """Summarise schema, missingness, duplicates, target behaviour and balance."""
    target = frame[TARGET]
    return {
        "n_rows": int(len(frame)),
        "n_columns": int(frame.shape[1]),
        "numeric_features": list(NUMERIC_FEATURES),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "feature_dtypes": {c: str(frame[c].dtype) for c in FEATURE_NAMES},
        "missing_values": {c: int(frame[c].isna().sum()) for c in FEATURE_NAMES + [TARGET]},
        "missing_total": int(frame[FEATURE_NAMES + [TARGET]].isna().sum().sum()),
        "duplicate_rows": int(frame.duplicated().sum()),
        "target": {
            "min": float(target.min()),
            "max": float(target.max()),
            "mean": float(target.mean()),
            "median": float(target.median()),
            "std": float(target.std()),
            "rows_at_max": int((target == target.max()).sum()),
            "fraction_at_max": float((target == target.max()).mean()),
        },
        "category_counts": {
            k: int(v) for k, v in frame[CATEGORICAL_FEATURES[0]].value_counts().items()
        },
    }


def split_dataset(
    frame: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Reproducible 80/20 split of a continuous-target regression problem.

    No stratification: the target is continuous, so ordinary classification
    stratification does not apply. The consequence (geographically correlated
    records can straddle the split) is documented rather than hidden.
    """
    X = frame[FEATURE_NAMES].copy()
    y = frame[TARGET].astype(float).copy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, shuffle=True
    )
    return X_train, X_test, y_train, y_test


# --------------------------------------------------------------------------- #
# Feature engineering
# --------------------------------------------------------------------------- #
class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Add a small, interpretable set of ratio and interaction features.

    All new columns are derived row-wise from existing ones, so there is nothing
    to "fit" — the transformer is stateless, which means it cannot leak.
    Denominators are replaced before division so a zero household count yields
    ``NaN`` (later imputed) instead of an infinity that would poison scaling.
    """

    def __init__(self, add_engineered: bool = True) -> None:
        self.add_engineered = add_engineered

    def fit(self, X: pd.DataFrame, y: Any = None) -> FeatureEngineer:  # noqa: ARG002
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(X).copy()

        def safe_div(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
            denom = denominator.replace(0, np.nan).astype(float)
            result = numerator.astype(float) / denom
            return result.replace([np.inf, -np.inf], np.nan)

        out["rooms_per_household"] = safe_div(out["total_rooms"], out["households"])
        out["bedrooms_ratio"] = safe_div(out["total_bedrooms"], out["total_rooms"])
        out["population_per_household"] = safe_div(out["population"], out["households"])
        out["income_x_age"] = out["median_income"].astype(float) * out[
            "housing_median_age"
        ].astype(float)
        out["income_x_rooms"] = out["median_income"].astype(float) * safe_div(
            out["total_rooms"], out["households"]
        )
        return out

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        base = list(self.feature_names_in_ if input_features is None else input_features)
        return np.asarray(base + ENGINEERED_FEATURES, dtype=object)


# --------------------------------------------------------------------------- #
# Preprocessing and pipelines
# --------------------------------------------------------------------------- #
def build_preprocessor(use_engineered: bool = True) -> Pipeline:
    """Row-wise feature engineering followed by column-wise preprocessing.

    Numeric: median imputation then standardisation (Ridge/Lasso are
    scale-dependent). Categorical: most-frequent imputation then one-hot
    encoding with ``handle_unknown="ignore"`` so an unseen category at inference
    time cannot raise.
    """
    numeric_cols = list(NUMERIC_FEATURES)
    if use_engineered:
        numeric_cols = numeric_cols + list(ENGINEERED_FEATURES)

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    transform = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, list(CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("engineer", FeatureEngineer(add_engineered=use_engineered)),
            ("columns", transform),
        ]
    )


def build_model_pipeline(estimator: Any, use_engineered: bool = True) -> Pipeline:
    """Preprocessing + estimator as one deployable object."""
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor(use_engineered=use_engineered)),
            ("model", estimator),
        ]
    )


def build_baseline(use_engineered: bool = True) -> Pipeline:
    """Reference model: always predicts the training mean."""
    return build_model_pipeline(
        DummyRegressor(strategy="mean"), use_engineered=use_engineered
    )


def build_ols(use_engineered: bool = True) -> Pipeline:
    return build_model_pipeline(LinearRegression(), use_engineered=use_engineered)


def build_ridge(alpha: float = 1.0, use_engineered: bool = True) -> Pipeline:
    return build_model_pipeline(Ridge(alpha=alpha, random_state=RANDOM_STATE), use_engineered)


def build_lasso(
    alpha: float = 0.001, max_iter: int = LASSO_MAX_ITER, use_engineered: bool = True
) -> Pipeline:
    """Lasso with a standardised target.

    Why the target wrapper: scikit-learn's coordinate-descent stopping rule is a
    duality gap compared against ``tol * ||y||^2``. With y in raw USD (~2e5), that
    threshold is ~1.7e10 while individual coefficient updates are far smaller, so
    Lasso reports non-convergence for any small alpha even after 50,000 sweeps.
    Standardising y (and mapping predictions back to USD automatically through
    ``TransformedTargetRegressor``) makes the problem well conditioned: the same
    alphas converge in tens of iterations. This is a numerical- conditioning fix,
    not a change to the statistical model.
    """
    lasso = TransformedTargetRegressor(
        regressor=Lasso(alpha=alpha, max_iter=max_iter, random_state=RANDOM_STATE),
        transformer=StandardScaler(),
    )
    return build_model_pipeline(lasso, use_engineered=use_engineered)


def make_cv(random_state: int = RANDOM_STATE, n_splits: int = CV_FOLDS) -> KFold:
    return KFold(n_splits=n_splits, shuffle=True, random_state=random_state)


# --------------------------------------------------------------------------- #
# Hyperparameter search
# --------------------------------------------------------------------------- #
def search_alpha(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    use_engineered: bool = True,
    n_jobs: int = N_JOBS,
) -> GridSearchCV:
    """Grid search over alpha, scored by negative RMSE on training folds only.

    scikit-learn maximises scores, so loss-based metrics are negated: a
    ``neg_root_mean_squared_error`` of ``-70000`` means an RMSE of 70,000 USD.
    """
    if model_name == RIDGE_NAME:
        estimator = Ridge(random_state=RANDOM_STATE)
        alphas = list(RIDGE_ALPHAS)
        param_name = "model__alpha"
        pipeline = build_model_pipeline(estimator, use_engineered=use_engineered)
    elif model_name == LASSO_NAME:
        alphas = list(LASSO_ALPHAS)
        param_name = "model__regressor__alpha"
        pipeline = build_lasso(alpha=alphas[0], use_engineered=use_engineered)
    else:
        raise ValueError(f"alpha search is only defined for Ridge/Lasso, got {model_name!r}")

    search = GridSearchCV(
        estimator=pipeline,
        param_grid={param_name: alphas},
        scoring="neg_root_mean_squared_error",
        cv=make_cv(),
        n_jobs=n_jobs,
        refit=True,
        error_score="raise",
    )
    search.fit(X_train, y_train)
    return search


def alpha_table(search: GridSearchCV) -> pd.DataFrame:
    """Search results with RMSE converted from negated values back to USD."""
    results = search.cv_results_
    params = results["params"]
    key = "model__regressor__alpha" if "model__regressor__alpha" in params[0] else "model__alpha"
    return pd.DataFrame(
        {
            "alpha": [p[key] for p in params],
            "cv_rmse_mean": -results["mean_test_score"],
            "cv_rmse_std": results["std_test_score"],
        }
    ).sort_values("alpha", ignore_index=True)


def lasso_convergence_report(X_train: pd.DataFrame, y_train: pd.Series) -> pd.DataFrame:
    """Record, per alpha, the sweeps used and whether convergence was reached.

    Reported honestly: a non-converged fit is a numerical result about *this*
    target scale, not something to hide behind a filtered warning stream.
    """
    rows = []
    for alpha in LASSO_ALPHAS:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pipeline = build_lasso(alpha=alpha).fit(X_train, y_train)
            unconverged = any("converge" in str(w.message).lower() for w in caught)
        inner = pipeline.named_steps["model"].regressor_
        rows.append(
            {
                "alpha": alpha,
                "n_iter": int(inner.n_iter_),
                "converged": not unconverged,
                "max_iter": LASSO_MAX_ITER,
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def evaluate_regressor(
    model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series, model_name: str
) -> dict[str, Any]:
    """MSE, RMSE, MAE and R² on held-out data, in native target units (USD)."""
    y_pred = model.predict(X_test)
    mse = float(mean_squared_error(y_test, y_pred))
    return {
        "model": model_name,
        "n_test": int(len(y_test)),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "mae": float(mean_absolute_error(y_test, y_pred)),
        "r2": float(r2_score(y_test, y_pred)),
    }


def cross_validate_regressor(
    model: Pipeline, X_train: pd.DataFrame, y_train: pd.Series, n_jobs: int = N_JOBS
) -> dict[str, float]:
    """Five-fold training-only CV: RMSE, MAE and R² means and standard deviations."""
    scores = cross_validate(
        model,
        X_train,
        y_train,
        cv=make_cv(),
        scoring={
            "rmse": "neg_root_mean_squared_error",
            "mae": "neg_mean_absolute_error",
            "r2": "r2",
        },
        n_jobs=n_jobs,
    )
    return {
        "cv_rmse_mean": float(-scores["test_rmse"].mean()),
        "cv_rmse_std": float(scores["test_rmse"].std()),
        "cv_mae_mean": float(-scores["test_mae"].mean()),
        "cv_mae_std": float(scores["test_mae"].std()),
        "cv_r2_mean": float(scores["test_r2"].mean()),
        "cv_r2_std": float(scores["test_r2"].std()),
    }


def metrics_table(results: list[dict[str, Any]]) -> pd.DataFrame:
    """Comparison table ordered by held-out RMSE (lower is better)."""
    return pd.DataFrame(
        [
            {
                "model": r["model"],
                "rmse": r["rmse"],
                "mae": r["mae"],
                "r2": r["r2"],
                "mse": r["mse"],
            }
            for r in results
        ]
    ).sort_values("rmse", ignore_index=True)


def residuals(y_true: pd.Series, y_pred: np.ndarray) -> pd.Series:
    """Residuals are defined as actual minus predicted, throughout the project."""
    return pd.Series(np.asarray(y_true) - np.asarray(y_pred), index=getattr(y_true, "index", None))


# --------------------------------------------------------------------------- #
# Multicollinearity diagnostics
# --------------------------------------------------------------------------- #
def correlation_pairs(frame: pd.DataFrame, threshold: float = 0.7) -> pd.DataFrame:
    """Highly correlated numeric feature pairs (|r| >= threshold)."""
    corr = frame[NUMERIC_FEATURES].corr(numeric_only=True)
    rows = []
    cols = corr.columns
    for i, left in enumerate(cols):
        for right in cols[i + 1 :]:
            value = corr.loc[left, right]
            if abs(value) >= threshold:
                rows.append({"feature_a": left, "feature_b": right, "correlation": float(value)})
    return pd.DataFrame(rows, columns=["feature_a", "feature_b", "correlation"]).sort_values(
        "correlation", key=lambda s: s.abs(), ascending=False, ignore_index=True
    )


def calculate_vif(frame: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Variance Inflation Factor from the inverse correlation matrix.

    Uses only NumPy: VIF_j = (R^{-1})_{jj}. No extra dependency is installed.

    If the correlation matrix is rank deficient (perfect collinearity between two
    or more features) the inverse does not exist and the true VIF is unbounded.
    In that case every feature is reported as ``inf`` together with
    ``corr_matrix_singular = True``, rather than returning a misleading small
    number from a pseudo-inverse.
    """
    cols = columns or NUMERIC_FEATURES
    corr = frame[cols].corr(numeric_only=True).to_numpy()
    singular = bool(np.linalg.matrix_rank(corr) < corr.shape[0])
    if singular:
        values = np.full(len(cols), np.inf)
    else:
        try:
            values = np.diag(np.linalg.inv(corr))
        except np.linalg.LinAlgError:  # pragma: no cover - rank check above
            values = np.full(len(cols), np.inf)
            singular = True
    return pd.DataFrame(
        {
            "feature": cols,
            "vif": values,
            "corr_matrix_singular": singular,
        }
    ).sort_values("vif", ascending=False, ignore_index=True)


def condition_number(frame: pd.DataFrame, columns: list[str] | None = None) -> float:
    """Condition number of the (standardised) design matrix.

    Values above ~30 indicate strong linear dependence among columns.
    """
    cols = columns or NUMERIC_FEATURES
    values = frame[cols].to_numpy(dtype=float)
    values = np.nan_to_num(values, nan=np.nanmean(values, axis=0))
    values = (values - values.mean(axis=0)) / values.std(axis=0)
    return float(np.linalg.cond(values, p=2))


# --------------------------------------------------------------------------- #
# Coefficients
# --------------------------------------------------------------------------- #
def _unwrap_estimator(model: Pipeline):
    """Return the fitted regressor, looking through TransformedTargetRegressor."""
    estimator = model.named_steps["model"]
    return getattr(estimator, "regressor_", estimator)


def coefficient_frame(model: Pipeline) -> pd.DataFrame:
    """Coefficients in engineering units, aligned with the preprocessing output.

    For Lasso the coefficients are on the *standardised* target scale, so they are
    comparable in sign and rank with OLS/Ridge but not in absolute USD magnitude.
    The notebook states this explicitly rather than implying identical units.
    """
    preprocessor = model.named_steps["preprocess"]
    names = preprocessor.get_feature_names_out()
    coefs = np.ravel(_unwrap_estimator(model).coef_)
    return (
        pd.DataFrame({"feature": names, "coefficient": coefs})
        .assign(abs_coef=lambda d: d["coefficient"].abs())
        .sort_values("abs_coef", ascending=False, ignore_index=True)
    )


def sparsity_summary(model: Pipeline) -> dict[str, Any]:
    """How many coefficients Lasso drove to exactly zero."""
    coefs = np.ravel(_unwrap_estimator(model).coef_)
    zero = int(np.sum(np.isclose(coefs, 0.0)))
    return {
        "n_coefficients": int(len(coefs)),
        "n_zero": zero,
        "fraction_zero": float(zero / len(coefs)),
    }


# --------------------------------------------------------------------------- #
# Prediction helper
# --------------------------------------------------------------------------- #
class InvalidHousingInput(ValueError):
    """Raised when prediction input is malformed."""


def validate_housing_input(record: dict[str, Any]) -> pd.DataFrame:
    """Validate one raw observation and return it as a one-row DataFrame.

    Checks presence of every feature, numeric type, and finiteness. Missing keys
    are reported individually so the caller knows exactly what to supply.
    """
    if not isinstance(record, dict):
        raise InvalidHousingInput(
            f"expected a dict of feature values, got {type(record).__name__}"
        )
    missing = [c for c in FEATURE_NAMES if c not in record]
    if missing:
        raise InvalidHousingInput(f"missing features: {missing}")
    unexpected = [k for k in record if k not in FEATURE_NAMES]
    if unexpected:
        raise InvalidHousingInput(f"unexpected features: {unexpected}")

    row: dict[str, Any] = {}
    for name in NUMERIC_FEATURES:
        value = record[name]
        if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
            raise InvalidHousingInput(
                f"{name} must be numeric, got {type(value).__name__}"
            )
        if not np.isfinite(float(value)):
            raise InvalidHousingInput(f"{name} must be finite, got {value!r}")
        row[name] = float(value)

    category = record[CATEGORICAL_FEATURES[0]]
    if not isinstance(category, str) or not category.strip():
        raise InvalidHousingInput(
            f"{CATEGORICAL_FEATURES[0]} must be a non-empty string, got {category!r}"
        )
    row[CATEGORICAL_FEATURES[0]] = category.strip()

    return pd.DataFrame([row], columns=FEATURE_NAMES)


def predict_price(model: Pipeline, model_name: str, record: dict[str, Any]) -> dict[str, Any]:
    """Predict the median house value for one raw observation.

    Returns the prediction in USD (the dataset's native unit), together with
    warnings for values outside the observed training ranges. Predictions are
    never clipped: a negative or extreme value is reported honestly and flagged,
    because the linear models can extrapolate badly.
    """
    frame = validate_housing_input(record)
    value = float(model.predict(frame)[0])
    warnings = range_warnings(frame)
    if value < 0:
        warnings.append(
            "predicted value is negative: the model extrapolated beyond its training "
            "range, which linear models do poorly"
        )
    if value > 500_001:
        warnings.append(
            "predicted value exceeds the dataset maximum (500,001 USD); the dataset "
            "is capped, so such predictions are outside the observed support"
        )
    return {
        "predicted_median_house_value_usd": value,
        "model": model_name,
        "warnings": warnings,
        "units": "USD (as recorded in the dataset; not inflation-adjusted)",
    }


_OBSERVED_RANGES: dict[str, tuple[float, float]] = {
    "longitude": (-124.35, -114.31),
    "latitude": (32.54, 41.95),
    "housing_median_age": (1.0, 52.0),
    "total_rooms": (2.0, 39320.0),
    "total_bedrooms": (1.0, 6445.0),
    "population": (3.0, 35682.0),
    "households": (1.0, 6082.0),
    "median_income": (0.5, 15.0),
}


def range_warnings(frame: pd.DataFrame) -> list[str]:
    warnings: list[str] = []
    for name, (low, high) in _OBSERVED_RANGES.items():
        value = float(frame.iloc[0][name])
        if not low <= value <= high:
            warnings.append(f"{name}={value} is outside the observed range [{low}, {high}]")
    return warnings


# --------------------------------------------------------------------------- #
# Artifact export
# --------------------------------------------------------------------------- #
@dataclass
class ExperimentArtifacts:
    """Collects the tables the notebook persists to ``results/``."""

    metadata: dict[str, Any] = field(default_factory=dict)

    def write_json(self, path: Path, payload: dict[str, Any]) -> Path:
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path


def environment_info() -> dict[str, Any]:
    """Record the interpreter and library versions used for the experiment."""
    import platform
    import sys

    import matplotlib
    import seaborn
    import sklearn

    return {
        "python": platform.python_version(),
        "executable": sys.executable,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "matplotlib": matplotlib.__version__,
        "seaborn": seaborn.__version__,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "cv_folds": CV_FOLDS,
        "n_jobs": N_JOBS,
    }
