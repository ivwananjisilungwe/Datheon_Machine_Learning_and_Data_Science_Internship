"""Tests for Task 03 — Telco churn utilities.

Behaviour-only assertions on a synthetic fixture with the real schema, so CI
needs neither the dataset file nor XGBoost.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

TASK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_DIR / "src"))

import churn as c  # noqa: E402

DATA_PATH = TASK_DIR.parent / "datasets" / "Telco-Customer-Churn.csv"


@pytest.fixture(scope="module")
def synthetic() -> pd.DataFrame:
    """Synthetic customer records with the real column schema (clearly synthetic)."""
    rng = np.random.default_rng(0)
    n = 400
    tenure = rng.integers(0, 72, n).astype(float)
    monthly = rng.uniform(20, 120, n)
    churn = (rng.random(n) < 1 / (1 + np.exp(-(1.2 - 0.05 * tenure + 0.01 * monthly)))).astype(int)
    frame = pd.DataFrame({
        "customerID": [f"C{i:05d}" for i in range(n)],
        "gender": rng.choice(["Male", "Female"], n),
        "SeniorCitizen": rng.integers(0, 2, n),
        "Partner": rng.choice(["Yes", "No"], n),
        "Dependents": rng.choice(["Yes", "No"], n),
        "tenure": tenure,
        "PhoneService": rng.choice(["Yes", "No"], n),
        "MultipleLines": rng.choice(["Yes", "No", "No phone service"], n),
        "InternetService": rng.choice(["DSL", "Fiber optic", "No"], n),
        "OnlineSecurity": rng.choice(["Yes", "No", "No internet service"], n),
        "OnlineBackup": rng.choice(["Yes", "No", "No internet service"], n),
        "DeviceProtection": rng.choice(["Yes", "No", "No internet service"], n),
        "TechSupport": rng.choice(["Yes", "No", "No internet service"], n),
        "StreamingTV": rng.choice(["Yes", "No", "No internet service"], n),
        "StreamingMovies": rng.choice(["Yes", "No", "No internet service"], n),
        "Contract": rng.choice(["Month-to-month", "One year", "Two year"], n),
        "PaperlessBilling": rng.choice(["Yes", "No"], n),
        "PaymentMethod": rng.choice(
            ["Electronic check", "Mailed check", "Bank transfer (automatic)",
             "Credit card (automatic)"], n),
        "MonthlyCharges": monthly,
        # TotalCharges as text with blanks, exactly like the real file
        "TotalCharges": [f"{t * m:.2f}" if rng.random() > 0.02 else " "
                         for t, m in zip(tenure, monthly, strict=True)],
        "Churn": np.where(churn == 1, "Yes", "No"),
    })
    return frame


@pytest.fixture(scope="module")
def prepared(synthetic):
    return c.load_churn_dataframe.__wrapped__(synthetic) if hasattr(
        c.load_churn_dataframe, "__wrapped__") else _prepare(synthetic)


def _prepare(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply the same repair load_churn_dataframe does, without a file."""
    out = frame.copy()
    out["TotalCharges"] = pd.to_numeric(out["TotalCharges"], errors="coerce")
    out[c.TARGET] = (out[c.TARGET].astype(str).str.strip().str.lower() == "yes").astype(int)
    return out


@pytest.fixture(scope="module")
def split(prepared):
    return c.split_dataset(prepared)


# --------------------------------------------------------------------------- #
# Data handling
# --------------------------------------------------------------------------- #
def test_total_charges_is_coerced_to_numeric(synthetic):
    prepared = _prepare(synthetic)
    assert pd.api.types.is_numeric_dtype(prepared["TotalCharges"])
    blanks = (synthetic["TotalCharges"].str.strip() == "").sum()
    assert prepared["TotalCharges"].isna().sum() == blanks


def test_target_is_binary(prepared):
    assert set(prepared[c.TARGET].unique()) == {0, 1}
    assert prepared[c.TARGET].dtype.kind in "iu"


def test_dataset_report_captures_imbalance(prepared):
    report = c.dataset_report(prepared)
    assert report["n_rows"] == len(prepared)
    assert 0 < report["churn_rate"] < 1
    negatives = int((prepared[c.TARGET] == 0).sum())
    positives = int((prepared[c.TARGET] == 1).sum())
    # the ratio is defined as negatives / positives, and is < 1 whenever churners
    # outnumber non-churners - the synthetic fixture happens to be such a case,
    # so assert the definition rather than an arbitrary ">= 1" belief.
    assert report["imbalance_ratio"] == pytest.approx(negatives / max(positives, 1))
    assert set(report["class_counts"]) == {"0", "1"}


def test_schema_validation_rejects_missing_columns(tmp_path):
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"customerID": ["x"], "Churn": ["Yes"]}).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="missing expected columns"):
        c.load_churn_dataframe(bad)


def test_load_from_file_roundtrip(tmp_path, synthetic):
    path = tmp_path / "telco.csv"
    synthetic.to_csv(path, index=False)
    frame = c.load_churn_dataframe(path)
    assert len(frame) == len(synthetic)
    assert frame[c.TARGET].isin([0, 1]).all()
    assert set(frame[c.TARGET].unique()) == {0, 1}


# --------------------------------------------------------------------------- #
# Splitting
# --------------------------------------------------------------------------- #
def test_split_is_stratified_and_sized(split):
    X_train, X_test, y_train, y_test = split
    total = len(X_train) + len(X_test)
    assert len(X_test) == round(total * c.TEST_SIZE)
    assert set(y_train.unique()) == {0, 1}
    assert abs(y_test.mean() - y_train.mean()) < 0.05


def test_split_is_reproducible(prepared):
    first = c.split_dataset(prepared)
    second = c.split_dataset(prepared)
    # assert_frame_equal tolerates NaN (TotalCharges has blanks; NaN != NaN
    # under np.array_equal).
    pd.testing.assert_frame_equal(first[0], second[0])
    pd.testing.assert_frame_equal(first[1], second[1])
    pd.testing.assert_series_equal(first[2], second[2])
    pd.testing.assert_series_equal(first[3], second[3])


def test_split_has_no_index_overlap(split):
    assert set(split[0].index).isdisjoint(set(split[1].index))


def test_features_exclude_target_and_id(split):
    X_train = split[0]
    assert c.TARGET not in X_train.columns
    assert c.ID_COLUMN not in X_train.columns
    assert list(X_train.columns) == c.FEATURE_NAMES


# --------------------------------------------------------------------------- #
# Preprocessing and pipelines
# --------------------------------------------------------------------------- #
def test_preprocessor_encodes_categoricals(split):
    X_train, X_test, y_train, _ = split
    pre = c.build_preprocessor().fit(X_train, y_train)
    out = pre.transform(X_test)
    assert np.isfinite(out).all()
    names = list(pre.get_feature_names_out())
    assert any(n.startswith("cat__") for n in names)
    assert any(n.startswith("num__") for n in names)


def test_imputer_fits_training_data_only(split):
    X_train, X_test, y_train, _ = split
    pre = c.build_preprocessor().fit(X_train, y_train)
    imputer = pre.named_transformers_["num"].named_steps["imputer"]
    idx = c.NUMERIC_FEATURES.index("TotalCharges")
    assert np.isclose(imputer.statistics_[idx], X_train["TotalCharges"].median())
    assert not np.isclose(imputer.statistics_[idx], X_test["TotalCharges"].median())


def test_unseen_category_does_not_raise(split):
    X_train, _, y_train, _ = split
    pre = c.build_preprocessor().fit(X_train, y_train)
    unseen = X_train.head(3).copy()
    unseen["Contract"] = "Lifetime deal"
    assert np.isfinite(pre.transform(unseen)).all()


def test_pipeline_without_sampler_is_plain_pipeline(split):
    pipe = c.build_random_forest()
    from sklearn.pipeline import Pipeline

    assert isinstance(pipe, Pipeline)
    assert [name for name, _ in pipe.steps] == ["preprocess", "model"]


def test_pipeline_with_smote_uses_imblearn(split):
    pipe = c.build_random_forest(sampler=c.build_smote())
    from imblearn.pipeline import Pipeline as ImbPipeline

    assert isinstance(pipe, ImbPipeline)
    assert [name for name, _ in pipe.steps] == ["preprocess", "sampler", "model"]


def test_smote_is_applied_inside_training_folds_only(split):
    """The sampler must sit after preprocess in the pipeline, never before a split."""
    pipe = c.build_random_forest(sampler=c.build_smote())
    step_names = [name for name, _ in pipe.steps]
    assert step_names.index("sampler") > step_names.index("preprocess")
    # fitting on training data must not change the test data
    X_train, X_test, y_train, _ = split
    before = X_test.copy(deep=True)
    pipe.fit(X_train, y_train)
    pd.testing.assert_frame_equal(X_test, before)


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
def test_random_forest_fits_and_predicts_probabilities(split):
    X_train, X_test, y_train, _ = split
    model = c.build_random_forest(n_estimators=25).fit(X_train, y_train)
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)
    assert pred.shape == (len(X_test),)
    assert set(np.unique(pred)).issubset({0, 1})
    assert proba.shape == (len(X_test), 2)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_random_forest_uses_class_weighting():
    forest = c.build_random_forest().named_steps["model"]
    assert forest.class_weight == "balanced"


@pytest.mark.skipif(not c.xgboost_available(), reason="xgboost not available in this interpreter")
def test_xgboost_fits_and_predicts(split):
    X_train, X_test, y_train, _ = split
    model = c.build_xgboost(n_estimators=30).fit(X_train, y_train)
    proba = model.predict_proba(X_test)
    assert proba.shape == (len(X_test), 2)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_xgboost_scale_pos_weight_is_exposed():
    if not c.xgboost_available():
        pytest.skip("xgboost not available")
    model = c.build_xgboost(scale_pos_weight=2.0)
    assert model.named_steps["model"].get_params()["scale_pos_weight"] == 2.0


def test_tuning_search_is_training_only(split):
    X_train, _, y_train, _ = split
    search = c.tune_hyperparameters(c.RF_NAME, X_train, y_train, n_jobs=1)
    assert search.best_estimator_ is not None
    assert "model__max_depth" in search.best_params_


def test_tuning_rejects_unknown_model(split):
    X_train, _, y_train, _ = split
    with pytest.raises(ValueError):
        c.tune_hyperparameters("NaiveBayes", X_train, y_train)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def test_metrics_are_computed_correctly(split):
    X_train, X_test, y_train, _ = split
    model = c.build_random_forest(n_estimators=25).fit(X_train, y_train)
    result = c.evaluate_classifier(model, X_test, split[3], "rf")
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"):
        assert 0.0 <= result[key] <= 1.0
    matrix = np.asarray(result["confusion_matrix"])
    assert matrix.sum() == len(X_test)
    assert set(result["per_class"]) == {"no churn", "churn"}
    assert len(result["roc_points"]["fpr"]) == len(result["roc_points"]["tpr"])


def test_target_threshold_check_is_honest(split):
    X_train, X_test, y_train, y_test = split
    model = c.build_random_forest(n_estimators=25).fit(X_train, y_train)
    result = c.evaluate_classifier(model, X_test, y_test, "rf")
    assert c.meets_target(result) == (result["roc_auc"] >= 0.80)


def test_metrics_table_sorts_by_roc_auc(split):
    X_train, X_test, y_train, y_test = split
    model = c.build_random_forest(n_estimators=25).fit(X_train, y_train)
    a = c.evaluate_classifier(model, X_test, y_test, "a")
    b = {**a, "model": "b", "roc_auc": a["roc_auc"] + 0.01}
    table = c.metrics_table([a, b])
    assert list(table["model"]) == ["b", "a"]


def test_cross_validation_returns_mean_and_std(split):
    X_train, _, y_train, _ = split
    summary = c.cross_validate_model(
        c.build_random_forest(n_estimators=25), X_train, y_train, n_jobs=1)
    assert 0.0 <= summary["cv_roc_auc_mean"] <= 1.0
    assert summary["cv_roc_auc_std"] >= 0.0


def test_feature_importance_has_ten_rows(split):
    X_train, _, y_train, _ = split
    model = c.build_random_forest(n_estimators=25).fit(X_train, y_train)
    frame = c.feature_importance_frame(model, top_n=10)
    assert len(frame) == 10
    assert frame["importance"].is_monotonic_decreasing
    assert frame.iloc[0]["importance"] >= 0


# --------------------------------------------------------------------------- #
# Prediction helper
# --------------------------------------------------------------------------- #
@pytest.fixture
def record(split):
    row = split[1].iloc[0]
    return {k: (float(row[k]) if k in c.NUMERIC_FEATURES else str(row[k]))
            for k in c.FEATURE_NAMES}


def test_predict_churn_returns_probability(split, record):
    X_train, _, y_train, _ = split
    model = c.build_random_forest(n_estimators=25).fit(X_train, y_train)
    out = c.predict_churn(model, "rf", record)
    assert 0.0 <= out["churn_probability"] <= 1.0
    assert out["predicted_label"] in (0, 1)
    assert out["probability_is_calibrated"] is False


def test_predict_churn_rejects_missing_feature(split, record):
    X_train, _, y_train, _ = split
    model = c.build_random_forest(n_estimators=25).fit(X_train, y_train)
    broken = {k: v for k, v in record.items() if k != "tenure"}
    with pytest.raises(c.InvalidCustomerInput, match="missing features"):
        c.predict_churn(model, "rf", broken)


@pytest.mark.parametrize("bad", ["abc", None, float("nan"), -5])
def test_predict_churn_rejects_invalid_numeric(split, record, bad):
    X_train, _, y_train, _ = split
    model = c.build_random_forest(n_estimators=25).fit(X_train, y_train)
    with pytest.raises(c.InvalidCustomerInput):
        c.predict_churn(model, "rf", {**record, "MonthlyCharges": bad})


def test_predict_churn_rejects_bad_category(split, record):
    X_train, _, y_train, _ = split
    model = c.build_random_forest(n_estimators=25).fit(X_train, y_train)
    with pytest.raises(c.InvalidCustomerInput):
        c.predict_churn(model, "rf", {**record, "Contract": 7})


# --------------------------------------------------------------------------- #
# Reproducibility and artifacts
# --------------------------------------------------------------------------- #
def test_environment_info_records_versions():
    info = c.environment_info()
    for key in ("python", "numpy", "pandas", "scikit_learn"):
        assert info[key]
    assert info["random_state"] == c.RANDOM_STATE


def test_exported_metrics_match_metadata_when_present():
    metrics_path = TASK_DIR / "results" / "metrics.csv"
    metadata_path = TASK_DIR / "results" / "experiment_metadata.json"
    if not metrics_path.exists() or not metadata_path.exists():
        pytest.skip("official result artifacts not generated in this checkout")
    import json

    metrics = pd.read_csv(metrics_path).set_index("model")
    metadata = json.loads(metadata_path.read_text())
    for model, values in metadata["test_metrics"].items():
        assert np.isclose(metrics.loc[model, "roc_auc"], values["roc_auc"], atol=1e-6)
        assert np.isclose(metrics.loc[model, "f1"], values["f1"], atol=1e-6)


@pytest.mark.skipif(not DATA_PATH.exists(), reason="dataset not present (gitignored)")
def test_official_dataset_schema():
    frame = c.load_churn_dataframe(DATA_PATH)
    report = c.dataset_report(frame)
    assert report["n_rows"] == 7043
    assert report["missing_values"]["TotalCharges"] == report["total_charges_coerced_nan"]
    assert 0.2 < report["churn_rate"] < 0.3
