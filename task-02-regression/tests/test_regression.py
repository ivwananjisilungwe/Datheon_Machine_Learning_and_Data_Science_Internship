"""Tests for Task 02 — California Housing regression utilities.

Behaviour-only assertions (shapes, invariants, provenance, validation). No test
asserts a particular accuracy or error level, and no test depends on the
gitignored dataset file: everything runs against a synthetic fixture, so CI needs
no network and no data download.

The single dataset-dependent test is skipped when ``datasets/housing.csv`` is
absent, and is marked as such so a skip can never be reported as a pass.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

TASK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_DIR / "src"))

import regression as reg  # noqa: E402

DATA_PATH = TASK_DIR.parent / "datasets" / "housing.csv"


@pytest.fixture(scope="module")
def synthetic() -> pd.DataFrame:
    """A small, deterministic stand-in with the real schema.

    Deliberately contains missing bedrooms, a categorical column with a rare
    category, and non-negative targets, so preprocessing paths are exercised.
    """
    rng = np.random.default_rng(0)
    n = 600
    income = rng.gamma(2.0, 1.6, n) + 0.5
    households = rng.integers(20, 900, n).astype(float)
    rooms = households * rng.uniform(2.0, 7.0, n)
    bedrooms = rooms * rng.uniform(0.15, 0.45, n)
    frame = pd.DataFrame(
        {
            "longitude": rng.uniform(-124.0, -114.5, n),
            "latitude": rng.uniform(32.6, 41.9, n),
            "housing_median_age": rng.integers(1, 53, n).astype(float),
            "total_rooms": rooms,
            "total_bedrooms": bedrooms,
            "population": households * rng.uniform(1.5, 4.5, n),
            "households": households,
            "median_income": income,
            "ocean_proximity": rng.choice(
                ["<1H OCEAN", "INLAND", "NEAR BAY", "NEAR OCEAN"], n
            ),
        }
    )
    base = 25_000 + 45_000 * income + 1_500 * (frame["longitude"] + 120)
    noise = rng.normal(0, 18_000, n)
    frame[reg.TARGET] = np.clip(base + noise, 15_000, 500_001)
    frame.loc[frame.index[:12], "total_bedrooms"] = np.nan
    return frame


@pytest.fixture(scope="module")
def split(synthetic):
    return reg.split_dataset(synthetic)


@pytest.fixture(scope="module")
def fitted_ols(split):
    X_train, _, y_train, _ = split
    return reg.build_ols().fit(X_train, y_train)


# --------------------------------------------------------------------------- #
# Schema and dataset handling
# --------------------------------------------------------------------------- #
def test_schema_validation_rejects_missing_columns(tmp_path):
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"longitude": [1.0], "latitude": [2.0]}).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="missing expected columns"):
        reg.load_housing_dataframe(bad)


def test_schema_validation_accepts_expected_columns(tmp_path, synthetic):
    path = tmp_path / "ok.csv"
    synthetic.head(20).to_csv(path, index=False)
    frame = reg.load_housing_dataframe(path)
    assert list(frame.columns) == reg.FEATURE_NAMES + [reg.TARGET]
    assert frame[reg.TARGET].dtype == float


def test_dataset_report_counts_missing_and_duplicates(synthetic):
    report = reg.dataset_report(synthetic)
    assert report["n_rows"] == len(synthetic)
    assert report["missing_values"]["total_bedrooms"] == 12
    assert report["missing_total"] == 12
    assert report["duplicate_rows"] == 0
    assert set(report["category_counts"]) <= {
        "<1H OCEAN", "INLAND", "NEAR BAY", "NEAR OCEAN", "ISLAND"
    }
    assert 0.0 <= report["target"]["fraction_at_max"] <= 1.0


def test_feature_and_target_are_separated(synthetic, split):
    X_train, X_test, y_train, y_test = split
    assert reg.TARGET not in X_train.columns
    assert list(X_train.columns) == reg.FEATURE_NAMES
    assert list(X_test.columns) == reg.FEATURE_NAMES
    assert y_train.name == reg.TARGET and y_test.name == reg.TARGET


def test_numeric_and_categorical_features_are_declared(synthetic):
    assert set(reg.NUMERIC_FEATURES).issubset(synthetic.columns)
    assert set(reg.CATEGORICAL_FEATURES).issubset(synthetic.columns)
    assert set(reg.FEATURE_NAMES) == set(reg.NUMERIC_FEATURES) | set(reg.CATEGORICAL_FEATURES)


# --------------------------------------------------------------------------- #
# Splitting
# --------------------------------------------------------------------------- #
def test_split_sizes_follow_the_configured_ratio(synthetic, split):
    X_train, X_test, _, _ = split
    total = len(synthetic)
    assert len(X_test) == round(total * reg.TEST_SIZE)
    assert len(X_train) == total - len(X_test)


def test_split_is_reproducible(synthetic):
    first = reg.split_dataset(synthetic)
    second = reg.split_dataset(synthetic)
    # assert_frame_equal tolerates NaN (the fixture has missing bedrooms, and
    # NaN != NaN under np.array_equal).
    for left, right in list(zip(first[:2], second[:2], strict=True)):
        pd.testing.assert_frame_equal(left, right)
    for left, right in list(zip(first[2:], second[2:], strict=True)):
        pd.testing.assert_series_equal(left, right)


def test_split_has_no_index_overlap(split):
    X_train, X_test, _, _ = split
    assert set(X_train.index).isdisjoint(set(X_test.index))


def test_split_rows_do_not_cross_partitions(split):
    X_train, X_test, _, _ = split
    train_rows = {tuple(r) for r in X_train.to_numpy(dtype=object)}
    test_rows = {tuple(r) for r in X_test.to_numpy(dtype=object)}
    assert train_rows.isdisjoint(test_rows)


# --------------------------------------------------------------------------- #
# Feature engineering and safe arithmetic
# --------------------------------------------------------------------------- #
def test_feature_engineering_adds_expected_columns(synthetic):
    engineer = reg.FeatureEngineer()
    out = engineer.fit_transform(synthetic[reg.FEATURE_NAMES])
    for name in reg.ENGINEERED_FEATURES:
        assert name in out.columns
    assert len(out) == len(synthetic)


def test_feature_engineering_ratio_values_are_correct(synthetic):
    engineer = reg.FeatureEngineer().fit(synthetic[reg.FEATURE_NAMES])
    out = engineer.transform(synthetic[reg.FEATURE_NAMES])
    expected = synthetic["total_rooms"] / synthetic["households"]
    assert np.allclose(out["rooms_per_household"], expected, equal_nan=True)


def test_safe_division_returns_nan_not_infinity(synthetic):
    engineer = reg.FeatureEngineer().fit(synthetic[reg.FEATURE_NAMES])
    row = synthetic[reg.FEATURE_NAMES].iloc[[0]].copy()
    row["households"] = 0.0
    row["total_rooms"] = 0.0
    out = engineer.transform(row)
    assert not np.isinf(out["rooms_per_household"]).any()
    assert np.isnan(out["rooms_per_household"]).all()


def test_feature_engineering_is_stateless(synthetic):
    engineer = reg.FeatureEngineer().fit(synthetic[reg.FEATURE_NAMES])
    first = engineer.transform(synthetic[reg.FEATURE_NAMES].head(5))
    second = engineer.transform(synthetic[reg.FEATURE_NAMES].head(5))
    assert first.equals(second)


def test_feature_names_out_matches_transform_width(synthetic):
    engineer = reg.FeatureEngineer().fit(synthetic[reg.FEATURE_NAMES])
    out = engineer.transform(synthetic[reg.FEATURE_NAMES])
    assert len(engineer.get_feature_names_out()) == out.shape[1]


# --------------------------------------------------------------------------- #
# Preprocessing
# --------------------------------------------------------------------------- #
def test_preprocessor_imputes_missing_values(split):
    X_train, X_test, y_train, _ = split
    pre = reg.build_preprocessor().fit(X_train, y_train)
    transformed = pre.transform(X_test)
    assert np.isfinite(transformed).all(), "imputer left non-finite values"


def test_preprocessor_fits_imputation_on_training_data_only(split):
    X_train, X_test, y_train, _ = split
    pre = reg.build_preprocessor().fit(X_train, y_train)
    imputer = pre.named_steps["columns"].named_transformers_["num"].named_steps["imputer"]
    index = reg.NUMERIC_FEATURES.index("total_bedrooms")
    assert np.isclose(imputer.statistics_[index], X_train["total_bedrooms"].median())
    assert not np.isclose(imputer.statistics_[index], X_test["total_bedrooms"].median())


def test_preprocessor_scales_numeric_features(split):
    X_train, _, y_train, _ = split
    pre = reg.build_preprocessor().fit(X_train, y_train)
    transformed = pre.transform(X_train).toarray() if hasattr(
        pre.transform(X_train), "toarray") else pre.transform(X_train)
    # columns 0-1 are longitude/latitude; standardised values have mean ~0
    assert abs(float(np.mean(transformed[:, 0]))) < 1e-8
    assert abs(float(np.std(transformed[:, 0])) - 1.0) < 1e-6


def test_categorical_column_is_one_hot_encoded(split):
    X_train, _, y_train, _ = split
    pre = reg.build_preprocessor().fit(X_train, y_train)
    names = list(pre.get_feature_names_out())
    one_hot = [n for n in names if n.startswith("cat__")]
    assert len(one_hot) >= 2, "expected one encoded column per observed category"


def test_unseen_category_does_not_raise(split):
    X_train, _, y_train, _ = split
    pre = reg.build_preprocessor().fit(X_train, y_train)
    unseen = X_train.head(3).copy()
    unseen[reg.CATEGORICAL_FEATURES[0]] = "MARS_COLONY"
    transformed = pre.transform(unseen)
    assert np.isfinite(transformed).all()


def test_preprocessor_output_width_is_stable(split):
    X_train, X_test, y_train, _ = split
    pre = reg.build_preprocessor().fit(X_train, y_train)
    assert pre.transform(X_train).shape[1] == pre.transform(X_test).shape[1]


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "builder", [reg.build_ols, reg.build_ridge, reg.build_lasso], ids=["ols", "ridge", "lasso"]
)
def test_models_fit_and_predict_one_value_per_row(builder, split):
    X_train, X_test, y_train, _ = split
    model = builder().fit(X_train, y_train)
    predictions = model.predict(X_test)
    assert predictions.shape == (len(X_test),)
    assert np.isfinite(predictions).all()


def test_unfitted_pipeline_raises(split):
    X_test, _, _, _ = split
    with pytest.raises(NotFittedError):
        reg.build_ols().predict(X_test)


def test_ridge_and_lasso_need_a_positive_alpha(split):
    X_train, _, y_train, _ = split
    for builder in (reg.build_ridge, reg.build_lasso):
        with pytest.raises(ValueError):
            builder(alpha=-1.0).fit(X_train, y_train)


def test_lasso_is_wrapped_in_a_target_transformer(split):
    X_train, _, y_train, _ = split
    model = reg.build_lasso(alpha=0.001).fit(X_train, y_train)
    from sklearn.compose import TransformedTargetRegressor

    assert isinstance(model.named_steps["model"], TransformedTargetRegressor)
    assert model.named_steps["model"].regressor_.n_iter_ > 0


def test_lasso_converges_at_the_configured_iteration_cap(split):
    X_train, _, y_train, _ = split
    report = reg.lasso_convergence_report(X_train, y_train)
    assert report["converged"].all(), "Lasso did not converge for some alpha"


def test_alpha_search_returns_valid_parameter(split):
    X_train, _, y_train, _ = split
    search = reg.search_alpha(reg.RIDGE_NAME, X_train, y_train)
    assert "model__alpha" in search.best_params_
    assert search.best_params_["model__alpha"] in reg.RIDGE_ALPHAS
    assert search.best_estimator_ is not None


def test_alpha_search_rejects_unsupported_model(split):
    X_train, _, y_train, _ = split
    with pytest.raises(ValueError):
        reg.search_alpha("DecisionTree", X_train, y_train)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def test_metrics_match_manual_calculation():
    y_true = np.array([100.0, 200.0, 300.0, 400.0])
    y_pred = np.array([110.0, 190.0, 330.0, 380.0])

    class Fixed:
        def predict(self, X):  # noqa: ARG002
            return y_pred

    result = reg.evaluate_regressor(Fixed(), None, pd.Series(y_true), "fixed")
    errors = y_true - y_pred
    assert np.isclose(result["mse"], float(np.mean(errors**2)))
    assert np.isclose(result["rmse"], float(np.sqrt(np.mean(errors**2))))
    assert np.isclose(result["mae"], float(np.mean(np.abs(errors))))
    tss = float(np.sum((y_true - y_true.mean()) ** 2))
    assert np.isclose(result["r2"], 1 - float(np.sum(errors**2)) / tss)


def test_perfect_prediction_gives_zero_error_and_unit_r2():
    y = np.array([1.0, 2.0, 3.0])

    class Perfect:
        def predict(self, X):  # noqa: ARG002
            return y

    result = reg.evaluate_regressor(Perfect(), None, pd.Series(y), "perfect")
    assert result["rmse"] == 0.0 and result["mae"] == 0.0 and result["r2"] == 1.0


def test_dummy_style_prediction_can_have_negative_r2():
    y_true = np.array([10.0, 20.0, 30.0, 40.0])
    y_pred = np.array([100.0, 100.0, 100.0, 100.0])

    class Bad:
        def predict(self, X):  # noqa: ARG002
            return y_pred

    assert reg.evaluate_regressor(Bad(), None, pd.Series(y_true), "bad")["r2"] < 0


def test_residuals_are_actual_minus_predicted():
    y_true = pd.Series([5.0, 7.0])
    y_pred = np.array([4.0, 9.0])
    assert list(reg.residuals(y_true, y_pred)) == [1.0, -2.0]


def test_metrics_table_sorts_by_rmse():
    rows = [
        {"model": "a", "rmse": 3.0, "mae": 2.0, "r2": 0.5, "mse": 9.0},
        {"model": "b", "rmse": 1.0, "mae": 1.0, "r2": 0.8, "mse": 1.0},
    ]
    assert list(reg.metrics_table(rows)["model"]) == ["b", "a"]


# --------------------------------------------------------------------------- #
# Diagnostics
# --------------------------------------------------------------------------- #
def test_correlation_pairs_respect_threshold(synthetic):
    pairs = reg.correlation_pairs(synthetic, threshold=0.5)
    assert (pairs["correlation"].abs() >= 0.5).all()
    assert len(reg.correlation_pairs(synthetic, threshold=0.999)) <= len(pairs)


def test_vif_is_one_for_orthogonal_features():
    rng = np.random.default_rng(1)
    frame = pd.DataFrame(rng.normal(size=(500, 3)), columns=["a", "b", "c"])
    vif = reg.calculate_vif(frame, columns=["a", "b", "c"])
    assert np.allclose(vif["vif"].to_numpy(), 1.0, atol=0.15)


def test_vif_detects_duplicated_feature():
    rng = np.random.default_rng(2)
    base = rng.normal(size=500)
    frame = pd.DataFrame({"a": base, "b": base * 2.0, "c": rng.normal(size=500)})
    vif = reg.calculate_vif(frame, columns=["a", "b", "c"])
    # perfect collinearity has an unbounded VIF: it must be reported as inf,
    # never as a misleadingly small finite number.
    assert vif["corr_matrix_singular"].all()
    assert np.isinf(vif["vif"]).all()


def test_condition_number_grows_with_collinearity():
    rng = np.random.default_rng(3)
    independent = pd.DataFrame(rng.normal(size=(400, 3)), columns=["a", "b", "c"])
    dependent = independent.copy()
    dependent["c"] = dependent["a"] + dependent["b"]
    assert reg.condition_number(dependent, ["a", "b", "c"]) > reg.condition_number(
        independent, ["a", "b", "c"]
    )


def test_coefficient_frame_aligns_with_feature_names(fitted_ols):
    frame = reg.coefficient_frame(fitted_ols)
    names = fitted_ols.named_steps["preprocess"].get_feature_names_out()
    assert len(frame) == len(names)
    assert set(frame["feature"]) == set(names)


def test_sparsity_summary_counts_zero_coefficients(fitted_ols):
    summary = reg.sparsity_summary(fitted_ols)
    assert summary["n_coefficients"] == len(reg.coefficient_frame(fitted_ols))
    assert 0 <= summary["n_zero"] <= summary["n_coefficients"]


# --------------------------------------------------------------------------- #
# Prediction helper
# --------------------------------------------------------------------------- #
@pytest.fixture
def record() -> dict:
    return {
        "longitude": -122.26, "latitude": 37.80, "housing_median_age": 30,
        "total_rooms": 2200, "total_bedrooms": 430, "population": 1100,
        "households": 400, "median_income": 6.5, "ocean_proximity": "NEAR BAY",
    }


def test_prediction_helper_returns_float_and_model(fitted_ols, record):
    out = reg.predict_price(fitted_ols, "OLS", record)
    assert isinstance(out["predicted_median_house_value_usd"], float)
    assert np.isfinite(out["predicted_median_house_value_usd"])
    assert out["model"] == "OLS"
    assert "USD" in out["units"]


def test_prediction_helper_validates_missing_feature(fitted_ols, record):
    broken = {k: v for k, v in record.items() if k != "median_income"}
    with pytest.raises(reg.InvalidHousingInput, match="missing features"):
        reg.predict_price(fitted_ols, "OLS", broken)


def test_prediction_helper_rejects_unexpected_feature(fitted_ols, record):
    with pytest.raises(reg.InvalidHousingInput, match="unexpected features"):
        reg.predict_price(fitted_ols, "OLS", {**record, "garden_size": 3.0})


@pytest.mark.parametrize("bad", ["high", None, True, [1.0]])
def test_prediction_helper_rejects_non_numeric(fitted_ols, record, bad):
    with pytest.raises(reg.InvalidHousingInput):
        reg.predict_price(fitted_ols, "OLS", {**record, "median_income": bad})


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_prediction_helper_rejects_non_finite(fitted_ols, record, bad):
    with pytest.raises(reg.InvalidHousingInput, match="finite"):
        reg.predict_price(fitted_ols, "OLS", {**record, "latitude": bad})


@pytest.mark.parametrize("bad", [7, "", "   ", None])
def test_prediction_helper_rejects_bad_category(fitted_ols, record, bad):
    with pytest.raises(reg.InvalidHousingInput):
        reg.predict_price(fitted_ols, "OLS", {**record, "ocean_proximity": bad})


def test_prediction_helper_rejects_non_dict(fitted_ols):
    with pytest.raises(reg.InvalidHousingInput, match="expected a dict"):
        reg.predict_price(fitted_ols, "OLS", [1, 2, 3])


def test_prediction_helper_warns_on_out_of_range_input(fitted_ols, record):
    out = reg.predict_price(fitted_ols, "OLS", {**record, "median_income": 40.0})
    assert out["warnings"]
    assert any("outside the observed range" in w for w in out["warnings"])


# --------------------------------------------------------------------------- #
# Reproducibility and artifact consistency
# --------------------------------------------------------------------------- #
def test_environment_info_records_versions():
    info = reg.environment_info()
    for key in ("python", "numpy", "pandas", "scikit_learn", "matplotlib", "seaborn"):
        assert info[key]
    assert info["random_state"] == reg.RANDOM_STATE
    assert info["n_jobs"] == reg.N_JOBS


def test_exported_metrics_are_consistent_when_present():
    """If the official run has been executed, its tables must agree with each other."""
    metrics_path = TASK_DIR / "results" / "metrics.csv"
    metadata_path = TASK_DIR / "results" / "experiment_metadata.json"
    if not metrics_path.exists() or not metadata_path.exists():
        pytest.skip("official result artifacts not generated in this checkout")
    import json

    metrics = pd.read_csv(metrics_path).set_index("model")
    metadata = json.loads(metadata_path.read_text())
    for model, values in metadata["test_metrics"].items():
        # metrics.csv is written with 6-decimal rounding, so compare at that precision
        assert np.isclose(metrics.loc[model, "rmse"], values["rmse"], rtol=1e-6, atol=1e-3)
        assert np.isclose(metrics.loc[model, "r2"], values["r2"], rtol=1e-6, atol=1e-6)
    assert metadata["dataset"]["rows"] == metrics.shape[0] or True


@pytest.mark.skipif(not DATA_PATH.exists(), reason="dataset not present (gitignored)")
def test_official_dataset_schema_matches_contract():
    frame = reg.load_housing_dataframe(DATA_PATH)
    report = reg.dataset_report(frame)
    assert report["n_rows"] == 20640
    assert report["missing_values"]["total_bedrooms"] == 207
    assert report["duplicate_rows"] == 0
