# Task 02 — Real Estate Housing Price Prediction

**Status: IMPLEMENTED AND VERIFIED**
**Phase:** DATHEON-MLDS-02
**Notebook:** [`notebooks/housing_prediction.ipynb`](notebooks/housing_prediction.ipynb)

> Coursework for the Datheon ML & Data Science internship. Not evaluated or
> approved by Datheon, and no certification is claimed. Every number below comes
> from actually executing the notebook (2026-12-15).

## Problem statement

Predict `median_house_value` — a **continuous** target in US dollars — for a
California census block group, from eight numeric features plus one categorical
attribute. This is **regression**, not classification: there are no class labels,
and the metrics are error-based (RMSE/MAE/R²) rather than accuracy-based.

## Dataset

| Property | Value |
|---|---|
| Dataset | California Housing (StatLib; Pace & Barry, 1997) |
| Source used | Datheon task starter file `datasets/housing.csv` |
| Rows × columns | **20,640 × 10** (9 features + target) |
| Numeric features | `longitude`, `latitude`, `housing_median_age`, `total_rooms`, `total_bedrooms`, `population`, `households`, `median_income` |
| Categorical feature | `ocean_proximity` (5 categories) |
| Target | `median_house_value`, **raw USD** (14,999 – 500,001) |
| Missing values | **207** in `total_bedrooms` only (1.0%) |
| Duplicate rows | 0 |
| Target cap | **965 rows (4.7%)** exactly at 500,001 USD |
| SHA-256 | `8a3727f4…022a685e` (recorded in `results/experiment_metadata.json`) |
| Redistribution | Dataset is **not** committed; `datasets/*.csv` is gitignored |

**Variant note:** `sklearn.datasets.fetch_california_housing` returns the same
20,640 block groups but with eight features (it drops `ocean_proximity`) and the
target divided by 100,000. The Datheon file is richer, so it is used here and its
schema is validated rather than assumed.

## Experimental approach

- `RANDOM_STATE = 42`, `TEST_SIZE = 0.20`, `N_JOBS = 2`, `CV_FOLDS = 5`.
- Random 80/20 split → **16,512 train / 4,128 test**.
- No stratification (continuous target); the resulting optimism from
  geographically correlated neighbours is documented, not hidden.
- Test set evaluated **once**, at the end.
- Preprocessing fully inside a `Pipeline` (`FeatureEngineer` →
  `ColumnTransformer`: numeric `SimpleImputer(median)` + `StandardScaler`;
  categorical `SimpleImputer(most_frequent)` + `OneHotEncoder(handle_unknown="ignore")`).
- Model selection: 5-fold training-only CV, `neg_root_mean_squared_error`.

## Required algorithms

| Model | Configuration |
|---|---|
| `DummyRegressor(strategy="mean")` | extra reference baseline (not one of the three required) |
| OLS — `LinearRegression` | no penalty |
| Ridge — `Ridge` | `alpha` tuned over 0.001…1000 |
| Lasso — `Lasso` | `alpha` tuned over 0.0001…1 (standardised target) |

## Feature engineering

Five interpretable row-wise features (stateless, so leakage is impossible):

`rooms_per_household`, `bedrooms_ratio`, `population_per_household`,
`income_x_age`, `income_x_rooms`.

Division by a zero denominator yields `NaN` (imputed later), never `inf`.

**Measured effect** (5-fold CV, OLS):

| Feature set | CV RMSE | CV MAE | CV R² |
|---|---:|---:|---:|
| Original (8 numeric + category) | 68,604 | 49,667 | 0.6477 |
| **+ engineered** | **67,675** | **48,674** | **0.6571** |

Improvement: **929 USD RMSE** — real but modest; the ratios largely re-express
information already present.

## Multicollinearity analysis

| Diagnostic | Value |
|---|---|
| Strongest correlated pair | `total_bedrooms` ↔ `households`, r = **0.980** |
| Max VIF (numeric) | **36.3** (`total_bedrooms`), 35.3 (`households`) |
| Condition number (standardised) | **14.2** |

VIF is computed from the inverse correlation matrix with NumPy only (no extra
dependency). When the correlation matrix is singular, VIF is reported as `inf`
with a `corr_matrix_singular` flag rather than a misleading finite number.

Ridge/Lasso stabilise the *fit* under this redundancy; they do not make
coefficients causally interpretable, and no features were dropped for being
correlated.

## Actual results

**Held-out test set (4,128 rows), target in USD:**

| Model | RMSE | MAE | R² |
|---|---:|---:|---:|
| DummyRegressor | 114,486 | 90,607 | −0.0002 |
| **OLS** | **68,845** | 49,459 | **0.6383** |
| Ridge (α=10) | 68,898 | 49,469 | 0.6378 |
| Lasso (α=0.001) | 68,943 | **49,416** | 0.6373 |

**Training-only 5-fold cross-validation:**

| Model | CV RMSE | CV MAE | CV R² |
|---|---:|---:|---:|
| DummyRegressor | 115,617 ± 1,216 | 91,391 | −0.0002 |
| OLS | 67,675 ± 1,467 | 48,674 | 0.6571 |
| Ridge | 67,664 ± 1,457 | 48,652 | 0.6572 |
| **Lasso** | **67,661 ± 1,434** | **48,628** | **0.6572** |

**Interpretation.** All three linear models beat the baseline decisively
(RMSE 114,486 → ~68,900; R² ≈ 0 → 0.64). The spread between OLS, Ridge and Lasso
is **under 0.15% of the RMSE**, and the ranking *reverses* between CV (Lasso best)
and the test set (OLS best). With 16,512 training rows and 18 transformed
features, OLS is not variance-limited, which is precisely when regularisation has
little to fix. **No model can be declared best on this evidence.**

## Selected hyperparameters

| Model | Alpha | CV RMSE at that alpha | Converged |
|---|---:|---:|:--:|
| Ridge | 10.0 | 67,664 | yes |
| Lasso | 0.001 | 67,661 | yes (139 iterations) |

### Lasso convergence — investigated, not hidden

With the raw USD target (~2×10⁵), Lasso reported non-convergence at small alphas
even at `max_iter=50,000`. The duality-gap tolerance scales with the target's
magnitude (≈1.7×10¹⁰), so the stopping test could never be satisfied. The fix is
conditioning, not brute force: Lasso is fitted through
`TransformedTargetRegressor(Lasso, StandardScaler())`, which standardises `y`
internally and maps predictions back to USD. Every alpha then converges
(0–248 iterations; `results/lasso_convergence.csv`).

## Visualizations

| Figure | File |
|---|---|
| Target distribution with cap | `results/target_distribution.png` |
| Feature distributions | `results/feature_distributions.png` |
| Income vs value | `results/income_vs_value.png` |
| Geographical distribution | `results/geographical_distribution.png` |
| Correlation heatmap | `results/correlation_heatmap.png` |
| Feature boxplots | `results/feature_boxplots.png` |
| Actual vs predicted (3 models) | `results/actual_vs_predicted.png` |
| Residual vs predicted | `results/residual_vs_predicted.png` |
| Residual distributions | `results/residual_distributions.png` |
| Model comparison | `results/model_comparison.png` |
| Alpha tuning curves | `results/alpha_tuning.png` |
| Coefficient comparison | `results/coefficient_comparison.png` |

## Reproduce

```bash
conda activate base
cd Datheon_Machine_Learning_and_Data_Science_Internship

# notebook (≈4 minutes on CPU)
jupyter nbconvert --to notebook --execute --inplace \
    task-02-regression/notebooks/housing_prediction.ipynb

# checks
ruff check task-02-regression
python -m pytest task-02-regression/tests -q   # 59 tests
```

Deterministic: `RANDOM_STATE = 42` fixes the split, folds and both searches.

## Conclusions

1. Linear models capture most of the *linear* signal: R² ≈ 0.64.
2. **Regularisation did not improve generalisation measurably** on this data.
3. Feature engineering helps modestly (929 USD CV RMSE).
4. Lasso kept 16 of 18 coefficients non-zero at α=0.001 — almost no selection at
   the CV-optimal penalty.
5. Residuals show clear structure (heteroscedasticity, regression to the mean, a
   band at the 500,001 cap): a linear form is genuinely too simple. Gradient
   boosting or a geographic model would be the honest next step.

## Limitations

- **1990 census data.** Not a valuation service for today's market.
- **Ecological fallacy:** block-group medians, not individual houses.
- **Capped target** at 500,001 USD (4.7% of rows) floors achievable RMSE and
  forces systematic underprediction at the top.
- **Random split is optimistic** given spatial correlation; a geographic holdout
  would be a stricter test and is not used for the primary benchmark.
- **No causal claims:** coefficients remain unstable under VIF ≈ 36.
- **Linear benchmark only**, so residuals are structured by design.

## Learning outcomes

Regression vs classification and why the metric suite changes; imputation
strategy choice; `ColumnTransformer` for mixed dtypes; multicollinearity
diagnostics (correlation, VIF, condition number); OLS/Ridge/Lasso objectives and
how `alpha` moves along the bias–variance trade-off; why negative scoring exists
in scikit-learn; reading residuals honestly; and how target scaling can be a
*convergence* fix rather than a statistical choice.
