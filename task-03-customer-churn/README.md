# Task 03 — Predictive Customer Churn Classifier

**Status: IN PROGRESS** (module + tests complete; notebook execution pending XGBoost availability)
**Phase:** DATHEON-MLDS-03
**Notebook:** [`notebooks/churn_prediction.ipynb`](notebooks/churn_prediction.ipynb)

> Coursework for the Datheon ML & Data Science internship. Not evaluated or
> approved by Datheon. Metrics are reported only from actual execution.

## Problem statement

Given a telecom customer's demographics, services, contract and billing details,
predict whether they will churn. Binary classification with a **26.5% positive
rate**, so accuracy is misleading and ROC-AUC is the primary metric.

## Dataset

| Property | Value |
|---|---|
| Dataset | Telco Customer Churn (IBM sample data), `datasets/Telco-Customer-Churn.csv` |
| Rows × columns | 7,043 × 21 (1 identifier + 19 features + target) |
| Target | `Churn` (Yes/No → 1/0) |
| Known data defect | `TotalCharges` is text with 11 blanks (tenure = 0) |

`TotalCharges` is coerced with `pd.to_numeric(errors="coerce")`; the resulting
`NaN`s are imputed with the **training** median inside the pipeline (dropping
them would bias against brand-new customers).

## Approach

- Stratified 80/20 split, seed 42.
- `ColumnTransformer`: numeric → median impute + scale; categorical →
  most-frequent impute + `OneHotEncoder(handle_unknown="ignore")`.
- **Imbalance:** `class_weight="balanced"` (Random Forest),
  `scale_pos_weight` (XGBoost); SMOTE demonstrated inside an `imblearn`
  pipeline so it can never touch validation/test data.
- Bounded grid search, 5-fold stratified **training-only** CV, scored by ROC-AUC.
- Single held-out evaluation; ROC-AUC target 0.80 treated as a claim to test.

## Required algorithms

| Model | Imbalance control |
|---|---|
| Random Forest | `class_weight="balanced"` |
| XGBoost | `scale_pos_weight` |

## Actual measured results

Pending notebook execution (see below). The notebook writes
`results/metrics.csv` and `results/experiment_metadata.json` itself, so this
README can only be updated from those files.

## Dependency blocker (honest)

Task 3 requires XGBoost, which is **not installed** in the Anaconda base
environment. Installing it into an isolated directory has so far failed because
the wheel download breaks repeatedly on this connection (e.g. 1.6 MB of ~57 MB
received before the connection dropped). Anaconda base has not been modified.
The notebook renders a clearly-labelled "XGBoost unavailable" cell instead of
substituting a different classifier. Once the package is available:

```bash
PYTHONPATH=~/DEVELOPMENT/PROJECTS/DATHEON/.datheon-extras \
  jupyter nbconvert --to notebook --execute --inplace \
  task-03-customer-churn/notebooks/churn_prediction.ipynb
```

## Automated tests

31 tests in `tests/test_churn.py` run against a synthetic fixture with the real
schema (no dataset file and no XGBoost needed): coercion of `TotalCharges`,
binary target, stratified and reproducible splitting, no index overlap, one-hot
encoding, imputer provenance, unseen categories, SMOTE placement inside folds,
model fitting, probability normalisation, metric correctness, ROC-point
consistency, feature importance and prediction-helper validation. XGBoost tests
skip (never pass) when the package is absent.

## Visualizations (planned, from real results)

`class_distribution.png`, `numeric_boxplots_by_churn.png`, `contract_vs_churn.png`,
`confusion_matrices.png`, `roc_curves.png`, `feature_importance.png`.

## Limitations (to be completed after execution)

- Observational 2013-era telecom sample.
- Imbalanced classes: precision/recall trade-offs dominate accuracy.
- Feature importance is not causal, and correlated features share credit.
- Probabilities are uncalibrated; the 0.5 threshold is arbitrary.
