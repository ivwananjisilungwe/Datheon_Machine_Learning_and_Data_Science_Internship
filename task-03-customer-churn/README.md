# Task 03 — Predictive Customer Churn Classifier

**Status: IMPLEMENTED AND VERIFIED**
**Phase:** DATHEON-MLDS-03
**Notebook:** [`notebooks/churn_prediction.ipynb`](notebooks/churn_prediction.ipynb)

> Coursework for the Datheon ML & Data Science internship. Not evaluated or
> approved by Datheon, and no certification is claimed. Every number below comes
> from actually executing the notebook (2026-12-15).

## Problem statement

Given a telecom customer's demographics, subscribed services, contract and billing
details, predict whether they will churn. Binary classification with a **26.5%
positive rate**, so accuracy alone is misleading and **ROC-AUC** is the primary
metric.

## Dataset

| Property | Value |
|---|---|
| Dataset | Telco Customer Churn (IBM sample data), `datasets/Telco-Customer-Churn.csv` |
| Rows × columns | 7,043 × 21 (1 identifier + 19 features + target) |
| Target | `Churn` (Yes/No → 1/0), 26.5% positive |
| Known defect | `TotalCharges` is text with **11 blanks** (tenure = 0), coerced to `NaN` |

Dropping those 11 rows would bias the sample against brand-new customers, so the
`NaN`s are imputed with the **training** median inside the pipeline.

## Approach

- Stratified 80/20 split (seed 42) → 5,634 train / 1,409 test.
- `ColumnTransformer`: numeric → median impute + scale; categorical →
  most-frequent impute + `OneHotEncoder(handle_unknown="ignore")`.
- **Imbalance:** `class_weight="balanced"` (Random Forest) and
  `scale_pos_weight` (XGBoost); SMOTE is demonstrated inside an `imblearn`
  pipeline so it can never touch validation or test rows.
- 5-fold stratified **training-only** CV, scored by ROC-AUC; bounded grids.
- Test set evaluated once.

## Algorithms

| Model | Selected hyperparameters | Imbalance control |
|---|---|---|
| Random Forest | `max_depth=10`, `min_samples_leaf=4` | `class_weight="balanced"` |
| XGBoost | `learning_rate=0.05`, `max_depth=3` | `scale_pos_weight` |

## Actual measured results (1,409 held-out customers)

| Model | ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| **XGBoost** | **0.8426** | **0.6633** | **0.8013** | **0.6577** | 0.5241 | 0.5833 |
| Random Forest | 0.8417 | 0.6551 | 0.7537 | 0.5244 | **0.7754** | **0.6257** |

Training-only 5-fold CV ROC-AUC: Random Forest **0.8457 ± 0.0093**, XGBoost
**0.8445 ± 0.0116**.

Both models clear the internship's **0.80 ROC-AUC target** (0.8426 and 0.8417).
The two are statistically indistinguishable (difference 0.0008, well inside the
fold standard deviation of ~0.01) but they behave differently: XGBoost is more
precise (0.658) while Random Forest catches far more churners (recall 0.775 vs
0.524). For a retention team the choice is a business decision about the cost of
a false alarm versus a missed churner, not a modelling one.

## Visualizations

`results/class_distribution.png`, `numeric_boxplots_by_churn.png`,
`contract_vs_churn.png`, `confusion_matrices.png`, `roc_curves.png`,
`feature_importance.png`; tables in `results/metrics.csv`,
`cv_results_*.csv`, `feature_importance_*.csv`, `experiment_metadata.json`.

## Findings

1. Both ensembles clearly beat the 26.5% base rate (ROC-AUC ≈ 0.84).
2. Tenure, contract type and charges dominate feature importance, matching the
   EDA (month-to-month customers churn most, short tenure churns most).
3. The models trade precision for recall differently, which matters more than a
   0.0008 AUC difference.
4. Class weighting yielded good minority detection without resampling the data.

## Limitations

- Observational telecom sample (2013-era); relationships may not transfer.
- Imbalanced target: precision/recall trade-offs matter more than accuracy.
- Feature importance is not causal; correlated features share credit arbitrarily.
- Probabilities are not calibrated; the 0.5 threshold is arbitrary and should be
  chosen from a cost model.
- XGBoost was installed into an isolated directory (`~/DEVELOPMENT/PROJECTS/DATHEON/.datheon-extras`)
  because the network repeatedly failed on the full wheel download; Anaconda base
  was not modified. Run with `PYTHONPATH` pointing at that directory.

## Reproduce

```bash
conda activate base
cd Datheon_Machine_Learning_and_Data_Science_Internship
PYTHONPATH=~/DEVELOPMENT/PROJECTS/DATHEON/.datheon-extras \
  jupyter nbconvert --to notebook --execute --inplace \
  task-03-customer-churn/notebooks/churn_prediction.ipynb

ruff check task-03-customer-churn
PYTHONPATH=~/DEVELOPMENT/PROJECTS/DATHEON/.datheon-extras \
  python -m pytest task-03-customer-churn/tests -q     # 36 tests
```

Deterministic: `RANDOM_STATE = 42`.

## Learning outcomes

Coercing a text-typed numeric column and counting what is lost; stratified
splitting for imbalanced classes; pipeline-encapsulated encoding; class weighting
versus SMOTE and why resampling belongs inside folds; bagging (variance reduction)
versus boosting (bias reduction); reading ROC-AUC, PR-AUC and a confusion matrix
for an imbalanced problem; and interpreting feature importance honestly.
