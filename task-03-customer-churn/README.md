# Task 03 — Predictive Customer Churn Classifier

**Status: NOT STARTED**
**Phase:** DATHEON-MLDS-03
**Deliverable:** Jupyter notebook containing evaluation metrics and
feature importance analysis.

## Objective

Predict telecom customer churn from subscription records, handling the
severe class imbalance, with Random Forest and XGBoost ensemble
classifiers evaluated by ROC-AUC and cross-validation.

## Dataset

Telco Customer Churn — see `../../datasets/README.md` for sources.
Default: `Telco-Customer-Churn.csv` (7,043 rows; target `Churn`).

## Requirements checklist

- [ ] TotalCharges converted to numeric; missing values handled.
- [ ] Categorical variables encoded with OneHotEncoder (Pipeline,
      fitted on training data only).
- [ ] Class imbalance addressed with SMOTE or class weighting —
      applied only within training data / training folds.
- [ ] Random Forest classifier trained and evaluated.
- [ ] XGBoost classifier trained and evaluated.
- [ ] Cross-validation performed on training data.
- [ ] ROC-AUC reported honestly (target > 0.80; report actual result).
- [ ] ROC curves and confusion matrices generated.
- [ ] Ten most influential features visualised.
- [ ] Limitations and failed experiments documented honestly.

## Layout

- notebooks/ — executed deliverable notebook(s)
- src/ — reusable implementation code
- tests/ — unit tests for src/ code
- results/ — generated figures/reports (no large artifacts committed)