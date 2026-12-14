# Task 02 — Real Estate Housing Price Prediction

**Status: NOT STARTED**
**Phase:** DATHEON-MLDS-02
**Deliverable:** Jupyter notebook comparing regression performance
(OLS vs Ridge vs Lasso).

## Objective

Predict median house values from the California Housing dataset,
engineer interaction features, analyse multicollinearity, and compare
Ordinary Least Squares, Ridge (L2) and Lasso (L1) regression with proper
regularisation tuning.

## Dataset

California Housing — see `../../datasets/README.md` for sources.
Default: `housing.csv` (20,640 rows; target `median_house_value`).

## Requirements checklist

- [ ] Interaction feature engineering.
- [ ] Missing values inspected and handled where applicable
      (fit imputation on training data only).
- [ ] Multicollinearity analysis (e.g. correlation matrix / VIF).
- [ ] Numerical features standardized (Pipeline, training data only).
- [ ] Categorical attributes encoded if present (e.g. ocean_proximity).
- [ ] OLS, Ridge and Lasso models trained.
- [ ] Regularisation tuned with GridSearchCV (training data only).
- [ ] RMSE, MAE and R² reported for each model on the held-out test set.
- [ ] Predicted-vs-actual and residual distribution plots.
- [ ] Limitations and failed experiments documented honestly.

## Layout

- notebooks/ — executed deliverable notebook(s)
- src/ — reusable implementation code
- tests/ — unit tests for src/ code
- results/ — generated figures/reports (no large artifacts committed)