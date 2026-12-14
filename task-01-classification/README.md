# Task 01 — Multi-Class Benchmark Classification Pipeline

**Status: NOT STARTED**
**Phase:** DATHEON-MLDS-01
**Deliverable:** Jupyter notebook containing classification reports and visualizations.

## Objective

Implement a supervised multi-class classification pipeline on the Iris or
Wine dataset, handling feature scaling (StandardScaler), an 80/20
train/test split, and benchmarking Logistic Regression against a Decision
Tree classifier.

## Dataset

Iris or Wine — see `../../datasets/README.md` for sources. Default: Iris
(`iris.csv`, 150 rows, 4 numeric features, 3 classes).

## Requirements checklist

- [ ] Exploratory data analysis, including pairplots.
- [ ] StandardScaler fitted on training data only (inside a Pipeline).
- [ ] 80/20 training/testing split with a fixed random seed.
- [ ] Logistic Regression classifier trained and evaluated.
- [ ] Decision Tree classifier trained and evaluated.
- [ ] Accuracy, precision, recall and F1-score reported per model.
- [ ] Confusion matrix heatmaps for each model.
- [ ] Decision boundary visualizations.
- [ ] Limitations and observations documented honestly.

## Layout

- notebooks/ — executed deliverable notebook(s)
- src/ — reusable implementation code
- tests/ — unit tests for src/ code
- results/ — generated figures/reports (no large artifacts committed)