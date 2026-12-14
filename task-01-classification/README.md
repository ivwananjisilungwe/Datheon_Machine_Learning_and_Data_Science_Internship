# Task 01 — Multi-Class Benchmark Classification Pipeline

**Status: IMPLEMENTED AND VERIFIED**
**Phase:** DATHEON-MLDS-01
**Notebook:** [`notebooks/classification.ipynb`](notebooks/classification.ipynb)
**Deliverable:** executed Jupyter notebook with classification reports and
visualizations.

> This is coursework for the Datheon ML & Data Science internship. It has
> **not** been evaluated or approved by Datheon, and no certification is
> claimed. Every number below comes from actually executing the notebook on
> 2026-12-15.

## Problem statement

Given four measurements of an Iris flower — sepal length, sepal width, petal
length and petal width (all cm) — predict which of three species it belongs
to: *setosa*, *versicolor* or *virginica*. This is a supervised **multi-class
classification** problem.

## Dataset

| Property | Value |
|---|---|
| Name | Iris (R. A. Fisher, 1936; UCI ML Repository) |
| Source used | `sklearn.datasets.load_iris` (bundled, BSD-3-Clause) |
| Raw rows | 150 |
| Duplicate rows removed | 1 (identical measurements, same label) |
| Rows used | **149** |
| Features | 4 numeric, centimetres |
| Classes | 3, balanced: 50 / 50 / 49 |
| Missing values | none |

The single duplicate is removed **before** splitting so that no identical
observation can straddle the train/test boundary. See
[`../datasets/README.md`](../datasets/README.md) for attribution.

## Experimental methodology

- Fixed seed `RANDOM_STATE = 42` for the split, the CV folds and both models.
- **Stratified 80/20 split** → 119 training rows, 30 held-out test rows
  (10 per species).
- The **test set is touched exactly once**, after all choices are frozen.
- **5-fold stratified cross-validation on the training set only** for
  hyperparameter selection, scored by macro F1.
- `StandardScaler` lives **inside** a `scikit-learn Pipeline`, so it can only
  fit on training folds — no leakage by construction.
- CPU only, no GPU, bounded grids.

## Algorithms

| Model | Role | Why |
|---|---|---|
| `DummyClassifier` (most frequent) | baseline | reference point: what "no learning" achieves |
| Logistic Regression + StandardScaler | Model A | linear, probabilistic, benefits from scaling |
| Decision Tree (gini) | Model B | non-linear rule-based, scale-invariant |

Theory for both models — softmax/multinomial formulation, the `C` regularisation
parameter, Gini impurity, depth/leaf-size controls — is explained in the
notebook's markdown cells.

## Selected hyperparameters (chosen by CV on training data)

| Model | Selected | CV macro F1 |
|---|---|---|
| Logistic Regression | `C = 1.0` (from 0.01–100) | 0.9629 |
| Decision Tree | `max_depth = 3`, `min_samples_leaf = 4` | 0.9376 |

## Actual measured results

Held-out test set (n = 30):

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---|---|---|---|
| DummyClassifier | 0.3333 | 0.1111 | 0.3333 | 0.1667 |
| Logistic Regression | 0.9333 | 0.9333 | 0.9333 | 0.9333 |
| Decision Tree | **0.9667** | **0.9697** | **0.9667** | **0.9666** |

Cross-validation on the training set (mean ± std over 5 folds):

| Model | CV accuracy | CV macro F1 |
|---|---|---|
| Logistic Regression | 0.9656 ± 0.0506 | 0.9629 ± 0.0556 |
| Decision Tree | 0.9406 ± 0.0442 | 0.9376 ± 0.0486 |

**Reading this honestly.** On the 30-row test set the tree edges ahead
(29/30 vs 28/30 correct). Under cross-validation the ranking reverses. A single
test error changes accuracy by 3.3 percentage points at this sample size, and
the two species that get confused genuinely overlap in feature space, so the
evidence does **not** support saying either algorithm is better on Iris. Both
decisively beat the baseline (+0.77 macro F1 over it).

Source of truth: [`results/metrics.csv`](results/metrics.csv),
[`results/classification_reports.json`](results/classification_reports.json),
[`results/experiment_metadata.json`](results/experiment_metadata.json).

## Visualizations

| Figure | File |
|---|---|
| Class distribution | `results/class_distribution.png` |
| Feature distributions by species | `results/feature_distributions.png` |
| Seaborn pairplot | `results/pairplot.png` |
| Feature correlation heatmap | `results/correlation_heatmap.png` |
| Feature boxplots by species | `results/feature_boxplots.png` |
| Petal length vs width scatter | `results/petal_scatter.png` |
| Logistic Regression confusion matrix | `results/logistic_regression_confusion_matrix.png` |
| Decision Tree confusion matrix | `results/decision_tree_confusion_matrix.png` |
| Logistic Regression decision boundary (2-D) | `results/logistic_regression_decision_boundary.png` |
| Decision Tree decision boundary (2-D) | `results/decision_tree_decision_boundary.png` |
| Decision tree structure | `results/decision_tree_visualization.png` |

## Findings

1. **Petal measurements carry almost all the signal.** `petal_length` alone
   isolates *setosa*; petal length/width together separate most *versicolor*
   from *virginica*. Sepal measurements overlap heavily.
2. **`petal_length` and `petal_width` are highly collinear** (r ≈ 0.96) — they
   encode largely the same information.
3. **Both models learn real structure**, far beyond the baseline.
4. **Remaining errors are versicolor ↔ virginica confusions**, consistent with
   the measured overlap of those species' petal ranges.
5. **Scaling matters for the linear model and is irrelevant to the tree** — the
   notebook shows the pipeline difference explicitly.

## Limitations

- 149 usable rows: metric uncertainty is wide; differences between the two
  models are within noise.
- Curated, noiseless data with no missing values — scores overstate real-world
  performance.
- Biological overlap between *versicolor* and *virginica* caps achievable
  accuracy.
- Decision-boundary plots are 2-feature projections, not the 4-feature surface.
- `predict_proba` outputs are not calibrated confidence estimates.

## Reproduce

```bash
conda activate base
cd Datheon_Machine_Learning_and_Data_Science_Internship

# re-execute the notebook from a clean kernel
jupyter nbconvert --to notebook --execute --inplace \
    task-01-classification/notebooks/classification.ipynb

# checks
ruff check task-01-classification
python -m pytest task-01-classification/tests -q
```

Deterministic: `RANDOM_STATE = 42` fixes the split, CV folds and model fits.

## Learning outcomes

See the "Learning objectives" and "Educational handover" material: supervised
learning, stratified splitting, leakage, scaling, logistic regression
probabilities and regularisation, tree partitioning and Gini impurity,
cross-validation, confusion matrices, and the accuracy/precision/recall/F1
family — all tied to the code in the notebook.