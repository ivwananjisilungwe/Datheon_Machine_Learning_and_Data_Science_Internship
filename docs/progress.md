# Development Progress

Last updated: 2026-12-15

## Phase status

| Phase | Title | Status |
|---|---|---|
| DATHEON-MLDS-00 | Repository and Engineering Foundation | **Complete** (R02) |
| DATHEON-MLDS-01 | Multi-Class Classification | **Complete (verified)** |
| DATHEON-MLDS-02 | Housing Price Prediction | Not Started |
| DATHEON-MLDS-03 | Customer Churn Prediction | Not Started |
| DATHEON-MLDS-04 | NLP Sentiment Classification | Not Started |
| DATHEON-MLDS-05 | Final Verification and Submission Preparation | Not Started |

## Task status

| Task | Project | Status | Deliverable |
|---|---|---|---|
| 01 | Multi-Class Classification | **Implemented and verified** | Notebook + reports + 11 figures (`task-01-classification/results/`) |
| 02 | Housing Price Prediction | Not Started | Notebook comparing OLS / Ridge / Lasso |
| 03 | Customer Churn Prediction | Not Started | Notebook with metrics + feature importance |
| 04 | NLP Sentiment Classification | Not Started | Notebook with NLP benchmarks + predict_sentiment() |

## Foundation completion (DATHEON-MLDS-00 / R02)

Verified on 2026-12-15:

- Repository scaffold, docs, CI, AGENTS.md, LICENSE and task stubs created.
- Environment verified by execution on the Anaconda `base` environment
  (Python 3.14.6): NumPy, Pandas, scikit-learn (RandomForest and
  Pipeline(StandardScaler → LogisticRegression) train/predict),
  Matplotlib/Seaborn figure output, imbalanced-learn, NLTK, JupyterLab,
  pytest and Ruff all pass. Exact versions and evidence:
  docs/environment.md.
- Reproducible specification added: environment.yml (conda-forge pins,
  CPU-only); CI installs from it.

## Outstanding items (tracked, non-blocking)

1. **Environment isolation** — dedicated `datheon-ml` Conda environment
   deferred: environment creation failed on this network (large package
   downloads aborted repeatedly). `base` is used read-only meanwhile.
2. **XGBoost** — not installed; required only for Task 3.
3. **NLTK `punkt_tab` data** — download at the start of Task 4.
4. **Python 3.14 vs 3.12** — base provides 3.14.6; all required
   libraries verified on it.

## Notes

- Task implementation has NOT begun. All four tasks remain Not Started.
- Statuses are updated only after verified implementation.
- Target completion: 10 January 2027. Official deadline: 11 January 2027.
## Task 01 completion (DATHEON-MLDS-01)

Verified on 2026-12-15 by executing the notebook end to end on the Anaconda
base environment:

- Dataset: Iris, 150 rows raw, 1 duplicate removed, **149** analysed.
- Split: stratified 80/20 with seed 42 -> **119 train / 30 test** (10 per species).
- Selection: 5-fold stratified CV on training data only, macro F1.
  - Logistic Regression: C = 1.0, CV macro F1 0.9629 (+/- 0.0556).
  - Decision Tree: max_depth = 3, min_samples_leaf = 4, CV macro F1 0.9376 (+/- 0.0486).
- Held-out test: DummyClassifier 0.3333 acc / 0.1667 macro F1;
  Logistic Regression 0.9333 / 0.9333; Decision Tree 0.9667 / 0.9666.
- Notebook: 49 cells (27 code), all executed, zero errors, 10 inline figures.
- Artifacts: metrics.csv, classification_reports.json, experiment_metadata.json,
  11 PNG figures in task-01-classification/results/.
- Tests: 28 passed. Ruff: clean.

Honest caveat recorded in the task README: the two models swap places between
test and CV ranking, and at n=30 that difference is not evidence of superiority.
