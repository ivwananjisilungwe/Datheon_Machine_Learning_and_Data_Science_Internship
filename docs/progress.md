# Development Progress

Last updated: 2026-12-15

## Phase status

| Phase | Title | Status |
|---|---|---|
| DATHEON-MLDS-00 | Repository and Engineering Foundation | **Complete** (R02) |
| DATHEON-MLDS-01 | Multi-Class Classification | **Complete (verified)** |
| DATHEON-MLDS-02 | Housing Price Prediction | **Complete (verified)** |
| DATHEON-MLDS-03 | Customer Churn Prediction | **Complete (verified)** |
| DATHEON-MLDS-04 | NLP Sentiment Classification | **Complete (verified)** |
| DATHEON-MLDS-05 | Final Verification and Submission Preparation | Not Started |

## Task status

| Task | Project | Status | Deliverable |
|---|---|---|---|
| 01 | Multi-Class Classification | **Implemented and verified** | Notebook + reports + 11 figures (`task-01-classification/results/`) |
| 02 | Housing Price Prediction | **Implemented and verified** | Notebook + reports + 12 figures (`task-02-regression/results/`) |
| 03 | Customer Churn Prediction | **Implemented and verified** | Notebook + reports + 6 figures (`task-03-customer-churn/results/`) |
| 04 | NLP Sentiment Classification | **Implemented and verified** | Notebook + reports + 3 figures (`task-04-sentiment-analysis/results/`) |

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

## Task 02 completion (DATHEON-MLDS-02)

Verified on 2026-12-15 by executing the notebook end to end on the Anaconda base
environment (34 code cells, zero errors, 12 inline figures, ~4 minutes CPU).

- Dataset: Datheon-supplied California Housing file, **20,640 x 10**,
  SHA-256 `8a3727f4...022a685e`. 207 missing values in `total_bedrooms`,
  0 duplicate rows, target capped at 500,001 USD for 4.7% of rows.
- Split: random 80/20 (no stratification - continuous target) -> **16,512 train /
  4,128 test**, seed 42.
- Feature engineering: 5 row-wise features; measured CV RMSE improvement
  68,604 -> 67,675 USD (OLS).
- Multicollinearity: max |r| = 0.980 (`total_bedrooms` vs `households`),
  max VIF = 36.3, condition number 14.2.
- Selection: 5-fold training-only CV, `neg_root_mean_squared_error`.
  Ridge alpha = 10.0, Lasso alpha = 0.001 (Lasso fitted on a standardised target
  to fix a genuine convergence problem at the raw USD scale).
- Held-out test: Dummy 114,486 RMSE / R2 -0.0002; OLS 68,845 / 0.6383;
  Ridge 68,898 / 0.6378; Lasso 68,943 / 0.6373. Spread between the three linear
  models is under 0.15% of RMSE and the CV/test ranking disagrees, so no model is
  declared best.
- Tests: 59 passed. Ruff: clean.

Task 1 remains unchanged and verified (see the section above).

## Task 04 completion (DATHEON-MLDS-04)

Verified on 2026-12-15 by executing the notebook end to end (16/16 code cells,
zero errors, 3 inline figures, ~2 minutes CPU).

- Corpus: NLTK movie_reviews, 2,000 balanced documents (the official 10-row
  starter file is kept but explicitly insufficient). Split 1,600 / 400 stratified.
- Representation: TF-IDF max_features=5000, unigrams + bigrams, fitted on
  training text only inside the pipeline; preprocessing inside the pipeline too
  (HTML/punctuation cleanup, negation-preserving stop-word removal, lemmatisation).
- Selected by 5-fold CV ROC-AUC: MultinomialNB alpha=1.0; LogisticRegression C=10.0.
- Held-out test: LogisticRegression acc 0.8725 / P 0.8565 / R 0.8950 / F1 0.8753 /
  ROC-AUC 0.9518; MultinomialNB acc 0.8400 / P 0.8505 / R 0.8250 / F1 0.8376 /
  ROC-AUC 0.9247.
- Tests: 31 passed. Ruff: clean.

## Task 03 completion (DATHEON-MLDS-03)

Verified on 2026-12-15 by executing the notebook end to end with XGBoost 3.4.1
(21/21 code cells, zero errors, 6 inline figures, ~1m44s CPU).

- Dataset: Telco Customer Churn, 7,043 x 21, churn rate 26.5%, 11 blanks in
  TotalCharges coerced to NaN and median-imputed from training data.
- Split: stratified 80/20 (seed 42) -> 5,634 train / 1,409 test.
- Selected by 5-fold training-only CV ROC-AUC: Random Forest max_depth=10,
  min_samples_leaf=4; XGBoost learning_rate=0.05, max_depth=3.
- Held-out test: XGBoost ROC-AUC 0.8426 / PR-AUC 0.6633 / acc 0.8013 /
  P 0.6577 / R 0.5241 / F1 0.5833; Random Forest ROC-AUC 0.8417 / PR-AUC 0.6551 /
  acc 0.7537 / P 0.5244 / R 0.7754 / F1 0.6257. Both meet the 0.80 target.
- CV ROC-AUC: Random Forest 0.8457 +/- 0.0093; XGBoost 0.8445 +/- 0.0116.
- XGBoost installed into an isolated directory; Anaconda base unchanged.
- Tests: 36 passed. Ruff: clean.
