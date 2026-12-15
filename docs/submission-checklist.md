# Submission Checklist (DATHEON-MLDS-05)

Use only in the final verification phase. Do not submit anything to
Datheon without explicit authorization from the repository owner.

## Environment reproduction

- [ ] Fresh Conda env recreates from environment.yml: conda env create -f environment.yml
- [ ] conda activate datheon-ml; imports and smoke checks pass
- [ ] Jupyter kernel datheon-ml ("Python (Datheon ML)") registered and resolves to the env interpreter

## Repository

- [ ] Repository is public and contains all implemented tasks.
- [ ] Default branch is main; working tree clean; local and remote SHAs match.
- [ ] Root README and every task README describe what was actually done.
- [ ] No secrets, credentials, personal email, application IDs, or
      dashboard URLs anywhere in the repository (grep-verified).
- [ ] Dataset files are not committed; sources/licensing documented in
      datasets/README.md.
- [ ] LICENSE present (MIT, original source code).

## Per-task verification

- [x] Task 01: notebook executed end-to-end (27/27 code cells, zero errors),
      Iris EDA + 6 figures, StandardScaler inside a Pipeline, stratified 80/20
      split (119/30), Logistic Regression vs Decision Tree vs baseline,
      classification reports, confusion-matrix heatmaps, decision-boundary
      plots, decision-tree diagram, error analysis, predict_species() helper.
      Evidence: task-01-classification/results/ + 28 passing tests.
- [x] Task 02: notebook executed end-to-end (34/34 cells, zero errors),
      California Housing (20,640 x 10, 207 missing, categorical
      `ocean_proximity`), 5 interaction/ratio features (measured CV gain),
      median imputation, multicollinearity analysis (VIF, condition number),
      standardised features, OLS vs Ridge vs Lasso, GridSearchCV tuning on
      training data only, RMSE/MAE/R2, predicted-vs-actual and residual plots.
      Evidence: task-02-regression/results/ + 59 passing tests.
- [ ] Task 03: notebook executed end-to-end, Telco churn, TotalCharges
      numeric conversion, OneHotEncoder in a Pipeline, SMOTE/class
      weighting inside training folds only, Random Forest vs XGBoost,
      cross-validation, ROC-AUC reported honestly, ROC curves +
      confusion matrices, top-10 feature importance.
- [ ] Task 04: notebook executed end-to-end, HTML/punctuation removal,
      lowercase/tokenize/stopword/lemmatize with negation preserved,
      TfidfVectorizer(max_features=5000) fit on training data only,
      Naive Bayes vs Logistic Regression, classification report,
      working predict_sentiment() helper.

## Integrity

- [ ] No leakage: every preprocessing step fitted on training data only.
- [ ] Test sets used once, for final evaluation only.
- [ ] Every metric/plot in the notebooks comes from the executed run
      committed in the repository (no fabricated numbers).
- [ ] Limitations and failed experiments documented honestly per task.
- [ ] Ruff passes; pytest passes; CI green on main.

## Submission

- [ ] Programme minimum is 2-3 tasks; this portfolio targets all 4 —
      confirm all 4 are complete before submitting.
- [ ] Re-read the Datheon training policy before final submission.
- [ ] Submit the public GitHub repository link well before the
      11 January 2027 deadline (target: 10 January 2027).
- [ ] Remember: the submitted link can be edited for only 24 hours
      after submission, then it is permanently locked. Double-check
      the exact repository URL and that it resolves publicly.