# AGENTS.md — Persistent engineering instructions

Project: Datheon Machine Learning & Data Science Internship portfolio
(Datheon_Machine_Learning_and_Data_Science_Internship).
These instructions apply to every agent and contributor working in this
repository. They override ad-hoc requests that conflict with them.

## Scope and requirements

- Follow Datheon's official task requirements exactly as documented in
  docs/internship-requirements.md and each task's README.md.
- Work on one task at a time. Do not start a new task until the current
  task's implementation, notebook, tests, and documentation are verified.
- Do not implement unrelated features. No frontend, REST API, Streamlit
  app, Docker infrastructure, or cloud deployment belongs in this repo.
- Check Datheon's training policy before using AI-generated
  implementations extensively; when in doubt, implement core logic
  manually and use AI only for review, debugging, and documentation help.

## Code quality

- Use Python and Jupyter notebooks. Keep implementations CPU-compatible
  (16 GB RAM target); never add GPU-specific packages.
- Write readable, educational, maintainable code: clear names, small
  functions, comments that explain why, not restatements of what.
- Explain important mathematical and machine learning concepts in
  notebook markdown and docstrings (e.g. why scaling matters, what a
  regularisation penalty does, how ROC-AUC is interpreted).
- Use reproducible random seeds everywhere (RANDOM_STATE = 42 unless a
  documented reason requires otherwise).
- Run Ruff and the relevant tests before every commit. Keep CI green.

## Data discipline (non-negotiable)

- Separate training, validation, and testing data appropriately. The
  held-out test set is touched once, for final evaluation only.
- Prevent data leakage. Fit preprocessing transformations
  (scalers, encoders, imputers, TF-IDF vectorizers, feature selectors)
  only on training data — always inside a scikit-learn Pipeline where
  possible.
- Perform hyperparameter selection without using the held-out test
  dataset (cross-validation on training data only).
- Apply oversampling (SMOTE, class weighting, resampling) only within
  training data or training folds — never before the train/test split
  and never on validation/test data.
- Never fabricate accuracy, metrics, plots, or experimental results.
  Every reported number must come from an actually executed notebook or
  test run. Document model limitations and failed experiments honestly.
- Clearly document dataset sources and licensing in datasets/README.md
  and each task README. Do not commit dataset files or redistribute
  datasets without verifying source and permissions.
- Use actual executed notebook outputs for final deliverables.

## Security and privacy

- Never commit secrets, private information, credentials, personal email
  addresses, application IDs, or dashboard URLs.
- Keep .env files and credentials out of version control (see .gitignore).

## Process

- Update documentation and docs/progress.md after verified
  implementation — never before, and never to claim unverified success.
- Commit and push each completed implementation phase with a clear,
  conventional commit message.
- Never force-push or destructively modify existing history.
- Do not submit the internship or claim certification without explicit
  authorization from the repository owner.