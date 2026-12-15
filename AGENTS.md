# AGENTS.md — Persistent engineering instructions

Project: Datheon Machine Learning & Data Science Internship portfolio
(Datheon_Machine_Learning_and_Data_Science_Internship).
These instructions apply to every agent and contributor working in this
repository. They override ad-hoc requests that conflict with them.

## Environment (Conda)

- Conda is the primary environment manager; Anaconda Navigator and JupyterLab
  are the preferred interactive notebook tools.
- **Current verified runtime:** the Anaconda `base` environment
  (Python 3.14.6). Never modify, upgrade, install into, or remove packages
  from `base`; it is used read-only for execution. Verified versions and
  evidence: docs/environment.md.
- **Target state:** a dedicated `datheon-ml` environment created from
  `environment.yml` (conda-forge, CPU-only, pinned). Environment isolation is
  a tracked improvement, not a blocker for implementation tasks.
- XGBoost is intentionally absent; install it only when starting Task 3
  and record it in environment.yml at that point.
- Keep packages CPU-compatible; never install CUDA, PyTorch, TensorFlow, or
  other unrelated deep-learning frameworks. Do not disable TLS verification.
- Do not commit absolute local installation prefixes in environment.yml.
- Forge (the AI engineering assistant) remains responsible for
  implementation, testing, verification, and Git operations; the owner
  drives interactive notebook work in Navigator/JupyterLab. Neither submits
  the internship without explicit authorization (see Process below).

## Deployment and submission scope (authorized 2026-12-15)

- Within this internship only, the owner authorized: completing all four
  tasks, installing dependencies outside `base`, a demo site under `demo/`,
  deployment to Vercel on free resources, and submission through the Datheon
  dashboard. This supersedes the earlier project-level no-deploy/no-submit
  rules **for this internship only**.
- Still forbidden everywhere: publishing private application IDs, dashboard
  URLs, emails, tokens or private learning materials. The dashboard URL and
  application ID may be used only to access the portal, never committed or
  shown on the demo site.
- The demo must not imply it is an official Datheon product, and must only
  show metrics exported from the real Python implementations.
- No paid services: K0 additional expenditure is maintained.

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