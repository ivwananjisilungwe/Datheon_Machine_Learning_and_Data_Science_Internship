# Verified Environment — DATHEON-MLDS-00-R02

Recorded: 2026-12-15 (UTC+2). This file records the environment that was
**actually verified by running it**, not an aspiration.

## Current verified runtime (temporary)

The internship runs, for now, on the local **Anaconda `base`**
environment. Environment isolation is a documented future improvement,
not a blocker for Task 1.

| Item | Value |
|---|---|
| Anaconda root | `~/anaconda3` (existing installation, not modified) |
| Conda | 26.5.3 |
| Anaconda Navigator | 2.7.1 |
| Environment | `base` (temporary execution environment) |
| Python executable | `/home/ivwananji-silungwe/anaconda3/bin/python` |
| Python version | 3.14.6 |
| Channel | `defaults` |
| Platform | linux-64 |

## Verified package versions

| Package | Version |
|---|---|
| Python | 3.14.6 |
| NumPy | 2.4.6 |
| Pandas | 3.0.3 |
| SciPy | 1.18.0 |
| scikit-learn | 1.9.0 |
| Matplotlib | 3.11.0 |
| Seaborn | 0.13.2 |
| imbalanced-learn | 0.14.2 |
| NLTK | 3.10.0 |
| Joblib | 1.5.3 |
| JupyterLab | 4.5.9 |
| IPykernel | 6.31.0 |
| nbconvert | 7.17.1 |
| pytest | 9.0.3 |
| Ruff | 0.15.1 |
| XGBoost | **not installed — deferred to Task 3** |

## Verification performed (real runs, 2026-12-15)

All commands executed with `/home/ivwananji-silungwe/anaconda3/bin/python`.

| Check | Result |
|---|---|
| NumPy numerical operation (`det` of 2x2 matrix) | PASS — `-2.0000000000000004` |
| Pandas DataFrame operation (sum/shape) | PASS — sum `6.0`, shape `(3, 2)` |
| scikit-learn `make_classification` + `RandomForestClassifier` train/predict | PASS — accuracy 0.800, ROC-AUC 0.931 |
| scikit-learn `Pipeline(StandardScaler → LogisticRegression)` on Iris | PASS — accuracy 0.933 |
| Matplotlib + Seaborn figure written to PNG | PASS — 22,962-byte PNG |
| imbalanced-learn / SMOTE import | PASS |
| NLTK import | PASS (tokenizer *data* `punkt_tab` not yet downloaded — Task 4 step) |
| JupyterLab | PASS — 4.5.9 available |
| pytest / Ruff | PASS — 9.0.3 / 0.15.1 |

## Outstanding items (tracked, non-blocking)

1. **Environment isolation** — a dedicated `datheon-ml` Conda environment
   is the target. Repeated attempts to create one failed on this network
   (large package downloads broke: a ~272 MB download aborted at 26 MB,
   and a base-clone attempt stalled). Deferred; base is used meanwhile.
2. **XGBoost** — not installed. Required only by Task 3; install then
   (`conda install -c conda-forge xgboost`).
3. **NLTK `punkt_tab` data** — required by Task 4 tokenization; download
   at the start of Task 4 (`nltk.download('punkt_tab')`).
4. **Python 3.14 instead of 3.12** — base provides 3.14.6; 3.12 was the
   preference but is unavailable locally without large downloads. All
   required libraries were verified working on 3.14.6.

## Reproducible specification

`environment.yml` at the repository root is the reproducible dependency
specification (conda-forge, CPU-only, pinned). It is the target state for
environment isolation and what CI installs. Local execution currently
uses the base environment table above; when isolation is completed the
two should converge.

Nothing here modifies, upgrades, or removes anything in the existing
Anaconda installation.