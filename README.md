# Datheon Machine Learning & Data Science Internship

**Author:** Ivwananji Silungwe
**Programme:** Machine Learning & Data Science Internship
**Organization:** Datheon

A portfolio of four independently implemented machine learning projects —
classification, regression, ensemble learning, and natural language
processing — completed as part of the Datheon Machine Learning & Data
Science Internship.

**Live demonstration:** https://datheon-ml-studio-ivwananji2004-7978s-projects.vercel.app
(source in [demo/](demo/); hosted on Vercel's free tier - K0 additional expenditure)

> This repository is a learning portfolio. It does not claim internship
> completion, certification, achieved model performance, or endorsement by
> Datheon. Each task is documented honestly, including limitations and
> failed experiments where they occur.

## Programme overview

The internship is a self-paced, project-based programme. Each of the four
tasks below is implemented separately in Python and Jupyter notebooks,
benchmarking standard scikit-learn (and, where specified, XGBoost)
approaches against the official task requirements. The programme permits
submission of two or three completed tasks; this portfolio implements all
four.

Official submission deadline: **11 January 2027**.
Target completion: **10 January 2027**.

## Learning objectives

- Explore datasets honestly before modelling (EDA, distributions, leakage risks).
- Build leakage-free pipelines: preprocessing fitted only on training data.
- Compare baseline and regularised/ensemble models with appropriate metrics.
- Handle class imbalance, multicollinearity, and unstructured text correctly.
- Visualise results (confusion matrices, ROC curves, residuals, decision
  boundaries, feature importance) and interpret them critically.
- Produce reproducible, executed notebooks that run on a local CPU.

## Projects

| Task | Project | Status |
|---|---|---|
| 01 | Multi-Class Classification | **Implemented and verified** |
| 02 | Housing Price Prediction | **Implemented and verified** |
| 03 | Customer Churn Prediction | Not Started |
| 04 | NLP Sentiment Classification | Not Started |

1. **Multi-Class Benchmark Classification Pipeline (Iris) — implemented.**
   StandardScaler, stratified 80/20 split, Logistic Regression vs Decision
   Tree vs baseline, classification reports, confusion matrices and decision
   boundaries. Held-out accuracy 0.933 (LogReg) / 0.967 (tree) against a 0.333
   baseline; see [task-01-classification/README.md](task-01-classification/README.md).
2. **Real Estate Housing Price Prediction (Ridge & Lasso Regression) —
   implemented.** California Housing (20,640 rows, 207 missing values, a
   categorical ocean-proximity feature and a USD target), interaction features,
   multicollinearity analysis (VIF up to 36), OLS vs Ridge vs Lasso tuned with
   GridSearchCV. Held-out RMSE ≈ 68,845 (OLS) / 68,898 (Ridge) / 68,943 (Lasso)
   against a 114,486 baseline; R² ≈ 0.638. See
   [task-02-regression/README.md](task-02-regression/README.md).
3. **Predictive Customer Churn Classifier (Random Forest & XGBoost)** —
   Telco churn, OneHotEncoder, SMOTE/class weighting, cross-validation,
   ROC-AUC and feature-importance analysis.
4. **NLP Sentiment Classification on Customer Reviews (TF-IDF)** —
   text cleaning with negation preserved, TF-IDF (max_features=5000),
   Multinomial Naive Bayes vs Logistic Regression, predict_sentiment()
   helper.

## Repository structure

```text
.
├── README.md                  # this file
├── AGENTS.md                  # persistent engineering instructions
├── LICENSE                    # MIT (original source code)
├── .gitignore
├── .python-version
├── environment.yml            # pinned reproducible spec (conda-forge); target for env isolation
├── pyproject.toml             # project metadata + tool configuration
├── docs/
│   ├── internship-requirements.md
│   ├── roadmap.md
│   ├── progress.md
│   └── submission-checklist.md
├── datasets/
│   └── README.md              # dataset sources & attribution (data not committed)
├── task-01-classification/    # notebooks/, src/, tests/, results/
├── task-02-regression/        # notebooks/, src/, tests/, results/
├── task-02-regression/        # notebooks/, src/, tests/, results/
├── task-03-customer-churn/    # notebooks/, src/, tests/, results/
├── task-04-sentiment-analysis/# notebooks/, src/, tests/, results/
└── .github/workflows/ci.yml
```

Each task directory contains its own README.md (objective, dataset,
requirements checklist, deliverable, status), notebooks/, src/,
tests/, and results/ (generated outputs; large model artifacts are not
committed).

## Technology stack

- Python + Conda (Anaconda); Anaconda Navigator and JupyterLab are the
  preferred interactive notebook tools. Currently verified on the Anaconda
  `base` environment (Python 3.14.6); `environment.yml` is the pinned
  reproducible specification for environment isolation.
- NumPy, Pandas, SciPy
- scikit-learn, XGBoost, imbalanced-learn
- Matplotlib, Seaborn
- NLTK (Task 04 text preprocessing)
- JupyterLab / IPykernel (local kernel: datheon-ml)
- Ruff, pytest (development)

## Installation and environment

Requirements: Anaconda installed locally (currently ~/anaconda3).
Everything runs on CPU; 16 GB RAM is sufficient. No GPU packages are used.

**Current verified runtime:** notebooks execute in the existing Anaconda `base`
environment (Python 3.14.6); nothing in that installation is modified. Exact
verified package versions and smoke-test evidence are in
[docs/environment.md](docs/environment.md).

```bash
git clone https://github.com/ivwananjisilungwe/Datheon_Machine_Learning_and_Data_Science_Internship.git
cd Datheon_Machine_Learning_and_Data_Science_Internship
```

**Target reproducible environment (environment isolation, in progress):**
`environment.yml` pins the full CPU-only specification on conda-forge. Once a
dedicated environment can be created on a reliable connection:

```bash
conda env create -f environment.yml
conda activate datheon-ml
```

Environment isolation and XGBoost (needed only for Task 3) are tracked as
outstanding items, not blockers for Task 1.

## Environment activation

```bash
conda activate base            # current verified environment
# conda activate datheon-ml    # once environment isolation is completed
```

## JupyterLab execution

### Via Anaconda Navigator

1. Open **Anaconda Navigator**.
2. Select the **base** environment (temporarily; `datheon-ml` once isolated).
3. Click **Launch** under JupyterLab.
4. In JupyterLab's file browser, navigate to this repository folder.
5. Open a notebook and select the Python 3 kernel of the active environment.
6. Run cells with Shift+Enter as usual.

### Via terminal (from the repository root)

```bash
conda activate base
jupyter lab
```

Then open the repository folder in JupyterLab and select the Python 3 kernel
of the active environment.

## Reproducibility principles

- Fixed random seeds (RANDOM_STATE = 42) in every experiment.
- Preprocessing fitted on training data only; the held-out test set is
  never used for fitting, oversampling, or hyperparameter selection.
- The exact, verified Conda environment (package versions and builds,
  linux-64) is recorded in `environment.yml`; recreate it anywhere with
  `conda env create -f environment.yml`.
- Notebooks committed only with real, executed outputs — no fabricated
  metrics, plots, or results.
- Datasets are downloaded locally from the documented sources and are not
  redistributed in this repository (see datasets/README.md).

## Development progress

See docs/progress.md for the live status of each task and docs/roadmap.md
for the phased plan (DATHEON-MLDS-00 … 05).

## Dataset attribution

Datasets are used under their respective source terms; see
datasets/README.md for per-dataset sources and licensing notes. Dataset
files themselves are not committed to this repository.

## License

MIT License — applicable to the original source code in this repository
only. Datasets and third-party material remain under their own licenses
(see datasets/README.md). See LICENSE for the full text.