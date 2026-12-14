# Datheon Machine Learning & Data Science Internship

**Author:** Ivwananji Silungwe
**Programme:** Machine Learning & Data Science Internship
**Organization:** Datheon

A portfolio of four independently implemented machine learning projects —
classification, regression, ensemble learning, and natural language
processing — completed as part of the Datheon Machine Learning & Data
Science Internship.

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
| 01 | Multi-Class Classification | Not Started |
| 02 | Housing Price Prediction | Not Started |
| 03 | Customer Churn Prediction | Not Started |
| 04 | NLP Sentiment Classification | Not Started |

1. **Multi-Class Benchmark Classification Pipeline (Iris / Wine)** —
   StandardScaler, 80/20 split, Logistic Regression vs Decision Tree,
   classification reports and confusion-matrix heatmaps.
2. **Real Estate Housing Price Prediction (Ridge & Lasso Regression)** —
   California Housing, interaction features, multicollinearity analysis,
   OLS vs Ridge vs Lasso tuned with GridSearchCV.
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
├── requirements.txt           # runtime dependencies (pinned)
├── requirements-dev.txt       # development dependencies (pinned)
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
├── task-03-customer-churn/    # notebooks/, src/, tests/, results/
├── task-04-sentiment-analysis/# notebooks/, src/, tests/, results/
└── .github/workflows/ci.yml
```

Each task directory contains its own README.md (objective, dataset,
requirements checklist, deliverable, status), notebooks/, src/,
tests/, and results/ (generated outputs; large model artifacts are not
committed).

## Technology stack

- Python (see .python-version)
- NumPy, Pandas, SciPy
- scikit-learn, XGBoost, imbalanced-learn
- Matplotlib, Seaborn
- NLTK (Task 04 text preprocessing)
- JupyterLab / IPykernel (local kernel: datheon-ml)
- Ruff, pytest (development)

## Installation

Requirements: a local machine with Python (version in .python-version);
16 GB RAM is sufficient; everything runs on CPU. No GPU packages are used.

```bash
git clone https://github.com/ivwananjisilungwe/Datheon_Machine_Learning_and_Data_Science_Internship.git
cd Datheon_Machine_Learning_and_Data_Science_Internship

python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt -r requirements-dev.txt
```

## Virtual environment activation

```bash
source .venv/bin/activate        # Linux/macOS
# .venv\Scripts\activate         # Windows
```

## JupyterLab execution

Register the environment as a Jupyter kernel named datheon-ml (once):

```bash
python -m ipykernel install --user --name datheon-ml --display-name "Python (datheon-ml)"
```

Then start JupyterLab and select the **datheon-ml** kernel in each notebook:

```bash
source .venv/bin/activate
jupyter lab
```

## Reproducibility principles

- Fixed random seeds (RANDOM_STATE = 42) in every experiment.
- Preprocessing fitted on training data only; the held-out test set is
  never used for fitting, oversampling, or hyperparameter selection.
- Dependencies pinned in requirements.txt / requirements-dev.txt.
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