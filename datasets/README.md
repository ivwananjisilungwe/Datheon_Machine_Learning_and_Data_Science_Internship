# Datasets — sources and attribution

Dataset files are **not committed to this repository** (see `.gitignore`).
Download them locally from the sources below — one per task, exactly as
linked from the official Datheon task catalogue — and place them in this
directory (they are gitignored) or load them with the scikit-learn loader
noted for each task.

| Task | Dataset | Local filename | Source | Notes / licensing |
|---|---|---|---|---|
| 01 | Iris (or Wine) | `iris.csv` | seaborn-data mirror: https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv (also `sklearn.datasets.load_iris`) | Fisher's Iris data (1936), widely distributed for education/research via UCI/scikit-learn. Verify upstream terms before any redistribution. |
| 02 | California Housing | `housing.csv` | https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv (also `sklearn.datasets.fetch_california_housing`) | StatLib housing data (Pace & Barry, 1997), California 1990 census. Verify upstream terms before redistribution. |
| 03 | Telco Customer Churn | `Telco-Customer-Churn.csv` | IBM sample data: https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv | IBM telco customer churn sample dataset as published in the IBM repo above. Verify upstream terms before redistribution. |
| 04 | Customer reviews (sentiment) | `sentiment_reviews.csv` | Datheon-provided starter file: https://www.datheon.in/datasets/sentiment_reviews.csv | Small labelled starter sample (10 reviews: positive/negative/neutral) provided with the official task. Provided for coursework use; not redistributed here. If a larger corpus is needed in the implementation phase, choose a public review dataset only after verifying its license. |

## Rules

- Verify the source and license before downloading or redistributing any
  dataset. When unsure, link to the source instead of copying data.
- Never commit dataset files, credentials, or private data.
- Record the exact source URL and retrieval date in the task notebook.