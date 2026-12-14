# Official Internship Requirements — Datheon ML & Data Science

Source: Datheon Student Operating Workspace task catalogue
(Machine Learning & Data Science Internship), recorded 2026-12-14.
Programme rule (dashboard wording): complete at least 2 or 3 of the 4
tasks and submit a public GitHub repository for evaluation. This
portfolio implements all four tasks.

General submission workflow (per the dashboard):
1. Complete the tasks and upload the work to a public GitHub repository
   with source code, a clear folder structure, and a README.
2. Paste the repository link in the workspace submission form.
3. IMPORTANT: the submission link can be edited or resubmitted only
   within 24 hours of submission. After 24 hours the link is permanently
   locked for Directorate evaluation. Verify everything before submitting.

Official submission deadline: 11 January 2027. Target completion:
10 January 2027. See roadmap.md.

---

## Task 1 — Multi-Class Benchmark Classification Pipeline (Iris / Wine)

- Dataset: Iris or Wine.
- Perform exploratory data analysis and pairplots.
- Use StandardScaler.
- Use an 80/20 training and testing split.
- Train Logistic Regression and Decision Tree classifiers.
- Evaluate accuracy, precision, recall and F1-score.
- Generate confusion matrix heatmaps.
- Generate decision boundary visualizations.
- Deliverable: Jupyter notebook containing classification reports and visualizations.

Status: **NOT STARTED**

## Task 2 — Real Estate Housing Price Prediction

- Dataset: California Housing.
- Perform interaction feature engineering.
- Inspect and handle missing values where applicable.
- Analyze multicollinearity.
- Standardize numerical features.
- Encode categorical attributes if present.
- Train Ordinary Least Squares, Ridge and Lasso regression models.
- Tune regularization hyperparameters using GridSearchCV.
- Evaluate RMSE, MAE and R².
- Generate predicted-versus-actual and residual distribution plots.
- Deliverable: Jupyter notebook comparing regression performance.

Status: **NOT STARTED**

## Task 3 — Predictive Customer Churn Classifier

- Dataset: Telco Customer Churn.
- Convert TotalCharges to numeric and handle missing values.
- Encode categorical variables using OneHotEncoder.
- Address class imbalance using SMOTE or class weighting.
- Train Random Forest and XGBoost classifiers.
- Perform cross-validation.
- Target ROC-AUC greater than 0.80.
- Generate ROC curves and confusion matrices.
- Visualize the ten most influential features.
- Deliverable: Jupyter notebook containing evaluation metrics and feature importance analysis.

Status: **NOT STARTED**

## Task 4 — NLP Sentiment Classification

- Dataset: Customer product reviews or movie reviews.
- Remove HTML tags and unnecessary punctuation.
- Perform lowercasing, tokenization, stopword removal and lemmatization.
- Preserve meaningful negation during preprocessing.
- Use TfidfVectorizer with max_features=5000.
- Train Multinomial Naive Bayes and Logistic Regression.
- Evaluate classification performance.
- Implement a predict_sentiment() function for custom input.
- Deliverable: Jupyter notebook containing NLP classification benchmarks and an interactive prediction helper.

Status: **NOT STARTED**

---

Cross-cutting integrity rules for every task (project policy, see
AGENTS.md): preprocessing fitted on training data only, test set held
out for final evaluation, hyperparameter selection by cross-validation
on training data, oversampling only within training folds, fixed random
seeds, and no fabricated metrics or plots.