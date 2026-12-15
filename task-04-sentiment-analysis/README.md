# Task 04 — NLP Sentiment Classification on Customer Reviews

**Status: IMPLEMENTED AND VERIFIED**
**Phase:** DATHEON-MLDS-04
**Notebook:** [`notebooks/sentiment_classification.ipynb`](notebooks/sentiment_classification.ipynb)

> Coursework for the Datheon ML & Data Science internship. Not evaluated or
> approved by Datheon, and no certification is claimed. Every number below comes
> from actually executing the notebook (2026-12-15).

## Problem statement

Given the text of a customer or movie review, classify its sentiment as
**negative** or **positive**. Text is variable-length and unstructured, so the
problem is as much about representation (TF-IDF) as about the classifier.

## Dataset

| Property | Value |
|---|---|
| Official starter file | `datasets/sentiment_reviews.csv` — 10 reviews (5 positive, 4 negative, 1 neutral) |
| Training corpus | NLTK `movie_reviews` (Pang & Lee, 2004) — 2,000 balanced documents |
| Split | Stratified 80/20 → **1,600 train / 400 test**, seed 42 |
| Redistribution | Neither corpus is committed (`datasets/*.csv` gitignored) |

The starter file alone cannot train a classifier, so it is kept for the
interface demonstration and always labelled insufficient. No dataset was
fabricated and no result was invented.

## Preprocessing

HTML tag removal → entity unescape → URL removal → punctuation cleanup
(apostrophes kept) → lowercasing → tokenisation → stop-word removal →
WordNet lemmatisation.

**Negation is preserved**: cue words (`not`, `no`, `never`, `don't`, `isn't`, …)
are subtracted from the stop-word list, so "not good" never collapses into
"good". The vectoriser uses unigrams + bigrams, so the negated phrase can be
represented as one feature. Preprocessing lives *inside* the pipeline
(`FunctionTransformer`), guaranteeing that training and inference apply exactly
the same transformations.

## Representation

`TfidfVectorizer(max_features=5000, ngram_range=(1, 2), sublinear_tf=True)`,
fitted on training text only (inside the pipeline), with L2 normalisation.

## Algorithms

| Model | Selected hyperparameter | Role |
|---|---|---|
| Multinomial Naive Bayes | `alpha = 1.0` | generative, very fast baseline |
| Logistic Regression | `C = 10.0` | discriminative, interpretable coefficients |

Selection used 5-fold stratified CV scored by ROC-AUC on training data only.

## Actual measured results (400 held-out reviews)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **Logistic Regression** | **0.8725** | **0.8565** | **0.8950** | **0.8753** | **0.9518** |
| MultinomialNB | 0.8400 | 0.8505 | 0.8250 | 0.8376 | 0.9247 |

Logistic Regression leads on every metric here, but the gap is small relative to
the test-set size, so it is reported rather than over-claimed.

## Visualizations

`results/confusion_matrices.png`, `results/model_comparison.png`,
`results/top_features.png`; tables in `results/metrics.csv`,
`results/top_features.csv`, `results/cv_results_*.csv`.

## Findings

1. TF-IDF + linear models are a strong, fast sentiment baseline.
2. Negation-preserving preprocessing is what allows "not bad" and "not good" to
   be treated differently.
3. Naive Bayes is competitive despite its false independence assumption.
4. Errors cluster on mixed-sentiment and sarcastic reviews.

## Limitations

- Trained on movie reviews, not product reviews (domain shift).
- Bag-of-words loses word order beyond bigrams; sarcasm and long-range negation.
- Balanced corpus; real streams are imbalanced.
- Probabilities are not calibrated.
- The 10-row starter file demonstrates the interface, nothing more.

## Reproduce

```bash
conda activate base
cd Datheon_Machine_Learning_and_Data_Science_Internship
jupyter nbconvert --to notebook --execute --inplace \
    task-04-sentiment-analysis/notebooks/sentiment_classification.ipynb
ruff check task-04-sentiment-analysis
python -m pytest task-04-sentiment-analysis/tests -q
```

Deterministic: `RANDOM_STATE = 42`.

## Learning outcomes

Text cleaning and normalisation; negation-aware stop-word handling; TF-IDF
(term frequency × inverse document frequency); the generative-vs-discriminative
distinction between Naive Bayes and Logistic Regression; evaluating text models
with P/R/F1 and confusion matrices; error analysis on natural language; and
building a validated prediction helper.
