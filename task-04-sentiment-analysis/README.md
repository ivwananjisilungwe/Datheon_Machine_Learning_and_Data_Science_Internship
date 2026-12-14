# Task 04 — NLP Sentiment Classification on Customer Reviews

**Status: NOT STARTED**
**Phase:** DATHEON-MLDS-04
**Deliverable:** Jupyter notebook containing NLP classification
benchmarks and an interactive prediction helper.

## Objective

Build a text classifier that reads customer review polarity (positive vs
negative) from raw text: clean and tokenise the corpus, extract TF-IDF
features, and compare Multinomial Naive Bayes against Logistic
Regression.

## Dataset

Customer product reviews or movie reviews — see
`../../datasets/README.md`. Official starter file:
`sentiment_reviews.csv` (10 labelled reviews). Corpus choice and size
for the implementation phase must be documented with source/license
verification in the notebook.

## Requirements checklist

- [ ] HTML tags and unnecessary punctuation removed.
- [ ] Lowercasing, tokenization, stopword removal, lemmatization.
- [ ] Meaningful negation preserved during preprocessing
      (e.g. "not good" must not collapse to "good").
- [ ] TfidfVectorizer with max_features=5000, fitted on training
      data only (inside a Pipeline).
- [ ] Multinomial Naive Bayes trained and evaluated.
- [ ] Logistic Regression trained and evaluated.
- [ ] Classification performance evaluated and compared.
- [ ] predict_sentiment() function implemented for custom input.
- [ ] Limitations (dataset size, sarcasm, domain shift) documented honestly.

## Layout

- notebooks/ — executed deliverable notebook(s)
- src/ — reusable implementation code (including predict_sentiment)
- tests/ — unit tests for src/ code
- results/ — generated figures/reports (no large artifacts committed)