# Task 01 — Educational Handover

A short study guide for defending the implementation orally, plus ten
assessment questions with answers. Every claim here is backed by the notebook
and `results/metrics.csv`.

## 1. Core concepts in one pass

**Supervised learning.** You give the algorithm examples of inputs paired with
the right answer, and it learns a mapping that generalises to new inputs. Here
the inputs are four flower measurements; the answer is the species.

**Features and targets.** Features (`X`) are the columns the model may look at:
`sepal_length`, `sepal_width`, `petal_length`, `petal_width`. The target (`y`)
is what it must predict: `species` encoded as 0/1/2. A golden rule: the target
must never appear among the features, or the model is cheating.

**Classification vs regression.** Classification predicts a discrete label
(here, one of three species). Regression predicts a continuous number (Task 02
predicts house prices). Logistic Regression is *classification despite its
name* — it outputs class probabilities and picks the most likely class.

**Train/test split.** You hide part of the data (here 20%, 30 rows) and never
let the model see it during development. At the end you measure performance on
that hidden part, which is your only unbiased estimate of how it will behave on
new data. If you tuned against the test set, it stops being a test set and
becomes a second training set.

**Stratified splitting.** Split so each class keeps the same proportion in both
partitions. With ~50 rows per species, an unlucky plain random split could put
almost no *virginica* in the test set, making the evaluation unstable.
Stratification removes that lottery: we get exactly 10 of each species in test.

**StandardScaler.** Transforms each feature to zero mean and unit variance:
`z = (x − μ) / σ`. It matters for models that use gradient-based optimisation
or distance/penalty terms (Logistic Regression), because features measured on
very different scales otherwise produce badly conditioned optimisation and
unequal penalisation. It is irrelevant for decision trees, which only compare
`x <= threshold` — and rescaling never changes the ordering of values.

**Data leakage.** Any information from the test set reaching the training
process. Classic examples: fitting the scaler on all data before splitting;
imputing missing values using the whole dataset; oversampling before splitting;
choosing hyperparameters by test score. Leakage produces beautiful scores that
collapse in production. Our defence is `Pipeline`: the scaler is *inside* it,
so `fit` can only ever compute statistics from training folds.

**Cross-validation.** Split the training data into K parts; train on K−1, score
on the held-out part; rotate; average. It gives a more stable estimate than one
split and — crucially — lets you compare hyperparameters without touching the
test set. We use 5-fold stratified CV, scored by macro F1.

**Confusion matrix.** A table where rows are actual classes and columns are
predicted classes. The diagonal is correct; off-diagonal cells are specific
mistakes. It tells you *which* classes get confused, which a single accuracy
number hides.

**Accuracy, precision, recall, F1.**
- Accuracy = correct / total. Misleading when classes are imbalanced.
- Precision = of the rows I called class C, how many really were C? (High
  precision = few false alarms.)
- Recall = of the rows that really were C, how many did I find? (High recall =
  few misses.)
- F1 = harmonic mean of precision and recall — one number balancing both.
- **Macro** average weights each class equally; **weighted** average weights by
  class size. On balanced data they nearly coincide; we report both.

**Overfitting.** Learning the training data too specifically — including its
noise — so performance drops on new data. For the tree, the controls are
`max_depth` (limits how many splits a path may take) and `min_samples_leaf`
(requires each leaf to represent a minimum number of flowers). For Logistic
Regression the control is regularisation strength `C`.

## 2. Ten oral assessment questions

**Q1. Why does the notebook remove a duplicate row before splitting?**
Because the same four measurements appear twice with the same label. If those
copies straddled the split, the model would be tested on a row it effectively
memorised — leakage that inflates the score. Removing it (150 → 149 rows) means
no identical observation can cross the boundary.

**Q2. Why is the split stratified, and what does it change here?**
Stratification keeps class proportions equal on both sides. With 149 rows and
three classes we get 119 train / 30 test, containing exactly 10 of each species
in test. A plain split could under-represent *virginica* and make the metric
noisy or even undefined for that class.

**Q3. Where exactly is the scaler fitted, and why does that matter?**
Inside `Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression())])`.
`Pipeline.fit` fits the scaler on the training fold only; `predict` reuses those
stored μ and σ. A test asserts `scaler.mean_` equals the training mean and
differs from both the test mean and the full-data mean.

**Q4. Why is there no scaler in the decision tree pipeline?**
Trees split on inequality thresholds. Standardisation is a monotonic
transformation, so it cannot change which side of a threshold a value falls on;
the same splits remain available. Adding a scaler would change nothing except
add complexity — so the pipeline deliberately omits it, and a test asserts the
step list has no `scaler`.

**Q5. What are the steps of the split, and when is the test set first touched?**
Load → remove duplicates → stratified 80/20 split → explore/EDA → build
pipelines → baseline → tune with 5-fold CV on training data → refit on the full
training set → evaluate once on the 30 test rows → export artifacts. The test
set's first and only appearance is the evaluation section.

**Q6. What does `C` mean, and how was it chosen?**
`C` is the inverse L2 regularisation strength: large `C` = weak penalty (fits
training data closely), small `C` = strong penalty (simpler, smoother
boundaries). A bounded grid (0.01, 0.1, 1, 10, 100) was scored with 5-fold
stratified CV using macro F1 on the training set; `C = 1.0` won with CV macro
F1 0.9629. The test set was not consulted.

**Q7. What are Gini impurity and recursive partitioning?**
Gini impurity for a node with class proportions p_i is `1 − Σ p_i²` — zero for
a pure node, maximal for an even mix. The tree greedily tries feature/threshold
pairs, picks the split that most reduces impurity (weighted over children), and
recurses into each child until a stopping rule applies. Our tree stopped at
`max_depth=3`, `min_samples_leaf=4` — selected by CV, not intuition.

**Q8. Explain precision, recall and F1 concretely for this problem.**
Take "versicolor". Precision = of the flowers predicted versicolor, the share
that really were versicolor (penalises false alarms). Recall = of the actual
versicolor flowers, the share the model found (penalises misses). F1 balances
them. Macro F1 averages the three per-class F1s equally; weighted F1 weights by
class size. Since Iris is nearly balanced, the two are close here.

**Q9. What did the models actually score, and is one "better"?**
Held-out test (n = 30): baseline 0.333 accuracy / 0.167 macro F1; Logistic
Regression 0.933 / 0.933; Decision Tree 0.967 / 0.967. Under 5-fold CV the order
reverses (LR 0.9629 vs tree 0.9376 macro F1). One test error is worth 3.3
percentage points at n = 30, and versicolor/virginica genuinely overlap, so the
honest conclusion is "both are strong and effectively tied; the evidence does
not establish a winner".

**Q10. What are the main limitations and what would you do next?**
Small curated dataset (149 rows), no missing values or label noise, three
classes with biological overlap; two-feature boundary plots are projections,
not the four-feature surface; `predict_proba` is uncalibrated. Next steps would
be repeated stratified CV or a learning curve to quantify variance, probability
calibration (`CalibratedClassifierCV`), and validating on a separate, messier
dataset before claiming real-world performance.

## 3. Key implementation decisions in plain English

| Decision | Reason |
|---|---|
| Duplicates removed before splitting | stops the same flower appearing in train and test |
| Stratified split, seed 42 | stable class proportions; reproducible |
| Scaler inside `Pipeline` | leakage is impossible by construction |
| Tree pipeline without scaler | scaling cannot affect order-based splits |
| Macro F1 for model selection | treats the three species equally |
| Bounded hyperparameter grids | tiny dataset; deep tuning would overfit the CV estimate |
| Two-feature models for boundaries | visual illustration only, never reported as the main result |
| Separate CV and test metrics in the tables | stability vs generalisation are different questions |
| `predict_species()` validates input | bad input fails with a clear message instead of a silent wrong answer |