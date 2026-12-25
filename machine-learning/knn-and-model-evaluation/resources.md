# Resources: KNN and Model Evaluation

Titles, authors, chapter pointers, and free links only.

## Read

| Source | Where to look | Covers |
|---|---|---|
| James, Witten, Hastie, Tibshirani (and Taylor for the Python edition), *An Introduction to Statistical Learning* ([free from the authors](https://www.statlearning.com/)) | Section 2.2 Assessing Model Accuracy; section 5.1 Cross-Validation; in Ch. 4, the part on confusion matrices and ROC curves | Bias and variance, KNN as a classifier, splits, metrics. Start here |
| Hastie, Tibshirani, Friedman, *The Elements of Statistical Learning*, 2nd ed. ([free from the authors](https://hastie.su.domains/ElemStatLearn/)) | Sections 2.3, 2.5, 7.3, 7.10 and 13.3 | Harder: nearest neighbours in high dimensions, the decomposition, the wrong and right way to cross-validate |
| scikit-learn user guide | [Common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html) | Leakage from preprocessing, pipelines, controlling randomness |

## Look up

- scikit-learn: [nearest neighbours](https://scikit-learn.org/stable/modules/neighbors.html), [cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html) and [metrics and scoring](https://scikit-learn.org/stable/modules/model_evaluation.html).
- API pages with the exact tie, threshold and zero-division rules: [`KNeighborsClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html), [`roc_curve`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_curve.html), [`f1_score`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html), [`DummyClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.dummy.DummyClassifier.html) and [`TimeSeriesSplit`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html).

## Try

- [Visualizing cross-validation behaviour](https://scikit-learn.org/stable/auto_examples/model_selection/plot_cv_indices.html): which rows each splitter uses.
- [Nearest neighbours classification](https://scikit-learn.org/stable/auto_examples/neighbors/plot_classification.html): decision regions with both weightings.
- [ROC with several classes](https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html) and [precision-recall](https://scikit-learn.org/stable/auto_examples/model_selection/plot_precision_recall.html) examples.

## Going further

- Bates, Hastie, Tibshirani, [*Cross-validation: what does it estimate and how well does it do it?*](https://arxiv.org/abs/2104.00673): why the score describes the procedure and why simple intervals from folds are too narrow.
- Bengio and Grandvalet, [*No Unbiased Estimator of the Variance of K-Fold Cross-Validation*](https://www.jmlr.org/papers/v5/grandvalet04a.html): the reason behind the warning about the spread across folds.
- Kapoor and Narayanan, [*Leakage and the Reproducibility Crisis in ML-based Science*](https://arxiv.org/abs/2207.07048): kinds of leakage found in published work.

## Where this topic is used later

- [Regularization and Hyperparameter Tuning](../regularization-and-hyperparameter-tuning/README.md)
- [Imbalanced Data](../imbalanced-data/README.md)
- [Explainability and Error Analysis](../explainability-and-error-analysis/README.md)
