# Resources: Imbalanced Data

Titles, authors, chapter pointers, and free links only.

## Read

| Source | Where to look | Covers |
|---|---|---|
| James, Witten, Hastie, Tibshirani and Taylor, *An Introduction to Statistical Learning with Applications in Python* ([free from the authors](https://www.statlearning.com/)) | 4.4.2 (thresholds, sensitivity, specificity and the ROC curve), 5.1 (cross-validation) | Why the 0.5 threshold is a choice |
| Charles Elkan, *The Foundations of Cost-Sensitive Learning*, 2001 ([author's copy](https://cseweb.ucsd.edu/~elkan/rescale.pdf)) | Sections 1 to 3 | Thresholds from costs, and probabilities under a new base rate |
| Gary King and Langche Zeng, *Logistic Regression in Rare Events Data*, 2001 ([author's copy](https://gking.harvard.edu/files/0s.pdf)) | 4.1 (prior correction), 4.2 (weighting) | Sampling on the outcome and undoing it |
| Chawla, Bowyer, Hall and Kegelmeyer, *SMOTE: Synthetic Minority Over-sampling Technique*, 2002 ([arXiv](https://arxiv.org/abs/1106.1813)) | The description of the algorithm and the experiments | Where SMOTE comes from |
| Saito and Rehmsmeier, *The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets*, 2015 ([PLOS ONE](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0118432)) | The whole article | Metrics for rare positives |
| van den Goorbergh, van Smeden, Timmerman and Van Calster, *The harm of class imbalance corrections for risk prediction models*, 2022 ([arXiv](https://arxiv.org/abs/2202.09101)) | Simulation and case study | What resampling does to the probabilities of logistic regression |
| Google, Machine Learning Crash Course | [Class-imbalanced datasets](https://developers.google.com/machine-learning/crash-course/overfitting/imbalanced-datasets), [thresholds](https://developers.google.com/machine-learning/crash-course/classification/thresholding) | A short second explanation |

## Look up

- scikit-learn user guide: [tuning the decision threshold](https://scikit-learn.org/stable/modules/classification_threshold.html) and [novelty and outlier detection](https://scikit-learn.org/stable/modules/outlier_detection.html).
- scikit-learn reference: [`TunedThresholdClassifierCV`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TunedThresholdClassifierCV.html), [`compute_class_weight`](https://scikit-learn.org/stable/modules/generated/sklearn.utils.class_weight.compute_class_weight.html), [`LogisticRegression`](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html), [`balanced_accuracy_score`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.balanced_accuracy_score.html) and [`average_precision_score`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html).
- imbalanced-learn user guide: [over-sampling](https://imbalanced-learn.org/stable/over_sampling.html), [under-sampling](https://imbalanced-learn.org/stable/under_sampling.html) and [common pitfalls](https://imbalanced-learn.org/stable/common_pitfalls.html).

## Try

- scikit-learn example: [post-tuning the decision threshold for cost-sensitive learning](https://scikit-learn.org/stable/auto_examples/model_selection/plot_cost_sensitive_learning.html).

## Where this topic is used later

- [Support vector machines](../support-vector-machines/README.md)
- [Gradient boosting](../gradient-boosting/README.md)
- [Explainability and error analysis](../explainability-and-error-analysis/README.md)
- [MLOps](../../deep-learning/mlops/README.md)
