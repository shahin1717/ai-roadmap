# Resources: Gradient Boosting

Titles, authors, chapter pointers, and free links only.

## Read

| Source | Where to look | Covers |
|---|---|---|
| James, Witten, Hastie, Tibshirani and Taylor, *An Introduction to Statistical Learning with Applications in Python* ([free from the authors](https://www.statlearning.com/)) | 8.2 (the ensemble methods, including boosting) | A first, gentle account of boosting next to bagging and forests |
| Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning*, 2nd ed. ([free from the authors](https://hastie.su.domains/ElemStatLearn/)) | 10.1 and 10.4 (AdaBoost, exponential loss), 10.9 to 10.12 (boosting trees, gradient boosting, tree size, shrinkage, subsampling) | The mathematics of this topic in more depth |
| Google, Machine Learning, Decision Forests | [Gradient boosted decision trees](https://developers.google.com/machine-learning/decision-forests/intro-to-gbdt) | A short second explanation with a regression example |

## Papers

| Paper | What it introduced |
|---|---|
| Friedman, Hastie and Tibshirani, [Additive logistic regression: a statistical view of boosting](https://doi.org/10.1214/aos/1016218223) (2000) | AdaBoost read as stagewise fitting of an additive model |
| Friedman, [Greedy function approximation: a gradient boosting machine](https://doi.org/10.1214/aos/1013203451) (2001) | Gradient boosting with general losses |
| Chen and Guestrin, [XGBoost: a scalable tree boosting system](https://arxiv.org/abs/1603.02754) (2016) | The regularized second-order objective and a fast system |
| Ke and others, [LightGBM: a highly efficient gradient boosting decision tree](https://papers.nips.cc/paper_files/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html) (2017) | Gradient-based row sampling and feature bundling |
| Prokhorenkova and others, [CatBoost: unbiased boosting with categorical features](https://arxiv.org/abs/1706.09516) (2018) | Ordered boosting and ordered target statistics |
| Romano, Patterson and Candès, [Conformalized quantile regression](https://arxiv.org/abs/1905.03222) (2019) | Intervals with a coverage guarantee from a calibration set |
| Grinsztajn, Oyallon and Varoquaux, [Why do tree-based models still outperform deep learning on tabular data?](https://arxiv.org/abs/2207.08815) (2022) | A benchmark of trees against neural networks on tables |

## Look up

- scikit-learn user guide: [ensembles](https://scikit-learn.org/stable/modules/ensemble.html) (gradient boosting, histogram boosting, AdaBoost).
- scikit-learn reference: [`GradientBoostingRegressor`](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.GradientBoostingRegressor.html), [`HistGradientBoostingRegressor`](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html), [`HistGradientBoostingClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html) and [`AdaBoostClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html).
- XGBoost: [introduction to boosted trees](https://xgboost.readthedocs.io/en/stable/tutorials/model.html) and [parameters](https://xgboost.readthedocs.io/en/stable/parameter.html).
- LightGBM: [features](https://lightgbm.readthedocs.io/en/stable/Features.html) and [parameters](https://lightgbm.readthedocs.io/en/stable/Parameters.html).
- CatBoost: [how categorical features become numbers](https://catboost.ai/docs/en/concepts/algorithm-main-stages_cat-to-numberic).

## Try

- scikit-learn example: [early stopping in gradient boosting](https://scikit-learn.org/stable/auto_examples/ensemble/plot_gradient_boosting_early_stopping.html).
- scikit-learn example: [shrinkage and subsampling](https://scikit-learn.org/stable/auto_examples/ensemble/plot_gradient_boosting_regularization.html).
- scikit-learn example: [categorical features](https://scikit-learn.org/stable/auto_examples/ensemble/plot_gradient_boosting_categorical.html).
- scikit-learn example: [prediction intervals with quantile loss](https://scikit-learn.org/stable/auto_examples/ensemble/plot_gradient_boosting_quantile.html).
- scikit-learn example: [monotonic constraints](https://scikit-learn.org/stable/auto_examples/ensemble/plot_monotonic_constraints.html).

## Where this topic is used later

- [Explainability and error analysis](../explainability-and-error-analysis/README.md): reading what a boosted model has learned.
