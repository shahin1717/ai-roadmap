# Resources: Random Forests and Bagging

Titles, authors, chapter pointers, and free links only.

## Read

| Source | Where to look | Covers |
|---|---|---|
| James, Witten, Hastie, Tibshirani and Taylor, *An Introduction to Statistical Learning with Applications in Python* ([free from the authors](https://www.statlearning.com/)) | 5.2 (the bootstrap), 8.2.1 (bagging), 8.2.2 (random forests), 8.3.3 (lab) | A gentle account with plots of error against the number of trees |
| Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning*, 2nd ed. ([free from the authors](https://hastie.su.domains/ElemStatLearn/)) | 8.7 (bagging), 8.8 (model averaging and stacking), chapter 15 (random forests) | Out-of-bag samples, variable importance and the correlation argument in more depth |
| Leo Breiman, *Bagging Predictors*, technical report, 1994 ([PDF](https://www.stat.berkeley.edu/~breiman/bagging.pdf)) | Whole report | The paper that introduced bagging |
| Leo Breiman, *Random Forests*, 2001 ([author's PDF](https://www.stat.berkeley.edu/~breiman/randomforest2001.pdf)) | Sections 1 to 3 (definition, theory, random features) and 11 (regression) | The original random forest, which counts votes where scikit-learn averages probabilities |
| Geurts, Ernst and Wehenkel, *Extremely randomized trees*, 2006 ([record page](https://orbi.uliege.be/handle/2268/9357)) | The algorithm and its bias and variance study | Random thresholds |

## Look up

- scikit-learn user guide: [ensembles](https://scikit-learn.org/stable/modules/ensemble.html) (forests, bagging, voting, stacking), [permutation importance](https://scikit-learn.org/stable/modules/permutation_importance.html) and [probability calibration](https://scikit-learn.org/stable/modules/calibration.html).
- scikit-learn reference: [`RandomForestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html), [`RandomForestRegressor`](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html), [`BaggingClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.BaggingClassifier.html) and [`StackingClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.StackingClassifier.html).

## Try

- scikit-learn example: [out-of-bag errors for random forests](https://scikit-learn.org/stable/auto_examples/ensemble/plot_ensemble_oob.html).
- scikit-learn example: [permutation importance against impurity importance](https://scikit-learn.org/stable/auto_examples/inspection/plot_permutation_importance.html).
- scikit-learn example: [combining predictors with stacking](https://scikit-learn.org/stable/auto_examples/ensemble/plot_stack_predictors.html).
- MLU-Explain: [random forest](https://mlu-explain.github.io/random-forest/) and [the bias-variance trade-off](https://mlu-explain.github.io/bias-variance/), with interactive pictures.
- Google, Machine Learning course on [decision forests](https://developers.google.com/machine-learning/decision-forests): a short second explanation.

## Where this topic is used later

- [Gradient boosting](../gradient-boosting/README.md)
- [Explainability and error analysis](../explainability-and-error-analysis/README.md)
