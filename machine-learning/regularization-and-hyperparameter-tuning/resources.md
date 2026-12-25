# Resources: Regularization and Hyperparameter Tuning

Titles, authors, chapter pointers, and free links only.

## Read

| Source | Where to look | Covers |
|---|---|---|
| James, Witten, Hastie and Tibshirani (with Taylor for the Python edition), *An Introduction to Statistical Learning* ([free from the authors](https://www.statlearning.com/)) | Section 5.1 (cross-validation) and section 6.2 (shrinkage methods) | Ridge, lasso and choosing the strength, with pictures |
| Hastie, Tibshirani, Friedman, *The Elements of Statistical Learning*, 2nd ed. ([free from the authors](https://hastie.su.domains/ElemStatLearn/)) | Section 3.4 (shrinkage methods) and section 7.10 (cross-validation), including 7.10.2 on doing it wrong | The same ideas with more mathematics |
| scikit-learn user guide | [Linear models](https://scikit-learn.org/stable/modules/linear_model.html), [tuning hyperparameters](https://scikit-learn.org/stable/modules/grid_search.html), [validation and learning curves](https://scikit-learn.org/stable/modules/learning_curve.html) | The exact costs and the tools used here |

## Look up

- scikit-learn classes: [`Ridge`](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html), [`Lasso`](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Lasso.html), [`ElasticNet`](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.ElasticNet.html), [`GridSearchCV`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html) and [`RandomizedSearchCV`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.RandomizedSearchCV.html).
- SciPy's [`loguniform`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.loguniform.html) distribution.
- scikit-learn's [pipelines](https://scikit-learn.org/stable/modules/compose.html) and [common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html), including data leakage.

## Try

- scikit-learn examples: [nested versus non-nested cross-validation](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html), [a custom `refit` rule](https://scikit-learn.org/stable/auto_examples/model_selection/plot_grid_search_refit_callable.html) and [lasso and elastic net paths](https://scikit-learn.org/stable/auto_examples/linear_model/plot_lasso_lasso_lars_elasticnet_path.html).

## Going further

- Hui Zou and Trevor Hastie, [*Regularization and Variable Selection via the Elastic Net*](https://hastie.su.domains/Papers/B67.2%20%282005%29%20301-320%20Zou%20&%20Hastie.pdf), 2005.
- James Bergstra and Yoshua Bengio, [*Random Search for Hyper-Parameter Optimization*](https://www.jmlr.org/papers/v13/bergstra12a.html), 2012.
- Gavin Cawley and Nicola Talbot, [*On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation*](https://www.jmlr.org/papers/v11/cawley10a.html), 2010.
- Ilya Loshchilov and Frank Hutter, [*Decoupled Weight Decay Regularization*](https://arxiv.org/abs/1711.05101), the AdamW paper.
- Peter Frazier, [*A Tutorial on Bayesian Optimization*](https://arxiv.org/abs/1807.02811).
- Kevin Jamieson and Ameet Talwalkar, [*Non-stochastic Best Arm Identification and Hyperparameter Optimization*](https://proceedings.mlr.press/v51/jamieson16.html), on successive halving.

## Where this topic is used later

- [Logistic Regression and Naive Bayes](../logistic-regression-and-naive-bayes/README.md)
- [Support Vector Machines](../support-vector-machines/README.md)
- [Gradient Boosting](../gradient-boosting/README.md)
- [Regularization in deep learning](../../deep-learning/regularization/README.md)
