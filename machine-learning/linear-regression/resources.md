# Resources: Linear Regression

Titles, authors, chapter pointers, and free links only.

## Read

| Source | Where to look | Covers |
|---|---|---|
| James, Witten, Hastie, Tibshirani and Taylor, *An Introduction to Statistical Learning with Applications in Python* ([free from the authors](https://www.statlearning.com/)) | 3.1 and 3.2 (simple and multiple regression), 3.3 (categories, interactions, potential problems), 3.6 (lab), 7.1 (polynomial regression) | Most of this topic, with more statistics |
| Deisenroth, Faisal and Ong, *Mathematics for Machine Learning* ([free online](https://mml-book.com/)) | 9.1 (problem formulation), 9.2 (parameter estimation), 9.4 (maximum likelihood as orthogonal projection) | The probabilistic and geometric views |
| Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning*, 2nd ed. ([free from the authors](https://hastie.su.domains/ElemStatLearn/)) | 3.2 (linear regression models and least squares) | A more advanced treatment |
| Google, Machine Learning Crash Course | [Linear regression](https://developers.google.com/machine-learning/crash-course/linear-regression) | A short second explanation of the model, loss and gradient descent |
| NIST/SEMATECH, *e-Handbook of Statistical Methods* | [4.4.4: how to tell if a model fits the data](https://www.itl.nist.gov/div898/handbook/pmd/section4/pmd44.htm) | Residual plots and what their shapes mean |

## Look up

- scikit-learn user guide: [linear models](https://scikit-learn.org/stable/modules/linear_model.html), [preprocessing](https://scikit-learn.org/stable/modules/preprocessing.html) (scaling, one-hot encoding, polynomial features) and [pipelines and column transformers](https://scikit-learn.org/stable/modules/compose.html).
- scikit-learn reference: [`LinearRegression`](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html) and [`r2_score`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.r2_score.html).
- NumPy: [`linalg.lstsq`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html).

## Try

- scikit-learn example: [common pitfalls in the interpretation of coefficients of linear models](https://scikit-learn.org/stable/auto_examples/inspection/plot_linear_model_coefficient_interpretation.html).
- scikit-learn example: [underfitting versus overfitting](https://scikit-learn.org/stable/auto_examples/model_selection/plot_underfitting_overfitting.html).
- scikit-learn example: [transforming the target in regression](https://scikit-learn.org/stable/auto_examples/compose/plot_transformed_target.html).
- Brown University, *Seeing Theory*: [regression analysis](https://seeing-theory.brown.edu/regression-analysis/index.html), with points you can drag.

## Where this topic is used later

- [Regularization and hyperparameter tuning](../regularization-and-hyperparameter-tuning/README.md)
- [Logistic regression and naive Bayes](../logistic-regression-and-naive-bayes/README.md)
- [Feature engineering and scaling](../feature-engineering-and-scaling/README.md)
- [Neural network basics](../../deep-learning/neural-network-basics/README.md)
