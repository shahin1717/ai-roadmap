# Resources: Decision Trees

Titles, authors, chapter pointers, and free links only.

## Read

| Source | Where to look | Covers |
|---|---|---|
| James, Witten, Hastie, Tibshirani and Taylor, *An Introduction to Statistical Learning with Applications in Python* ([free from the authors](https://www.statlearning.com/)) | 8.1 (the basics of decision trees) and 8.3 (lab) | Regression and classification trees, pruning, trees against linear models |
| Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning*, 2nd ed. ([free from the authors](https://hastie.su.domains/ElemStatLearn/)) | 9.2 (tree-based methods), 9.2.4 (categories, instability and other issues) | A more advanced treatment, with cost-complexity pruning |
| Google, Machine Learning course on decision forests | [Decision trees](https://developers.google.com/machine-learning/decision-forests/decision-trees) and [growing decision trees](https://developers.google.com/machine-learning/decision-forests/growing) | A short second explanation of splitting and overfitting |

## Look up

- scikit-learn user guide: [decision trees](https://scikit-learn.org/stable/modules/tree.html), including complexity, practical tips, missing values and pruning.
- scikit-learn reference: [`DecisionTreeClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html), [`DecisionTreeRegressor`](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeRegressor.html), [`export_text`](https://scikit-learn.org/stable/modules/generated/sklearn.tree.export_text.html) and [`plot_tree`](https://scikit-learn.org/stable/modules/generated/sklearn.tree.plot_tree.html).

## Try

- scikit-learn example: [pruning with cost-complexity](https://scikit-learn.org/stable/auto_examples/tree/plot_cost_complexity_pruning.html).
- scikit-learn example: [understanding the fitted tree structure](https://scikit-learn.org/stable/auto_examples/tree/plot_unveil_tree_structure.html).
- scikit-learn example: [permutation importance against impurity importance](https://scikit-learn.org/stable/auto_examples/inspection/plot_permutation_importance.html).
- R2D3, [a visual introduction to machine learning](https://r2d3.us/visual-intro-to-machine-learning-part-1/), an animated walk through building a tree.

## Where this topic is used later

- [Random forests and bagging](../random-forests-and-bagging/README.md)
- [Gradient boosting](../gradient-boosting/README.md)
- [Explainability and error analysis](../explainability-and-error-analysis/README.md)
