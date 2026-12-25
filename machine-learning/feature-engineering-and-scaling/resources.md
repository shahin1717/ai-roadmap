# Resources: Feature Engineering and Scaling

Titles, authors, chapter pointers, and free links only.

## Read

| Source | Where to look | Covers |
|---|---|---|
| Kuhn and Johnson, *Feature Engineering and Selection* ([free from the authors](https://feat.engineering/)) | Chapter 6 (numeric predictors), chapter 7 (interactions), chapter 10 (feature selection overview) | Transforms, splines, binning and selection in much more depth |
| James, Witten, Hastie, Tibshirani and Taylor, *An Introduction to Statistical Learning with Applications in Python* ([free from the authors](https://www.statlearning.com/)) | 3.3 (interactions and categories), 6.1 (subset selection), 7.2 (step functions), 7.4 (regression splines) | Binning, splines and choosing features |
| Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning*, 2nd ed. ([free from the authors](https://hastie.su.domains/ElemStatLearn/)) | 5.2 (piecewise polynomials and splines), 7.10.2 (wrong and right ways to cross-validate with selection) | A more advanced treatment |

## Look up

- scikit-learn user guide: [preprocessing](https://scikit-learn.org/stable/modules/preprocessing.html) (scalers, power and quantile transforms, discretization, splines, custom transformers).
- scikit-learn user guide: [feature selection](https://scikit-learn.org/stable/modules/feature_selection.html) and [permutation importance](https://scikit-learn.org/stable/modules/permutation_importance.html).
- scikit-learn user guide: [pipelines and composite estimators](https://scikit-learn.org/stable/modules/compose.html), including transforming the target.
- scikit-learn reference: [`PowerTransformer`](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.PowerTransformer.html), [`RobustScaler`](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.RobustScaler.html) and [`FunctionTransformer`](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.FunctionTransformer.html).
- pandas user guide: [group by](https://pandas.pydata.org/docs/user_guide/groupby.html), [windowing](https://pandas.pydata.org/docs/user_guide/window.html) and [time series](https://pandas.pydata.org/docs/user_guide/timeseries.html).

## Try

- scikit-learn example: [compare the effect of different scalers on data with outliers](https://scikit-learn.org/stable/auto_examples/preprocessing/plot_all_scaling.html).
- scikit-learn example: [importance of feature scaling](https://scikit-learn.org/stable/auto_examples/preprocessing/plot_scaling_importance.html).
- scikit-learn example: [map data to a normal distribution](https://scikit-learn.org/stable/auto_examples/preprocessing/plot_map_data_to_normal.html).
- scikit-learn example: [time-related feature engineering](https://scikit-learn.org/stable/auto_examples/applications/plot_cyclical_feature_engineering.html).

## Where this topic is used later

- [Data visualization](../data-visualization/README.md)
- [Support vector machines](../support-vector-machines/README.md)
- [Explainability and error analysis](../explainability-and-error-analysis/README.md)
- [Neural network basics](../../deep-learning/neural-network-basics/README.md)
