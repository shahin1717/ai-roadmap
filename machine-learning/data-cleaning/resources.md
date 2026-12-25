# Resources: Data Cleaning

Titles, authors, chapter pointers, and free links only.

## Read

| Source | Where to look | Covers |
|---|---|---|
| Wes McKinney, *Python for Data Analysis*, 3rd ed. ([free from the author](https://wesmckinney.com/book/)) | [Chapter 7, Data Cleaning and Preparation](https://wesmckinney.com/book/data-cleaning): 7.1 (missing data), 7.2 (duplicates, mapping, outliers), 7.4 (strings) | The pandas side of this topic |
| Stef van Buuren, *Flexible Imputation of Missing Data*, 2nd ed. ([free online](https://stefvanbuuren.name/fimd/)) | 1.2 (MCAR, MAR and MNAR), 1.3 (simple fixes and their faults), 1.4 (multiple imputation) | Why values are missing, in more depth |
| NIST/SEMATECH, *e-Handbook of Statistical Methods* | [1.3.5.17, detection of outliers](https://www.itl.nist.gov/div898/handbook/eda/section3/eda35h.htm) | The modified z-score and why ordinary z-scores mislead in small samples |
| Hadley Wickham, *Tidy Data* ([author's copy](https://vita.had.co.nz/papers/tidy-data.pdf)) | section 3, tidying messy datasets | What a well-shaped table looks like |
| James, Witten, Hastie, Tibshirani and Taylor, *An Introduction to Statistical Learning with Applications in Python* ([free from the authors](https://www.statlearning.com/)) | 3.3 (qualitative predictors, outliers) | Categories and outliers in regression |
| Google, Machine Learning Crash Course | [Numerical data](https://developers.google.com/machine-learning/crash-course/numerical-data) and [categorical data](https://developers.google.com/machine-learning/crash-course/categorical-data) | A short second explanation |

## Look up

- pandas user guide: [working with missing data](https://pandas.pydata.org/docs/user_guide/missing_data.html), [working with text data](https://pandas.pydata.org/docs/user_guide/text.html) and [duplicate labels and rows](https://pandas.pydata.org/docs/user_guide/indexing.html#duplicate-data).
- pandas reference: [`to_datetime`](https://pandas.pydata.org/docs/reference/api/pandas.to_datetime.html) and [`to_numeric`](https://pandas.pydata.org/docs/reference/api/pandas.to_numeric.html).
- scikit-learn user guide: [imputation of missing values](https://scikit-learn.org/stable/modules/impute.html), [encoding categorical features](https://scikit-learn.org/stable/modules/preprocessing.html#encoding-categorical-features) and [target encoder](https://scikit-learn.org/stable/modules/preprocessing.html#target-encoder).
- scikit-learn reference: [`TargetEncoder`](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.TargetEncoder.html), [`IterativeImputer`](https://scikit-learn.org/stable/modules/generated/sklearn.impute.IterativeImputer.html) and [`HuberRegressor`](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.HuberRegressor.html).

## Try

- scikit-learn example: [imputing missing values before building an estimator](https://scikit-learn.org/stable/auto_examples/impute/plot_missing_values.html).
- scikit-learn example: [the internal cross-fitting of the target encoder](https://scikit-learn.org/stable/auto_examples/preprocessing/plot_target_encoder_cross_val.html).
- scikit-learn example: [`HuberRegressor` and ridge on data with strong outliers](https://scikit-learn.org/stable/auto_examples/linear_model/plot_huber_vs_ridge.html).

## Where this topic is used later

- [Feature engineering and scaling](../feature-engineering-and-scaling/README.md)
- [Data visualization](../data-visualization/README.md)
- [Explainability and error analysis](../explainability-and-error-analysis/README.md)
- [MLOps](../../deep-learning/mlops/README.md)
