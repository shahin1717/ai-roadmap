# Resources: Data Science Stack

Titles, authors, chapter pointers, and free links only.

## Read

| Source | Where to look | Covers |
|---|---|---|
| McKinney, *Python for Data Analysis*, 3rd ed. ([free online](https://wesmckinney.com/book/)) | [Ch. 5 pandas](https://wesmckinney.com/book/pandas-basics), [6 Loading data](https://wesmckinney.com/book/accessing-data), [8 Join and reshape](https://wesmckinney.com/book/data-wrangling), [10 Groups](https://wesmckinney.com/book/data-aggregation) | Sections 1 to 4 |
| VanderPlas, *Python Data Science Handbook* ([free online](https://jakevdp.github.io/PythonDataScienceHandbook/)) | [Data Manipulation with Pandas](https://jakevdp.github.io/PythonDataScienceHandbook/03.00-introduction-to-pandas.html) and [Introducing Scikit-Learn](https://jakevdp.github.io/PythonDataScienceHandbook/05.02-introducing-scikit-learn.html) | pandas and the estimator interface |
| scikit-learn documentation | [Getting started](https://scikit-learn.org/stable/getting_started.html) | Sections 6 and 7 |
| seaborn tutorial | [Introduction](https://seaborn.pydata.org/tutorial/introduction.html), then [distributions](https://seaborn.pydata.org/tutorial/distributions.html) and [categorical data](https://seaborn.pydata.org/tutorial/categorical.html) | Section 5 |

Both books were written for earlier library versions, so where they disagree with the current documentation (chained assignment and string columns, for example), follow the documentation.

## Look up

- pandas: [10 minutes to pandas](https://pandas.pydata.org/docs/user_guide/10min.html), [indexing](https://pandas.pydata.org/docs/user_guide/indexing.html), [group by](https://pandas.pydata.org/docs/user_guide/groupby.html), [merging](https://pandas.pydata.org/docs/user_guide/merging.html), [reshaping](https://pandas.pydata.org/docs/user_guide/reshaping.html) and [time series](https://pandas.pydata.org/docs/user_guide/timeseries.html).
- pandas: the [migration guide](https://pandas.pydata.org/docs/user_guide/migration.html) explains Copy-on-Write and what changed in pandas 3.
- pandas: [comparison with SQL](https://pandas.pydata.org/docs/getting_started/comparison/comparison_with_sql.html).
- scikit-learn: [pipelines and composite estimators](https://scikit-learn.org/stable/modules/compose.html), [developing your own estimator](https://scikit-learn.org/stable/developers/develop.html) and [common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html).
- NumPy: [the absolute basics for beginners](https://numpy.org/doc/stable/user/absolute_beginners.html).

## Try

- [Column Transformer with mixed types](https://scikit-learn.org/stable/auto_examples/compose/plot_column_transformer_mixed_types.html): a runnable scikit-learn example. It downloads a data set.

## Going further

- Hadley Wickham, [*Tidy Data*](https://www.jstatsoft.org/article/view/v059i10): why one row per observation makes analysis easier. The code is in R, and the ideas carry over.
- Lars Buitinck and others, [*API design for machine learning software: experiences from the scikit-learn project*](https://arxiv.org/abs/1309.0238): the reasons behind the estimator interface.
- James, Witten, Hastie, Tibshirani and Taylor, [*An Introduction to Statistical Learning*](https://www.statlearning.com/): the Python edition is free from the authors and uses these libraries in its labs.

## Where this topic is used later

- [KNN and Model Evaluation](../knn-and-model-evaluation/README.md)
- [Data Cleaning](../data-cleaning/README.md)
- [Data Visualization](../data-visualization/README.md)
