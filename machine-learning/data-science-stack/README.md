# Data Science Stack

**Course:** [Machine Learning](../README.md) · **Hands-on:** [notebook.ipynb](notebook.ipynb) · **Practice:** [exercises](exercises/problems.md), [assignment](assignment.md)

A machine learning project often starts with a few files of rows and columns, which you load, join and look at before you fit any model. This topic teaches three Python tools for that work: pandas for tables, seaborn for quick pictures and scikit-learn for models.

## Learning goals

By the end of this topic you can:

- load a CSV file into a pandas DataFrame and inspect it;
- select, filter, change and sort rows and columns without the chained assignment trap;
- summarise groups with `groupby` and combine tables with a checked `merge`;
- draw four exploratory plots and say what question each one answers;
- fit a scikit-learn estimator, pass it data of the right shape, and chain steps in a `Pipeline` with a `ColumnTransformer`;
- write a small estimator of your own.

## Prerequisites

- [Python Basics](../../getting-started/python-basics/README.md): functions, dictionaries, NumPy and first Matplotlib plots.
- [CSV files](../../software-engineering/python-beyond-the-basics/README.md#6-files-csv-and-json) and [classes](../../software-engineering/object-oriented-programming/README.md#2-classes-instances-and-self).
- [Databases and SQL](../../software-engineering/databases-and-sql/README.md) helps: this page compares `groupby` and `merge` with `GROUP BY` and `JOIN`.
- Install what you need with `python -m pip install numpy pandas matplotlib seaborn scikit-learn`, or open the notebook in Colab.

The code was run with pandas 3.0 and scikit-learn 1.9, and also works on pandas 2.2 and scikit-learn 1.6. Where the output differs, the text says so. All data here are invented.

## Outline

pandas: [arrays and labels](#1-arrays-and-labels), [loading](#2-loading-and-inspecting-a-table), [selecting and changing](#3-selecting-and-changing), [groups and joins](#4-groups-joins-and-reshaping). Exploring: [four plots](#5-looking-before-modelling). scikit-learn: [estimators](#6-the-estimator-interface), [pipelines](#7-pipelines-and-mixed-columns), [your own estimator](#8-your-own-estimator). Then a [mini-project](#mini-project-from-two-files-to-a-model).

This topic owns the basics of pandas, exploring with seaborn and the scikit-learn estimator interface.

| Left for later | Where |
|---|---|
| Splits, cross-validation, leakage and metrics | [KNN and Model Evaluation](../knn-and-model-evaluation/README.md) |
| Missing values, outliers and encoding choices | [Data Cleaning](../data-cleaning/README.md) |
| Why and how to scale features | [Feature Engineering and Scaling](../feature-engineering-and-scaling/README.md) |
| Designing good charts | [Data Visualization](../data-visualization/README.md) |

## Key intuition

A table holds one **example** per row. Its columns are **features** (the inputs) and sometimes a **target** (the value to predict). The table shows which library does what. Run the code blocks on this page in order, in one notebook or script.

| Library | Usual import | Its job |
|---|---|---|
| NumPy | `import numpy as np` | arrays of numbers and fast arithmetic |
| pandas | `import pandas as pd` | labelled tables: load, clean, join, summarise |
| Matplotlib | `import matplotlib.pyplot as plt` | drawing, with control over every detail |
| seaborn | `import seaborn as sns` | statistical plots from a table, drawn with Matplotlib |
| scikit-learn | `from sklearn... import ...` | preparing data, fitting and scoring models |

### 1. Arrays and labels

pandas and scikit-learn use three NumPy ideas: the **shape** of an array, a **boolean mask** of `True` and `False` that [picks elements](../../getting-started/python-basics/README.md#72-indexing-and-slicing), and the **`axis`** that [gets summed away](../../getting-started/python-basics/README.md#76-summarising-along-an-axis). Here $`X`$ holds $`n`$ examples (rows) of $`p`$ features (columns), so its shape is $`(n, p)`$. A single row is written $`x_i`$, and the targets form a one-dimensional array $`y`$ of length $`n`$.

A pandas **Series** is a one-dimensional array with a label on every value. A **DataFrame** is a table whose columns are Series sharing the same labels, called the **index**. When pandas combines two Series, it matches values by label, not by position. This is called **alignment**.

```python
import numpy as np
import pandas as pd

X = np.array([[10, 200], [12, 180], [14, 220]])   # 3 trays: light hours, water in ml
print(X.shape, X[X[:, 0] > 11].shape, X.mean(axis=0))   # shape, masked shape, column means

monday = pd.Series([3.0, 4.0, 5.0], index=["T01", "T02", "T03"])
friday = pd.Series([6.5, 4.5, 8.0], index=["T03", "T01", "T04"])
print(friday - monday)
```

```text
(3, 2) (2, 2) [ 12. 200.]
T01    1.5
T02    NaN
T03    1.5
T04    NaN
dtype: float64
```

Tray `T03` grew 1.5 cm, although it sits third in one Series and first in the other. `T02` and `T04` were measured only once, so their result is `NaN` ("not a number"), the usual mark for a missing value in pandas. NumPy arrays would have subtracted position by position and returned three wrong numbers with no error.

**Check yourself:** (1) What is the shape of `X[:, 0]`? (2) How many rows does `monday + monday` have?

<details><summary>Answers</summary>

(1) `(3,)`, a one-dimensional array. (2) Three, one per label, each value doubled.

</details>

### 2. Loading and inspecting a table

A plant nursery records trays of seedlings. To keep this page self-contained, the CSV text lives in a string, and `io.StringIO` lets pandas read it like a file. With a real file you pass its path instead.

```python
import io

csv_text = """tray,bench,variety,sown,light_h,water_ml,height_cm
T01,A,basil,2030-03-01,10,200,6.0
T02,A,chili,2030-03-01,12,180,4.0
T03,B,basil,2030-03-03,14,220,8.5
T04,B,mint,2030-03-03,10,250,5.0
T05,C,chili,2030-03-08,12,150,
T06,C,basil,2030-03-08,8,210,5.0
T07,A,mint,2030-03-10,14,240,7.5
T08,D,mint,2030-03-10,12,230,6.0
"""
trays = pd.read_csv(io.StringIO(csv_text), parse_dates=["sown"])
print(trays.head(3))
print(trays[["water_ml", "height_cm"]].describe().T.round(1))
print(trays["variety"].value_counts())
missing = trays.isna().sum()
print(missing[missing > 0])
```

```text
  tray bench variety       sown  light_h  water_ml  height_cm
0  T01     A   basil 2030-03-01       10       200        6.0
1  T02     A   chili 2030-03-01       12       180        4.0
2  T03     B   basil 2030-03-03       14       220        8.5
           count   mean   std    min    25%    50%    75%    max
water_ml     8.0  210.0  33.0  150.0  195.0  215.0  232.5  250.0
height_cm    7.0    6.0   1.6    4.0    5.0    6.0    6.8    8.5
variety
basil    3
mint     3
chili    2
Name: count, dtype: int64
height_cm    1
dtype: int64
```

The file has no row labels, so pandas numbers the rows from 0, and `head(3)` shows the first three. `describe()` summarises numeric columns (`.T` puts one column per row), and `value_counts()` counts the distinct values of one column. Also run `trays.info()`: it lists each column's **dtype** (the type of its values) and how many are present, 7 of 8 for `height_cm`. Its report differs between versions: text columns are `str` in pandas 3 and `object` in pandas 2.

`count` skips missing values, `std` is the sample standard deviation, and `50%` is the median. `isna()` marks missing cells, and summing the marks counts them per column. Deciding what to do about them belongs to [Data Cleaning](../data-cleaning/README.md).

**Check yourself:** (1) Why is the `count` of `height_cm` 7? (2) Why did we pick columns before `describe`?

<details><summary>Answers</summary>

(1) One cell is empty. (2) To keep the output short. Without the selection it would also summarise `light_h` and the dates.

</details>

### 3. Selecting and changing

| You write | You get |
|---|---|
| `df["a"]` | one column, as a Series |
| `df[["a", "b"]]` | several columns, as a DataFrame (note the two brackets) |
| `df[mask]` | the rows where the mask is `True` |
| `df.loc[rows, columns]` | selection by **label** (or by mask) |
| `df.iloc[rows, columns]` | selection by **position**, counted from 0 |

```python
by_id = trays.set_index("tray")                 # use the tray code as row label
print(by_id.loc["T02":"T03", ["variety", "height_cm"]])
print(by_id.iloc[1:3, [1, 5]])                  # rows 1 and 2, columns 1 and 5
print(trays[(trays["light_h"] >= 12) & (trays["variety"] != "mint")])
```

```text
     variety  height_cm
tray
T02    chili        4.0
T03    basil        8.5
     variety  height_cm
tray
T02    chili        4.0
T03    basil        8.5
  tray bench variety       sown  light_h  water_ml  height_cm
1  T02     A   chili 2030-03-01       12       180        4.0
2  T03     B   basil 2030-03-03       14       220        8.5
4  T05     C   chili 2030-03-08       12       150        NaN
```

A label slice in `loc` includes its end (`T03` is there), while a position slice in `iloc` stops before it, like a Python list. Combine masks with `&` (and), `|` (or) and `~` (not), with parentheses around each comparison. The words `and` and `or` raise an error on a Series.

#### Changing values

Assigning to a new name adds a column, and arithmetic works on whole columns. Date columns have helpers under `.dt`, and adding a `pd.Timedelta` moves a date. To change some cells, name the rows and the column in one `loc` call.

```python
plan = trays.copy()                             # work on a copy of the data
plan["water_l"] = plan["water_ml"] / 1000
plan["check_on"] = plan["sown"] + pd.Timedelta(days=21)
plan["weekday"] = plan["check_on"].dt.day_name()
plan.loc[plan["bench"] == "C", "water_ml"] += 20
print(plan.sort_values(["bench", "height_cm"], ascending=[True, False])
          [["tray", "bench", "water_ml", "check_on", "weekday", "height_cm"]].head(3))
```

```text
  tray bench  water_ml   check_on weekday  height_cm
6  T07     A       240 2030-03-31  Sunday        7.5
0  T01     A       200 2030-03-22  Friday        6.0
1  T02     A       180 2030-03-22  Friday        4.0
```

`sort_values` returns a new table with the rows reordered and keeps their index labels. Missing values go last.

Writing through two indexing steps in a row is called **chained assignment**, and it is a common trap.

```python
plan[plan["bench"] == "A"]["water_ml"] = 0      # two steps: does not work
print(plan.loc[plan["bench"] == "A", "water_ml"].tolist())
```

```text
[200, 180, 240]
```

The first step, `plan[mask]`, builds a new table. The second step writes into that temporary table, which is then thrown away. pandas 3 always uses **Copy-on-Write**: anything you get by indexing behaves as a separate copy, so no chained assignment can reach the original. The line also issues a `ChainedAssignmentError`, which despite its name is a warning and does not stop the program.

pandas 2.2 by default is less predictable. The line above also leaves `plan` unchanged there (with a `SettingWithCopyWarning` instead), but the reversed order `plan["water_ml"][mask] = 0` does change it. One `loc` call, `plan.loc[mask, "water_ml"] = 0`, works in both versions. When you take a subset that you intend to edit, write `subset = plan[mask].copy()`.

**Check yourself:** (1) Select the heights of all basil trays. (2) After `heights = trays["height_cm"]` and `heights.iloc[0] = 99` in pandas 3, what is in `trays`?

<details><summary>Answers</summary>

(1) `trays.loc[trays["variety"] == "basil", "height_cm"]`. (2) Unchanged, because `heights` behaves as a copy. In pandas 2.2 with default settings, `trays` would change too.

</details>

### 4. Groups, joins and reshaping

`groupby` does the job of SQL's [`GROUP BY`](../../software-engineering/databases-and-sql/README.md#4-summarising): split the rows by a key, compute something in each group, and put the results in one table. In **named aggregation** each argument of `agg` reads `new_name=(column, function)`.

```python
summary = trays.groupby("variety").agg(
    trays=("tray", "size"),
    measured=("height_cm", "count"),
    mean_height=("height_cm", "mean"),
)
print(summary.round(2))
```

```text
         trays  measured  mean_height
variety
basil        3         3         6.50
chili        2         1         4.00
mint         3         3         6.17
```

`size` counts rows and `count` counts present values, like `COUNT(*)` and `COUNT(height_cm)`. Chili has two trays but one height, so its mean rests on a single tray. The group keys become the index; pass `as_index=False` to keep them as a column. One difference from SQL: rows whose key is missing are dropped unless you pass `dropna=False`.

`merge` is pandas' [join](../../software-engineering/databases-and-sql/README.md#joins). `how="inner"` (the default) keeps matching keys only, and `how="left"` keeps every row of the left table. `validate="many_to_one"` states that you expect each key to appear at most once in the right table, and pandas raises `MergeError` if it does not.

```python
benches = pd.DataFrame({"bench": ["A", "B", "C"], "temp_c": [19, 23, 22]})
full = trays.merge(benches, on="bench", how="left", validate="many_to_one")
print(len(trays), len(full), len(trays.merge(benches, on="bench")))
print(full.loc[full["temp_c"].isna(), ["tray", "bench", "temp_c"]])

doubled = pd.concat([benches, benches.iloc[[0]]])      # bench A listed twice
try:
    trays.merge(doubled, on="bench", how="left", validate="many_to_one")
except pd.errors.MergeError as error:
    print("MergeError:", str(error).splitlines()[0])
```

```text
8 8 7
  tray bench  temp_c
7  T08     D     NaN
MergeError: Merge keys are not unique in right dataset; not a many-to-one merge
```

Bench D is not in `benches`, so the left join keeps tray `T08` with a missing temperature, and the inner join silently loses it. Without `validate`, the doubled bench would have repeated all three trays of bench A. Compare row counts after every merge. Unlike SQL, pandas also matches a missing key with a missing key.

A table is **tidy** when each row is one observation and each column one variable, which is what `groupby`, seaborn and scikit-learn expect. `trays.pivot_table(index="variety", columns="bench", values="height_cm")` makes a **wide** table instead, with one column of mean heights per bench, which is easier to read. `melt` turns it back.

**Check yourself:** (1) How do you keep only varieties with three or more trays? (2) Which `validate` value fits one row per key on both sides?

<details><summary>Answers</summary>

(1) Filter the result, as `HAVING` would: `summary[summary["trays"] >= 3]`. (2) `"one_to_one"`.

</details>

### 5. Looking before modelling

Eight trays are too few to see a pattern. This generator makes 300 of them from a rule we choose, plus random noise, with a [seeded generator](../../getting-started/python-basics/README.md#77-random-numbers-and-seeds) so that everyone gets the same rows. Save this as `nursery.py`:

```python
import numpy as np
import pandas as pd


def make_trays(n=300, seed=7):
    """Return two invented tables."""
    rng = np.random.default_rng(seed)
    benches = pd.DataFrame({"bench": list("ABCD"), "temp_c": [19, 23, 22, 20]})
    bench = rng.integers(0, 4, n)
    variety = rng.choice(["basil", "chili", "mint"], n)
    light = rng.integers(8, 17, n)
    water = rng.normal(210, 30, n).round()
    base = pd.Series(variety).map({"basil": 1.5, "chili": -0.5, "mint": 0.5})
    warmth = 0.3 * (benches["temp_c"].to_numpy()[bench] - 20)
    height = base + 0.4 * light + warmth + 0.01 * (water - 210) + rng.normal(0, 0.6, n)
    height = height.round(1).where(rng.random(n) >= 0.03)    # a few never measured
    trays = pd.DataFrame({"bench": benches["bench"].to_numpy()[bench], "variety": variety,
                          "light_h": light, "water_ml": water, "height_cm": height})
    return trays, benches
```

A tray without a target cannot teach or test a model, so we count and drop those rows. Then we draw four views, collected below in one image.

```python
import matplotlib.pyplot as plt
import seaborn as sns
from nursery import make_trays

trays, benches = make_trays()
data = trays.merge(benches, on="bench", how="left", validate="many_to_one")
print(data.shape, data["height_cm"].isna().sum())
data = data.dropna(subset=["height_cm"])

sns.histplot(data, x="height_cm")
plt.show()
sns.scatterplot(data, x="light_h", y="height_cm", hue="variety", style="variety",
                palette="colorblind")
plt.show()
data.boxplot(column="height_cm", by="variety", grid=False)
plt.show()
numbers = data[["light_h", "water_ml", "temp_c", "height_cm"]]
sns.heatmap(numbers.corr(), annot=True, cmap="vlag", vmin=-1, vmax=1)
plt.show()
```

```text
(300, 6) 6
```

![Four panels: a histogram of seedling heights, a scatter plot of height against light hours coloured by variety, box plots of height per variety, and a correlation heatmap](assets/four-views.png)

*Invented data. Notice the upward trend in the scatter plot and the higher box for basil.*

| Plot | Question it answers | Here |
|---|---|---|
| histogram | What values does one column take? Any odd ones? | values from about 2 to 9 cm, none impossible |
| scatter | How do two numbers move together? | more light, taller seedlings |
| box | Does a number differ between groups? | basil tends to be taller, with much overlap |
| heatmap | Which numeric columns are [correlated](../../math/probability-and-statistics/expectation-variance-and-covariance/README.md#6-covariance-and-correlation)? | light most, then temperature |

The third plot uses pandas because `sns.boxplot` in seaborn 0.13 raises a deprecation warning with Matplotlib 3.11. In a box plot the box spans the middle half of the values and the line inside is the median. Correlation measures only straight-line association, and it does not show cause.

**Check yourself:** (1) Which plot would reveal a height typed as 900? (2) A correlation is 0. Are the two columns unrelated?

<details><summary>Answers</summary>

(1) The histogram (a lonely bar far right), or the box plot. (2) Not necessarily. A U-shaped relationship can have correlation near 0.

</details>

### 6. The estimator interface

scikit-learn gives its objects the same few methods, so learning one teaches you most of the others. An object that learns from data is an **estimator**.

| Call | What it does |
|---|---|
| `Model(setting=...)` | stores your **hyperparameters** (choices you make); no data yet |
| `fit(X, y)` | learns **parameters** from data and returns the object itself |
| `predict(X)` | returns one prediction per row (models) |
| `transform(X)` | returns a changed copy of the features (**transformers**) |
| `score(X, y)` | returns one number for quality, higher is better |
| `get_params()` | returns the hyperparameters as a dictionary |

What `fit` learns is stored in attributes whose names [end in an underscore](../../software-engineering/object-oriented-programming/README.md#fit-predict-and-trailing-underscores), such as `mean_`. Before `fit` they do not exist.

`StandardScaler` is a transformer that shifts each column to mean 0 and scales it to standard deviation 1 ([why](../feature-engineering-and-scaling/README.md)). Here it is by hand and then from the library.

```python
from sklearn.preprocessing import StandardScaler

X = data[["light_h", "water_ml"]]
y = data["height_cm"]

mean, std = X.to_numpy().mean(axis=0), X.to_numpy().std(axis=0)
by_hand = (X.to_numpy() - mean) / std

scaler = StandardScaler().fit(X)                 # learns mean_ and scale_
print(scaler.mean_.round(2), scaler.scale_.round(2))
print(np.allclose(scaler.transform(X), by_hand))

from sklearn.linear_model import LinearRegression

model = LinearRegression().fit(X, y)
print(model.coef_.round(4), round(float(model.intercept_), 4))
print(model.predict(X.head(3)).round(2), round(model.score(X, y), 3))
print(model.get_params())
```

```text
[ 12.06 206.55] [ 2.64 28.35]
True
[0.388 0.013] -1.7137
[4.68 6.64 4.2 ] 0.501
{'copy_X': True, 'fit_intercept': True, 'n_jobs': None, 'positive': False, 'tol': 1e-06}
```

The end of the block shows that a model follows the same pattern (`get_params` in scikit-learn 1.6 lists no `tol`). Linear regression predicts $`\hat y_i = w \cdot x_i + b`$, a weighted sum of the features of example $`i`$ plus an **intercept** $`b`$, and picks the weights $`w`$ and $`b`$ that make the squared errors smallest ([least squares](../../math/linear-algebra/projections-and-least-squares/README.md#3-least-squares-and-fitting-models)). [Linear Regression](../linear-regression/README.md) computes these numbers from scratch.

For regression models, `score` is $`R^2`$: 1 means perfect predictions, and 0 is what you get by always predicting the mean of the true values. This score uses the same rows the model learned from, so it tends to flatter the model. Scoring on other rows comes next.

#### Shapes and held-out data

scikit-learn expects `X` with two dimensions, $`(n, p)`$, even when $`p = 1`$, and `y` with one, $`(n,)`$. The most common first error is passing a single column as a one-dimensional array. To judge a model, you also score it on rows it did not learn from: `train_test_split` sets some aside at random, and `random_state` makes the choice repeatable ([KNN and Model Evaluation](../knn-and-model-evaluation/README.md) explains splitting properly).

```python
from sklearn.model_selection import train_test_split

try:
    LinearRegression().fit(data["light_h"].to_numpy(), y)
except ValueError as error:
    print(str(error).splitlines()[0])
print(data["light_h"].shape, data[["light_h"]].shape)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)
print(X_train.shape, X_test.shape, y_train.shape)
model = LinearRegression().fit(X_train, y_train)
print(round(model.score(X_train, y_train), 3), round(model.score(X_test, y_test), 3))
```

```text
Expected 2D array, got 1D array instead:
(294,) (294, 1)
(220, 2) (74, 2) (220,)
0.477 0.573
```

The fix is two brackets, `data[["light_h"]]`, or `array.reshape(-1, 1)` for a NumPy array. Passing the Series itself raises a similar `ValueError` with different wording. The test score is higher than the training score here, which is luck of the split: another `random_state` gives other numbers. With more flexible models the training score is usually well above the test score.

**Check yourself:** (1) Is `coef_` a parameter or a hyperparameter? (2) What shape must `X` have for 50 examples and 1 feature?

<details><summary>Answers</summary>

(1) A parameter: it was learned. (2) `(50, 1)`.

</details>

### 7. Pipelines and mixed columns

`variety` is text, and a linear model needs numbers. `OneHotEncoder` turns it into one 0 or 1 column per category ([encoding choices](../data-cleaning/README.md)). A **`ColumnTransformer`** sends different columns to different transformers. A **`Pipeline`** chains steps and behaves like one estimator: `fit` fits each transformer on the training data and passes its output on, and `predict` reuses what was learned.

```python
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

features = ["light_h", "water_ml", "temp_c", "variety"]
X_train, X_test, y_train, y_test = train_test_split(
    data[features], data["height_cm"], test_size=0.25, random_state=0)

prepare = ColumnTransformer([
    ("num", StandardScaler(), ["light_h", "water_ml", "temp_c"]),
    ("cat", OneHotEncoder(handle_unknown="ignore"), ["variety"]),
])
pipe = Pipeline([("prepare", prepare), ("model", LinearRegression())])
pipe.fit(X_train, y_train)
baseline = DummyRegressor().fit(X_train, y_train)     # always predicts the mean

print(pipe.named_steps["prepare"].get_feature_names_out())
print("baseline", round(baseline.score(X_test, y_test), 3))
print("pipeline", round(pipe.score(X_test, y_test), 3))
```

```text
['num__light_h' 'num__water_ml' 'num__temp_c' 'cat__variety_basil'
 'cat__variety_chili' 'cat__variety_mint']
baseline -0.016
pipeline 0.879
```

The pipeline is far ahead of the **baseline**, the simple rule any model should beat (it scores just below 0 because its mean comes from the training rows). It does well partly because we generated the data from a weighted sum plus noise.

Keeping preparation inside the pipeline means the test rows never influence the means or the categories. Information slipping from test data into training is called [leakage](../knn-and-model-evaluation/README.md). `handle_unknown="ignore"` encodes a variety unseen in training as all zeros instead of raising an error.

**Check yourself:** (1) What happens to columns that a `ColumnTransformer` does not list? (2) How many columns does `OneHotEncoder` make for 5 categories?

<details><summary>Answers</summary>

(1) They are dropped, because the default is `remainder="drop"`. Use `remainder="passthrough"` to keep them. (2) Five, by default.

</details>

### 8. Your own estimator

The interface is a set of naming rules. Any class with `fit` and `predict` works when you call those methods yourself. scikit-learn's tools ask for a bit more, which you inherit: `BaseEstimator` supplies `get_params` and `set_params`, and `RegressorMixin` supplies `score`. The estimator below predicts the mean target of the row's group.

```python
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted


class GroupMean(RegressorMixin, BaseEstimator):
    def __init__(self, column="variety"):
        self.column = column                        # store it unchanged

    def fit(self, X, y):
        y = pd.Series(np.asarray(y), index=X.index)
        self.means_ = y.groupby(X[self.column]).mean()
        self.overall_ = y.mean()
        return self

    def predict(self, X):
        check_is_fitted(self)
        return X[self.column].map(self.means_).fillna(self.overall_).to_numpy()


group = GroupMean().fit(X_train, y_train)
print(group.get_params(), round(group.score(X_test, y_test), 3))
```

```text
{'column': 'variety'} 0.142
```

Three habits make it fit in: `__init__` only stores its arguments, `fit` returns `self`, and learned values end in `_`. A real estimator would also validate its input, as the [developer guide](https://scikit-learn.org/stable/developers/develop.html) describes.

**Check yourself:** (1) Why does `predict` call `fillna`? (2) What happens if `fit` forgets `return self`?

<details><summary>Answers</summary>

(1) A group unseen in training maps to `NaN`, so it gets the overall mean. (2) `GroupMean().fit(X, y)` returns `None`, and the next method call fails.

</details>

## Mini-project: from two files to a model

The nursery asks how tall some new trays will be after three weeks. Write the tables to a temporary folder, as if they had arrived as files, and go through every step.

```python
import tempfile
from pathlib import Path

with tempfile.TemporaryDirectory() as folder:
    for name, table in zip(["trays", "benches"], make_trays()):
        table.to_csv(Path(folder) / f"{name}.csv", index=False)
    trays = pd.read_csv(Path(folder) / "trays.csv")
    benches = pd.read_csv(Path(folder) / "benches.csv")

data = trays.merge(benches, on="bench", how="left", validate="many_to_one")
assert len(data) == len(trays) and data["temp_c"].notna().all()
data = data.dropna(subset=["height_cm"])

X_train, X_test, y_train, y_test = train_test_split(
    data[features], data["height_cm"], test_size=0.25, random_state=0)
for candidate in [DummyRegressor(), GroupMean(), pipe]:
    candidate.fit(X_train, y_train)
    miss = np.abs(candidate.predict(X_test) - y_test).mean()
    print(f"{type(candidate).__name__:14} R^2 {candidate.score(X_test, y_test):6.3f}  miss {miss:.2f} cm")
```

```text
DummyRegressor R^2 -0.016  miss 1.24 cm
GroupMean      R^2  0.142  miss 1.17 cm
Pipeline       R^2  0.879  miss 0.41 cm
```

The `miss` column is the average distance between prediction and truth, called the mean absolute error. In a real project you would choose between models with validation data and keep the test set for one final check.

## Common mistakes

- **Using `df[mask]["col"] = value`.** Write `df.loc[mask, "col"] = value`.
- **Forgetting parentheses in a filter.** `df["a"] > 1 & df["b"] < 5` is read as something else, because `&` binds tighter than `>`.
- **Comparing `std` results without checking `ddof`.** pandas divides by $`n-1`$ (`ddof=1`); NumPy and `StandardScaler` divide by $`n`$ (`ddof=0`).
- **Fitting a scaler or encoder on all the rows before splitting.** Put it in a pipeline and fit on training data.
- **Testing `x == np.nan`.** It is always `False`. Use `isna()`.

## Why this matters for AI/ML

Every later topic in this course starts from a DataFrame or an array of shape $`(n, p)`$. A join that doubles rows changes what the model learns, and often nothing raises an error, so check row counts and use `validate`.

Decision trees, support vector machines and k-nearest neighbours all offer `fit`, `predict` and `score`. You can swap the last step of a pipeline and keep the rest, and tools for [cross-validation](../knn-and-model-evaluation/README.md) and [hyperparameter search](../regularization-and-hyperparameter-tuning/README.md) accept any estimator that follows the rules.

## Summary

pandas holds labelled tables: load them, inspect them, select with `loc` and `iloc`, group, merge with `validate`, and write changes in one `loc` step. Plot before you model. A scikit-learn estimator stores hyperparameters when created, learns in `fit`, and keeps what it learned in names ending in `_`. Put preparation and model in one pipeline so that training data alone shapes them. Next comes [KNN and Model Evaluation](../knn-and-model-evaluation/README.md).

## Further reading

Free books and official documentation are listed in [resources.md](resources.md).

## Practice

- [Notebook](notebook.ipynb): the same ideas on a second invented dataset, a ferry line.

  | Lesson section | Notebook section |
  |---|---|
  | 1 to 3. Labels, inspect, select, change | 1. Arrays and labels, 2. Load and inspect, 3. Select and change |
  | 4 and 5. Tables and plots | 4. Groups, 5. Merge and reshape, 6. Four views |
  | 6 to 8. scikit-learn | 7. Estimators, 8. Shapes and splits, 9. Pipelines, 10. Your own estimator |

- [Exercises](exercises/problems.md) (with [solutions](exercises/solutions.md)): ten problems, easy to harder.
- [Assignment](assignment.md): analyse the three tables of a pottery studio and check your numbers with a script.

---

[← Previous: What Is Machine Learning](../what-is-machine-learning/README.md) | [Next: KNN and Model Evaluation →](../knn-and-model-evaluation/README.md)
