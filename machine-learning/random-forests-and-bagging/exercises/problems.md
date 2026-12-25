# Exercises: Random Forests and Bagging

Ten problems, easy to harder. Do the first five on paper. For the rest you need NumPy, pandas and scikit-learn. All the data is invented. Worked answers are in [solutions.md](solutions.md); give each problem a real attempt before you open them. Back to the [topic](../README.md).

## Warm up

**1. Voters.** Each of five independent classifiers is right with probability 0.6.

1. What is the probability that the majority vote is right?
2. A sixth classifier is added and ties are broken by a fair coin. Would you expect a gain? Give your reason first, then calculate.

**2. The variance formula.** A single tree's prediction at some point has variance 9, and any two trees have correlation 0.4.

1. Find the variance of the average of 1, 9 and 100 trees.
2. What is the floor, and how many trees bring you within 0.1 of it?
3. Which lowers the variance of a 100-tree forest more: 900 extra trees, or lowering the correlation to 0.3 while the single-tree variance rises to 11?

**3. Bootstrap samples.** A training set has 4 rows.

1. What is the probability that a given row is missing from a bootstrap sample?
2. How many distinct rows does a sample hold on average?
3. A forest uses `max_samples=0.5` on a very large training set, so each tree draws $n/2$ rows with replacement. About what share of the rows does a tree see?

**4. Out-of-bag by hand.** Three regression trees are fitted on the five rows below. A dash means that the row was in that tree's bootstrap sample, so the tree may not vote on it; a number is the tree's prediction for a row it never saw.

| Row | Target | Tree A | Tree B | Tree C |
|---|---|---|---|---|
| 1 | 10 | 12 | - | 10 |
| 2 | 14 | - | 17 | - |
| 3 | 20 | 18 | 16 | 17 |
| 4 | 8 | - | - | 9 |
| 5 | 16 | 13 | 15 | - |

Compute the OOB prediction for every row and the OOB RMSE.

**5. Votes, probabilities and ranges.** A forest of five trees gives these probabilities of "faulty" for one item: 1.0, 0.45, 0.4, 0.4, 0.35.

1. What does a majority vote say, and what does scikit-learn's forest say?
2. A regression forest was trained on targets between 3 and 40. A colleague reports a prediction of 47. What do you conclude?

## Core

**6. Bagging for numbers.** A climbing gym wants to predict visitors per day.

```python
import numpy as np

def make_days(n, seed):
    rng = np.random.default_rng(seed)
    temp = rng.uniform(-5, 30, n)
    weekend = rng.integers(0, 2, n)
    rain = rng.uniform(0, 10, n)
    visitors = (60 + 35 * weekend + 4 * rain * (1 - weekend) - 1.5 * np.maximum(temp - 18, 0) ** 1.3
                + rng.normal(0, 8, n))
    return np.column_stack([temp, weekend, rain]), visitors

X, y = make_days(400, 1)
X_new, y_new = make_days(2000, 2)
```

Write bagging from scratch around `DecisionTreeRegressor` with 200 trees. Report the RMSE on the new days for one tree, for your bag, and for `RandomForestRegressor(200, max_features=1.0)`. Should the last two agree exactly?

**7. A target that keeps growing.** Weekly sales of a car wash grow over time and dip in rainy weeks.

```python
import numpy as np

rng = np.random.default_rng(4)
week = np.arange(1, 209)
rain = rng.uniform(0, 1, 208)
sales = 200 + 1.5 * week - 60 * rain + rng.normal(0, 10, 208)
X = np.column_stack([week, rain])
X_train, X_test, y_train, y_test = X[:156], X[156:], sales[:156], sales[156:]
```

1. Fit a random forest and report the test RMSE. Look at the predictions against the truth and explain.
2. Repair it without giving up the forest.

**8. Which features to offer.** A sensor company has 4 useful features among 40.

```python
import numpy as np

def make(n, seed):
    rng = np.random.default_rng(seed)
    X = rng.random((n, 40))
    y = 8 * X[:, 0] + 8 * X[:, 1] + 6 * X[:, 2] * X[:, 3] + rng.normal(0, 1.5, n)
    return X, y

X, y = make(600, 10)
X_new, y_new = make(3000, 11)
```

For `max_features` in `"sqrt"`, `0.3`, `0.6` and `1.0`, print the OOB RMSE and the RMSE on new data. Which is best? Explain why the classifier default `"sqrt"` is a poor choice here.

## Harder

**9. Ordered in time.** A kiln's gas use drifts upwards as its seals wear.

```python
import numpy as np

rng = np.random.default_rng(3)
n = 600
day = np.arange(n)
load = rng.uniform(20, 80, n)
gas = 50 + 0.8 * load + 0.05 * day + rng.normal(0, 3, n)
X = np.column_stack([day, load])
```

Train a forest on the first 500 days. Compare its OOB RMSE with its RMSE on the last 100 days. Then estimate the error with `TimeSeriesSplit(5, test_size=50)`. Which number would you have trusted?

**10. Leaking into the combiner.** Stack a random forest and a logistic regression in two ways: the combiner trained on the members' predictions for their own training rows, and on out-of-fold predictions. Use this data.

```python
import numpy as np

def make(n, seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 8))
    p = 1 / (1 + np.exp(-(X @ [1.5, -1.2, 1.0, 0.8, 0, 0, 0, 0])))
    return X, (rng.random(n) < p).astype(int)

X, y = make(500, 21)
X_new, y_new = make(5000, 22)
```

Print the combiner's weights and the accuracy on the new data for both. Explain the difference.
