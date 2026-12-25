# Solutions: Random Forests and Bagging

Worked answers to the [problems](problems.md). Back to the [topic](../README.md). Code under one heading runs on its own, after the data code given in the problem. Other correct solutions exist.

## 1. Voters

1. At least 3 of 5 must be right: $10 \times 0.6^3 0.4^2 + 5 \times 0.6^4 0.4 + 0.6^5 = 0.3456 + 0.2592 + 0.0778 = 0.683$.
2. No gain. The sixth voter changes something only when the five split 3 to 2, where it can turn the result into a tie, and what the coin wins and loses there cancels. With six voters, P(at least 4 right) is $15 \times 0.6^4 0.4^2 + 6 \times 0.6^5 0.4 + 0.6^6 = 0.311 + 0.187 + 0.047 = 0.544$, and half of P(exactly 3) $= 0.5 \times 20 \times 0.6^3 0.4^3 = 0.138$. The total is $0.683$, the same as with five. Odd ensembles avoid ties.

## 2. The variance formula

1. $\mathrm{Var} = 0.4 \times 9 + 0.6 \times 9 / B = 3.6 + 5.4/B$. That gives $9$, $4.2$ and $3.654$.
2. The floor is $3.6$. You need $5.4/B \le 0.1$, so $B \ge 54$.
3. With 1000 trees: $3.6 + 0.0054 = 3.605$. With correlation 0.3 and variance 11 at 100 trees: $0.3 \times 11 + 0.7 \times 11/100 = 3.377$. Lowering the correlation wins although each tree got worse.

## 3. Bootstrap samples

1. $(3/4)^4 = 81/256 = 0.316$.
2. Each row is present with probability $1 - 0.316 = 0.684$, so the sample holds $4 \times 0.684 = 2.73$ distinct rows on average.
3. A row is missed by all $n/2$ draws with probability $(1 - 1/n)^{n/2} \approx e^{-1/2} = 0.607$. A tree sees about 39% of the rows.

## 4. Out-of-bag by hand

| Row | Voters | OOB prediction | Error | Squared |
|---|---|---|---|---|
| 1 | A, C | 11 | 1 | 1 |
| 2 | B | 17 | 3 | 9 |
| 3 | A, B, C | 17 | -3 | 9 |
| 4 | C | 9 | 1 | 1 |
| 5 | A, B | 14 | -2 | 4 |

The error column is the prediction minus the target. The mean squared error is $24/5 = 4.8$, so the OOB RMSE is $\sqrt{4.8} = 2.19$.

## 5. Votes, probabilities and ranges

1. Only one tree is above 0.5, so the vote says "not faulty". The mean probability is $2.6/5 = 0.52$, so scikit-learn says "faulty".
2. It cannot come from a regression forest trained on those targets: every prediction is an average of training targets and lies between 3 and 40. Check for a different model, a different training file or a unit conversion.

## 6. Bagging for numbers

```python
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor

def rmse(a, b):
    return np.sqrt(np.mean((a - b) ** 2))

rng = np.random.default_rng(0)
preds = []
for i in range(200):
    rows = rng.integers(0, len(X), len(X))
    preds.append(DecisionTreeRegressor(random_state=i).fit(X[rows], y[rows]).predict(X_new))

one = DecisionTreeRegressor(random_state=0).fit(X, y).predict(X_new)
forest = RandomForestRegressor(200, max_features=1.0, random_state=0).fit(X, y).predict(X_new)
print(f"one tree {rmse(one, y_new):.2f}  my bag {rmse(np.mean(preds, axis=0), y_new):.2f}  forest {rmse(forest, y_new):.2f}")
```

```text
one tree 12.22  my bag 9.07  forest 9.01
```

The two bags are the same method with different random draws, so they agree closely but not exactly. The noise alone is 8, so little remains to gain.

## 7. A target that keeps growing

```python
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

def rmse(a, b):
    return np.sqrt(np.mean((a - b) ** 2))

plain = RandomForestRegressor(200, min_samples_leaf=5, random_state=0).fit(X_train, y_train)
pred = plain.predict(X_test)
print(f"forest alone   {rmse(pred, y_test):.1f}")
print(f"largest prediction {pred.max():.0f}, largest training sale {y_train.max():.0f}, largest test sale {y_test.max():.0f}")

trend = LinearRegression().fit(X_train[:, :1], y_train)
rest = y_train - trend.predict(X_train[:, :1])
on_rest = RandomForestRegressor(200, min_samples_leaf=5, random_state=0).fit(X_train[:, 1:], rest)
fixed = trend.predict(X_test[:, :1]) + on_rest.predict(X_test[:, 1:])
print(f"trend + forest {rmse(fixed, y_test):.1f}")
```

```text
forest alone   53.7
largest prediction 400, largest training sale 417, largest test sale 490
trend + forest 12.3
```

The forest cannot go above what it saw, so it falls further behind as sales grow. A line carries the trend, and the forest models what is left, which stays in a fixed range. The noise is 10, so 12 is close to the limit.

## 8. Which features to offer

```python
from sklearn.ensemble import RandomForestRegressor

for mf in ["sqrt", 0.3, 0.6, 1.0]:
    f = RandomForestRegressor(200, max_features=mf, oob_score=True, random_state=0, n_jobs=2).fit(X, y)
    oob = np.sqrt(np.mean((y - f.oob_prediction_) ** 2))
    new = np.sqrt(np.mean((y_new - f.predict(X_new)) ** 2))
    print(f"{mf!s:5s} OOB {oob:.2f}  new {new:.2f}")
```

```text
sqrt  OOB 2.38  new 2.24
0.3   OOB 2.06  new 1.94
0.6   OOB 1.89  new 1.82
1.0   OOB 1.91  new 1.83
```

With `"sqrt"` each split sees 6 of 40 features, and the chance that none of the 4 useful ones is among them is about one half. Those splits are wasted on noise, so each tree has a large bias. Here `0.6` and `1.0` are level, and OOB ranks the settings the same way as the new data.

## 9. Ordered in time

```python
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit, cross_val_score

forest = RandomForestRegressor(200, min_samples_leaf=3, oob_score=True, random_state=0)
forest.fit(X[:500], gas[:500])
oob = np.sqrt(np.mean((gas[:500] - forest.oob_prediction_) ** 2))
later = np.sqrt(np.mean((gas[500:] - forest.predict(X[500:])) ** 2))
print(f"OOB {oob:.2f}   last 100 days {later:.2f}")
forest.set_params(oob_score=False)
for splits, size in [(5, 50), (3, 100)]:
    scores = cross_val_score(forest, X[:500], gas[:500], cv=TimeSeriesSplit(splits, test_size=size),
                             scoring="neg_root_mean_squared_error")
    print(f"time-ordered folds of {size:3d} days {-scores.mean():.2f}")
```

```text
OOB 3.37   last 100 days 6.04
time-ordered folds of  50 days 4.73
time-ordered folds of 100 days 5.90
```

OOB lets a tree fill in a day from its neighbours on both sides, which a forecast never can. The time-ordered folds only look forward, so their estimate is higher and nearer the truth. The 50-day folds still understate the error, because each reaches only half as far beyond its training days as the real test does. Folds of 100 days match the job and land near the measured value, at the price of less training data in the first fold.

## 10. Leaking into the combiner

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict

members = [RandomForestClassifier(200, random_state=0), LogisticRegression()]
inside = np.column_stack([m.fit(X, y).predict_proba(X)[:, 1] for m in members])
folds = np.column_stack([cross_val_predict(m, X, y, cv=5, method="predict_proba")[:, 1] for m in members])
new = np.column_stack([m.fit(X, y).predict_proba(X_new)[:, 1] for m in members])

for name, Z in [("own training rows", inside), ("out of fold", folds)]:
    judge = LogisticRegression().fit(Z, y)
    print(f"{name:18s} weights {judge.coef_[0].round(2)}  accuracy {judge.score(new, y_new):.3f}")
```

```text
own training rows  weights [8.2  0.75]  accuracy 0.778
out of fold        weights [0.32 4.37]  accuracy 0.794
```

On its own training rows the forest is nearly always right, so the combiner gives it almost all the weight. Out-of-fold predictions show how the members behave on new rows, where logistic regression is the better one here because the truth is a logistic function of the features.
