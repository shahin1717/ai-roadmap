# Solutions: Gradient Boosting

Back to the [problems](problems.md) and the [topic](../README.md). Run the code for problems 6 to 10 after the data block of the same problem; problem 7 continues from the code of problem 6.

## 1. One round

The mean is 45 and the residuals are $-25, -15, 5, 35$. The three stumps:

| Split | Left mean | Right mean | Squared error left after a full step |
|---|---|---|---|
| after 1 part | -25 | 8.33 | 1266.7 |
| after 2 parts | -20 | 20 | 500 |
| after 3 parts | -11.67 | 35 | 466.7 |

The split after 3 parts wins. Half of its answer is $-5.83$ for the first three rows and $+17.5$ for the last, so the predictions are $39.17, 39.17, 39.17, 62.5$ and the residuals $-19.17, -9.17, 10.83, 17.5$. The mean squared error falls from $2100/4 = 525$ to $875/4 = 218.75$.

## 2. Small steps

The tree answers with the residual itself, and we keep a tenth of it. So the residual is multiplied by $0.9$ every round: $36$, $32.4$ and in general $40 \cdot 0.9^m$. It is below 1 when $0.9^m < 1/40$, that is $m > \ln 40 / \ln(1/0.9) = 35.01$, so after 36 rounds. With a learning rate of 1 the residual is 0 after one round: the row is memorized at once, noise included.

## 3. AdaBoost weights

1. $\varepsilon = 0.3$ and $\alpha = \tfrac12 \ln(7/3) = 0.424$, so $e^{\alpha} = \sqrt{7/3} = 1.528$. A wrong row becomes $0.1528$ and a right row $0.1/1.528 = 0.0655$. The total is $3 \times 0.1528 + 7 \times 0.0655 = 0.9165$. After rescaling, a wrong row has $1/6 = 0.167$ and a right row $1/14 = 0.0714$. The three wrong rows now hold half of the weight.
2. $\varepsilon = 1/6 + 1/14 = 0.238$ and $\alpha = \tfrac12 \ln(0.762/0.238) = 0.582$.

## 4. Pseudo-residuals

1. Squared error: $F_0 = 10.5$ (the mean) and $r = -7.5, -6.5, -5.5, 19.5$. Absolute error: $F_0 = 4.5$ (the median) and $r = -1, -1, 1, 1$. With squared error the value 30 dominates; with absolute error it counts like any other row above the median.
2. The share of positives is $0.4$, so $F_0 = \ln(0.4/0.6) = -0.405$, $p = 0.4$ and $r = 0.6, -0.4, -0.4, -0.4, 0.6$.
3. $v = (0.6 + 0.6) / (2 \times 0.4 \times 0.6) = 2.5$. The log-odds become $-0.405 + 0.1 \times 2.5 = -0.155$, a probability of $0.461$.

## 5. Gain

1. $g_i = F - y_i = 4, 2, -1, -5, -5$ and $h_i = 1$. The parent has $G = -5$, $H = 5$, with $G^2/(H + 1) = 25/6 = 4.17$.
2. After row 2: $G_L = 6, H_L = 2$ gives $36/3 = 12$, and $G_R = -11, H_R = 3$ gives $121/4 = 30.25$. The gain is $\tfrac12 (12 + 30.25 - 4.17) = 19.04$. After row 3: $25/4 + 100/3 = 39.58$, gain $\tfrac12 (39.58 - 4.17) = 17.71$. The split after row 2 is better.
3. $-G_L/(H_L + 1) = -2$ and $-G_R/(H_R + 1) = 2.75$.
4. For $\gamma \ge 19.04$ the better of the two no longer has a positive gain.

## 6. Absolute error from scratch

```python
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor


def boost_absolute(X, y, X_new, rounds=100, rate=0.1, depth=3):
    shared = np.random.RandomState(0)
    start = np.median(y)
    F, F_new = np.full(len(y), start), np.full(len(X_new), start)
    for _ in range(rounds):
        tree = DecisionTreeRegressor(max_depth=depth, random_state=shared).fit(X, np.sign(y - F))
        leaf = tree.apply(X)
        values = np.zeros(tree.tree_.node_count)
        for j in np.unique(leaf):
            values[j] = np.median((y - F)[leaf == j])
        F += rate * values[leaf]
        F_new += rate * values[tree.apply(X_new)]
    return F_new


mine = boost_absolute(X, y, X_new)
absolute = GradientBoostingRegressor(loss="absolute_error", random_state=0).fit(X, y).predict(X_new)
squared = GradientBoostingRegressor(random_state=0).fit(X, y).predict(X_new)
for name, p in [("mine", mine), ("library, absolute", absolute), ("library, squared", squared)]:
    print(f"{name:18s} MAE {np.mean(np.abs(y_new - p)):.2f}")
print(f"largest difference mine vs library: {np.abs(mine - absolute).max():.1f}")
```

```text
mine               MAE 11.66
library, absolute  MAE 11.62
library, squared   MAE 15.98
largest difference mine vs library: 13.0
```

The two absolute-error models score almost the same, and both are far better than squared error, which chases the typing mistakes. The new appointments contain such mistakes too, so no model gets close to zero. The predictions do not match row by row. The tree targets are only $-1$, $0$ and $+1$, so many splits tie exactly, and the two programs can break ties differently. They also need not agree on the median of an even number of values (`np.median` averages the two middle ones). Different trees early on lead to different residuals afterwards.

## 7. Rate against rounds

```python
for rate in [1.0, 0.1, 0.01]:
    model = GradientBoostingRegressor(loss="absolute_error", max_depth=2, n_estimators=1500,
                                      learning_rate=rate, random_state=0).fit(X, y)
    curve = [np.mean(np.abs(y_new - p)) for p in model.staged_predict(X_new)]
    print(f"rate {rate:4}: best MAE {min(curve):.2f} at {np.argmin(curve) + 1:4d} trees, "
          f"at 1500 trees {curve[-1]:.2f}")
```

```text
rate  1.0: best MAE 12.69 at   13 trees, at 1500 trees 12.71
rate  0.1: best MAE 11.61 at  149 trees, at 1500 trees 11.61
rate 0.01: best MAE 11.65 at 1304 trees, at 1500 trees 11.65
```

A rate of 1.0 stops improving after a handful of trees, about a minute worse than the others. Rates 0.1 and 0.01 reach nearly the same error, and 0.01 needs about nine times as many trees. Choose 0.1, with the number of trees found on validation data. The curves hardly rise afterwards: each leaf of the absolute-error loss moves by a median, which a few extreme rows cannot drag far.

## 8. Grouped rows

```python
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import GroupShuffleSplit, train_test_split

rows = np.arange(len(y))
splits = {"random": train_test_split(rows, test_size=0.25, random_state=0),
          "grouped": next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=0).split(X, y, who))}
full = GradientBoostingRegressor(n_estimators=800, random_state=0).fit(X, y)
on_new = [root_mean_squared_error(y_new, p) for p in full.staged_predict(X_new)]

for name, (fit_rows, check_rows) in splits.items():
    model = GradientBoostingRegressor(n_estimators=800, random_state=0).fit(X[fit_rows], y[fit_rows])
    curve = [root_mean_squared_error(y[check_rows], p) for p in model.staged_predict(X[check_rows])]
    k = int(np.argmin(curve)) + 1
    print(f"{name:7s} split: {k:3d} trees, validation RMSE {curve[k - 1]:.2f}, "
          f"new members {on_new[k - 1]:.2f}")
```

```text
random  split: 513 trees, validation RMSE 5.54, new members 10.57
grouped split:  55 trees, validation RMSE 8.43, new members 9.63
```

With a random split, seven of each member's eight rows are usually in training. Age and height then work as a name tag, so the trees learn each member's personal level, and the validation rows reward them for it. Later rounds look useful and the promised error is far too low. New members have new tags, and their error is much higher than promised. The grouped split asks the question the app will face. (Scoring many tree counts on `X_new`, as here, is for seeing what happens; do not choose with it.)

## 9. Stumps and interactions

```python
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import root_mean_squared_error

rng = np.random.default_rng(0)
x = rng.uniform(-1, 1, (1000, 2))
target = 10 * x[:, 0] * x[:, 1] + rng.normal(0, 0.5, 1000)
print(f"spread of the target: {target[700:].std():.2f}")
for depth in [1, 2, 3]:
    model = GradientBoostingRegressor(max_depth=depth, n_estimators=300, random_state=0)
    model.fit(x[:700], target[:700])
    print(f"depth {depth}: RMSE {root_mean_squared_error(target[700:], model.predict(x[700:])):.2f}")
```

```text
spread of the target: 3.45
depth 1: RMSE 3.57
depth 2: RMSE 1.04
depth 3: RMSE 0.72
```

The average of $x_1 x_2$ over $x_2$ is zero for every value of $x_1$, and the other way round. A sum of one-feature functions can capture only those averages, so stumps do no better than a constant. More trees cannot help. Depth 2 lets a tree ask about $x_1$ and then, inside each branch, about $x_2$.

## 10. Honest probabilities

```python
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, log_loss

probs = {}
for name, weight in [("plain", None), ("balanced", "balanced")]:
    model = HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=4, early_stopping=True,
                                           max_iter=1000, class_weight=weight, random_state=0)
    probs[name] = model.fit(X, y).predict_proba(X_new)[:, 1]
beta = (y == 0).sum() / (y == 1).sum()
probs["corrected"] = probs["balanced"] / (probs["balanced"] + beta * (1 - probs["balanced"]))

print(f"real share {y_new.mean():.3f}, beta {beta:.1f}")
for name, p in probs.items():
    print(f"{name:9s} mean p {p.mean():.3f}  log loss {log_loss(y_new, p):.3f}  "
          f"average precision {average_precision_score(y_new, p):.3f}")
```

```text
real share 0.093, beta 10.0
plain     mean p 0.091  log loss 0.274  average precision 0.257
balanced  mean p 0.423  log loss 0.586  average precision 0.259
corrected mean p 0.088  log loss 0.274  average precision 0.259
```

The weights raised all probabilities, so their mean is far above the real share and the log loss is much worse. The ranking of the teams, which is what average precision measures, hardly changed. The correction brings the mean and the log loss back close to the plain model. If you need probabilities, use the plain model.
