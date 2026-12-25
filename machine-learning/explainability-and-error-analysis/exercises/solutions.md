# Solutions: Explainability and Error Analysis

Worked answers to the [problems](problems.md). Back to the [topic](../README.md). Code under one heading runs on its own, and other correct solutions exist. The outputs come from scikit-learn 1.9, and other versions can differ in the last digits.

## 1. Same error rate, different harm

Both groups have 200 members and 40 errors, so both have error rate $0.2$.

| Group | False alarm rate, FP / (FP + TN) | Miss rate, FN / (FN + TP) |
|---|---|---|
| under 25 | 30 / 160 = 0.19 | 10 / 40 = 0.25 |
| 25 and over | 10 / 160 = 0.06 | 30 / 40 = 0.75 |

Young members are wrongly flagged three times as often. For older members, three of every four lost books go unflagged. A single error rate hides both, and whether either is a problem depends on what a flag does to someone.

## 2. What to fix first

The error rate is $240/1500 = 0.16$. The sample shares are $36/80 = 0.45$, $20/80 = 0.25$ and $0.30$. If the unit fix removed all of its errors, the rate would fall by $0.45 \times 0.16 = 0.072$, to $0.088$. The product fix would give $0.25 \times 0.16 = 0.04$, to $0.12$. Do the unit fix first: more gain for much less work.

The estimate is rough because the shares come from 80 errors (the unit share has a 95% interval of about 0.35 to 0.56), fixes are seldom complete, and a fix can change other predictions.

## 3. Shapley by hand

| Order | A adds | B adds | C adds |
|---|---|---|---|
| A B C | 8 | 4 | 12 |
| A C B | 8 | 4 | 12 |
| B A C | 8 | 4 | 12 |
| B C A | 20 | 4 | 0 |
| C A B | 20 | 4 | 0 |
| C B A | 20 | 4 | 0 |

The averages are $\phi_A = 84/6 = 14$, $\phi_B = 24/6 = 4$ and $\phi_C = 36/6 = 6$. They add to $24 = 34 - 10$, which is efficiency. C adds 0 when it comes before A, and 12 once A is known. The value averages over orders, so C gets half of the 12 that A and C earn together. B adds 4 in every order, so its value is exactly 4.

## 4. Permutation by hand

The predictions are 0, 1, 0, 1, all correct, so the accuracy is 1. After the shuffle $x_1 = 9, 4, 8, 2$ gives predictions 1, 0, 1, 0 against targets 0, 1, 0, 1. Every one is wrong: accuracy 0, so the importance of $x_1$ is $1 - 0 = 1$. The importance of $x_2$ is exactly 0, because the model never reads it. One shuffle can be lucky or unlucky (another order could have left most rows correct), so average several.

## 5. Slices that mean nothing

```python
import numpy as np
from scipy.stats import binomtest

rng = np.random.default_rng(4)
wrong = rng.random(2000) < 0.2

miss, rates = 0, []
for part in np.split(wrong, 40):
    k = int(part.sum())
    low, high = binomtest(k, len(part)).proportion_ci(method="wilson")
    miss += not (low <= 0.2 <= high)
    rates.append(k / len(part))
print(f"intervals that miss 0.2: {miss} of 40, highest slice error rate: {max(rates):.2f}")
```

```text
intervals that miss 0.2: 4 of 40, highest slice error rate: 0.32
```

Every slice has the same true error rate. A few intervals miss it anyway, as 95% intervals should about one time in twenty, and the worst slice looks far worse than 0.2. Scan 40 slices and you will find an "outlier". Check it on new data before acting.

## 6. Find the weak slice

```python
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor, export_text

rng = np.random.default_rng(21)
n = 4000
weight = rng.uniform(0.2, 20, n)
distance = rng.uniform(1, 100, n)
fragile = (rng.random(n) < 0.2).astype(int)
night = (rng.random(n) < 0.3).astype(int)
minutes = 3 * weight + 0.2 * distance + rng.normal(0, 2, n)
minutes = minutes + rng.normal(0, 12, n) * (fragile == 1) * (night == 1)
X = np.column_stack([weight, distance, fragile, night])

model = HistGradientBoostingRegressor(max_depth=3, random_state=0).fit(X[:2000], minutes[:2000])
error = np.abs(minutes[2000:] - model.predict(X[2000:]))
finder = DecisionTreeRegressor(max_depth=2, min_samples_leaf=50, random_state=0).fit(X[2000:], error)
print(export_text(finder, feature_names=["weight", "distance", "fragile", "night"], decimals=1))
slice_ = (X[2000:, 2] == 1) & (X[2000:, 3] == 1)
print(f"fragile at night: MAE {error[slice_].mean():.1f} (n={slice_.sum()}), others {error[~slice_].mean():.1f}")
```

```text
|--- fragile <= 0.5
|   |--- distance <= 72.7
|   |   |--- value: [1.8]
|   |--- distance >  72.7
|   |   |--- value: [1.7]
|--- fragile >  0.5
|   |--- night <= 0.5
|   |   |--- value: [1.8]
|   |--- night >  0.5
|   |   |--- value: [10.6]

fragile at night: MAE 10.6 (n=127), others 1.8
```

The tree separates fragile parcels sent at night, where the miss is several times larger. The data has random noise there, with no feature that explains it, so no model can predict it from these columns. You could look for the cause (which belt, which person), collect a column for it, or give a wider interval for that slice.

## 7. Two copies of one feature

```python
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression

rng = np.random.default_rng(0)
a, b = rng.normal(size=(2, 3000))
y = 3 * a + b + rng.normal(0, 0.1, 3000)

for name, X in [("a, b", np.column_stack([a, b])), ("a, b, copy of a", np.column_stack([a, b, a]))]:
    for model in [LinearRegression(), HistGradientBoostingRegressor(random_state=0)]:
        model.fit(X[:2000], y[:2000])
        r = permutation_importance(model, X[2000:], y[2000:], scoring="neg_mean_absolute_error",
                                   n_repeats=5, random_state=0)
        print(f"{name:16s} {type(model).__name__:30s} {r.importances_mean.round(2)}")
```

```text
a, b             LinearRegression               [3.25 1.02]
a, b             HistGradientBoostingRegressor  [3.2  0.97]
a, b, copy of a  LinearRegression               [1.59 1.02 1.59]
a, b, copy of a  HistGradientBoostingRegressor  [3.2  0.97 0.  ]
```

The linear model splits the weight of $a$ equally between the two copies, so each looks much weaker than $a$ did before. In this run the boosted trees never split on the second of the two identical columns, so the copy gets zero and $a$ keeps its full score. Neither number says $a$ stopped mattering. Delete a feature only after you have refitted without it and compared scores, and check correlated partners.

## 8. The linear shortcut

With two features the sets are none, $`\{1\}`$, $`\{2\}`$ and both. Feature 1 is unknown when it takes background values, whose mean is $\bar x_1$. A linear function averages linearly, so

```math
v(\varnothing) = w_1 \bar x_1 + w_2 \bar x_2 + b, \quad v(\{1\}) = w_1 x_1 + w_2 \bar x_2 + b,
```

```math
v(\{2\}) = w_1 \bar x_1 + w_2 x_2 + b, \quad v(\{1, 2\}) = w_1 x_1 + w_2 x_2 + b.
```

The two orders give feature 1 the gains $`v(\{1\}) - v(\varnothing)`$ and $`v(\{1,2\}) - v(\{2\})`$. Both equal $w_1 (x_1 - \bar x_1)$, and so does their average. The same happens with any number of features, because adding feature $j$ changes only its own term.

```python
from math import factorial

import numpy as np


def shapley(predict, x, background):
    p = len(x)
    known = ((np.arange(2**p)[:, None] >> np.arange(p)) & 1).astype(bool)
    rows = np.where(known[:, None, :], x, background[None, :, :])
    v = predict(rows.reshape(-1, p)).reshape(2**p, -1).mean(axis=1)
    size, phi = known.sum(axis=1), np.zeros(p)
    for j in range(p):
        without = np.flatnonzero(~known[:, j])
        weight = np.array([factorial(k) * factorial(p - k - 1) for k in size[without]]) / factorial(p)
        phi[j] = weight @ (v[without + 2**j] - v[without])
    return phi


rng = np.random.default_rng(1)
background, x = rng.normal(size=(50, 4)), rng.normal(size=4)
w, b = np.array([2.0, -1.0, 0.0, 0.5]), 3.0
phi = shapley(lambda Z: Z @ w + b, x, background)
print(phi.round(3))
print((w * (x - background.mean(axis=0))).round(3))
```

```text
[ 3.599 -2.148  0.     0.196]
[ 3.599 -2.148 -0.     0.196]
```

The third feature has weight 0, so its share is 0.

## 9. An interaction that hides

```python
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

rng = np.random.default_rng(8)
x1 = rng.uniform(-1, 1, 3000)
group = rng.integers(0, 2, 3000)
y = np.where(group == 1, 2 * x1, -2 * x1) + rng.normal(0, 0.2, 3000)
X = np.column_stack([x1, group])

model = HistGradientBoostingRegressor(random_state=0).fit(X, y)
for name, rows in [("everyone", X), ("group 0", X[group == 0]), ("group 1", X[group == 1])]:
    curve = []
    for value in [-0.8, 0.0, 0.8]:
        Z = rows.copy()
        Z[:, 0] = value
        curve.append(model.predict(Z).mean())
    print(f"{name:9s} at x1 = -0.8, 0, 0.8:", np.round(curve, 2))
```

```text
everyone  at x1 = -0.8, 0, 0.8: [-0.07 -0.04  0.  ]
group 0   at x1 = -0.8, 0, 0.8: [ 1.54 -0.04 -1.62]
group 1   at x1 = -0.8, 0, 0.8: [-1.65 -0.05  1.58]
```

A reader of the first curve would say $x_1$ does nothing, although it moves every single prediction: up in one group and down in the other.

## 10. Umbrellas and a wet-floor sign

```python
import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression


def world(sign=None, n=5000, seed=2):
    rng = np.random.default_rng(seed)
    rain = (rng.random(n) < 0.3).astype(int)
    put_out = (rng.random(n) < np.where(rain == 1, 0.95, 0.05)).astype(int)
    if sign is not None:
        put_out = np.full(n, sign)                # someone forces the sign out, or away
    umbrellas = rng.poisson(1 + 6 * rain)
    return put_out.reshape(-1, 1), umbrellas


X, y = world()
model = LinearRegression().fit(X, y)
r = permutation_importance(model, *world(seed=3), scoring="r2", n_repeats=5, random_state=0)
print(f"weight {model.coef_[0]:.2f}, permutation importance in R squared {r.importances_mean[0]:.2f}")
print("mean umbrellas with the sign forced away / out:",
      round(float(world(sign=0)[1].mean()), 2), "/", round(float(world(sign=1)[1].mean()), 2))
```

```text
weight 5.25, permutation importance in R squared 1.14
mean umbrellas with the sign forced away / out: 2.82 / 2.82
```

An importance above 1 in $R^2$ means that with the sign shuffled the model does worse than predicting the average. Forcing the sign changes nothing at all, since sales in this code depend only on the rain.

For the manager: "The model leans heavily on the wet-floor sign to guess umbrella sales, because the sign tells it whether it rained. Putting the sign out on a dry day would not sell any umbrellas." The importance describes the model's use of the sign, and only the forced experiment answers what the sign causes.
