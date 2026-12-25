# Solutions: Decision Trees

Worked answers to the [problems](problems.md). Back to the [topic](../README.md). Code under one heading runs on its own, and other correct solutions exist.

## 1. Read a tree

1. 8 falls is at most 20, and 50 months is not at most 36: leaf $(12, 18)$. The prediction is "retired" with probability $18/30 = 0.6$.
2. 30 falls is over 20, and `stiff_spot` is 1: leaf $(0, 20)$, "retired" with probability 1. That 1 rests on 20 ropes and is not a certainty.
3. Four leaves, depth 2.
4. The leaves hold $50 + 30 + 20 + 20 = 120$ ropes.

## 2. Impurity by hand

| counts | shares | Gini | entropy |
|---|---|---|---|
| (6, 2) | 0.75, 0.25 | 0.375 | 0.811 |
| (5, 5) | 0.5, 0.5 | 0.5 | 1 |
| (9, 0) | 1, 0 | 0 | 0 |
| (2, 2, 4) | 0.25, 0.25, 0.5 | $1 - 0.0625 - 0.0625 - 0.25 = 0.625$ | $0.5 + 0.5 + 0.5 = 1.5$ |

## 3. Same mistakes, different questions

The parent has error rate 0.5, Gini 0.5 and entropy 1. For A both children have shares 0.7 and 0.3. For B the left child has shares 0.625 and 0.375 with weight $16/20$, and the right child is pure.

| measure | weighted children A | gain A | weighted children B | gain B |
|---|---|---|---|---|
| error rate | 0.3 | 0.2 | 0.3 | 0.2 |
| Gini | 0.42 | 0.08 | $0.8 \times 0.469 = 0.375$ | 0.125 |
| entropy | 0.881 | 0.119 | $0.8 \times 0.954 = 0.764$ | 0.236 |

The error rate cannot tell them apart. Gini and entropy both prefer B, which makes one child pure.

## 4. The best threshold

The parent has 3 kept and 4 retired: Gini $0.490$.

| threshold | left | right | weighted Gini | gain |
|---|---|---|---|---|
| 3 | 1, 0 | 2, 4 | 0.381 | 0.109 |
| 4.5 | 2, 0 | 1, 4 | 0.229 | 0.261 |
| 7 | 2, 1 | 1, 3 | 0.405 | 0.085 |
| 10.5 | 3, 1 | 0, 3 | 0.214 | 0.276 |
| 13.5 | 3, 2 | 0, 2 | 0.343 | 0.147 |
| 17.5 | 3, 3 | 0, 1 | 0.429 | 0.061 |

The best is `age <= 10.5`, narrowly ahead of 4.5.

## 5. A regression split

| threshold | left mean | right mean | sum of squared errors |
|---|---|---|---|
| 1.5 | 3 | 8 | 26 |
| 2.5 | 3.5 | 9.33 | 5.17 |
| 3.5 | 5 | 10 | 16 |
| 4.5 | 6 | 11 | 26 |

The split at 2.5 predicts 3.5 and 9.33, with mean squared error $5.17/5 = 1.03$. Someone with 20 years gets 9.33 too: the tree repeats its last leaf.

## 6. Pruning by hand

The values are $(0.12 - 0.02)/2 = 0.05$ for A, $(0.09 - 0.08)/1 = 0.01$ for B and $(0.40 - 0.10)/4 = 0.075$ for the root. B is cut first, at 0.01.

The tree now has 4 leaves and $R = 0.11$, since B contributes 0.09 where it had 0.08. The root's value becomes $(0.40 - 0.11)/3 = 0.097$ and A's is still 0.05, so A is cut at 0.05. That leaves 2 leaves with $R = 0.21$, and the root's value is $0.40 - 0.21 = 0.19$.

The path is $0, 0.01, 0.05, 0.19$. With `ccp_alpha=0.03` only B is cut: 4 leaves. With 0.1, A is cut too and the root is not: 2 leaves.

## 7. Two equally good questions

```python
import numpy as np
from sklearn.tree import DecisionTreeClassifier

X = np.array([[1, 10], [2, 20], [3, 30], [4, 40]])
y = np.array([0, 0, 1, 1])
answers = [int(DecisionTreeClassifier(random_state=s).fit(X, y).predict([[2, 35]])[0]) for s in range(10)]
print(answers)
```

```text
[1, 1, 0, 0, 0, 1, 1, 1, 1, 0]
```

Both `first column <= 2.5` and `second column <= 25` separate the training rows perfectly. scikit-learn visits the features in a random order and keeps the first best one, so the seed chooses. The new row $(2, 35)$ is class 0 by the first question and class 1 by the second.

Fixing `random_state` makes the result repeatable, which you should always do. It does not tell you which question is right. For that you need more data, in particular rows where the two features disagree, or knowledge of the process.

## 8. Grow a regression tree

The sum of squared errors around the mean equals $\sum y^2 - (\sum y)^2 / n$, so two cumulative sums give it for every left part, and the totals minus them give every right part.

```python
import numpy as np
from sklearn.tree import DecisionTreeRegressor

rng = np.random.default_rng(10)
X = np.column_stack([rng.uniform(5, 40, 300), rng.uniform(4, 9, 300)])
minutes = 0.3 * X[:, 0] + 0.15 * np.maximum(X[:, 1] - 6, 0) * X[:, 0] + rng.normal(0, 1, 300)
X_train, X_new, y_train = X[:200], X[200:], minutes[:200]


def best_split(X, y, min_leaf):
    n = len(y)
    best_error, best = np.inf, None
    for j in range(X.shape[1]):
        order = np.argsort(X[:, j])
        values, target = X[order, j], y[order]
        total, total_sq = target.sum(), (target**2).sum()
        left, left_sq = np.cumsum(target)[:-1], np.cumsum(target**2)[:-1]
        n_left = np.arange(1, n)
        error = (left_sq - left**2 / n_left) + (total_sq - left_sq - (total - left) ** 2 / (n - n_left))
        allowed = (values[1:] > values[:-1] + 1e-7) & (n_left >= min_leaf) & (n - n_left >= min_leaf)
        if not allowed.any():
            continue
        error = np.where(allowed, error, np.inf)
        i = error.argmin()
        if error[i] < best_error:
            best_error, best = error[i], (j, values[i] / 2 + values[i + 1] / 2)
    return best


def grow(X, y, max_depth, min_leaf, depth=0):
    split = best_split(X, y, min_leaf) if depth < max_depth else None
    if split is None:
        return y.mean()
    j, t = split
    low = X[:, j] <= t
    return (j, t, grow(X[low], y[low], max_depth, min_leaf, depth + 1),
            grow(X[~low], y[~low], max_depth, min_leaf, depth + 1))


def predict_one(node, row):
    while isinstance(node, tuple):
        j, t, low, high = node
        node = low if row[j] <= t else high
    return node


A, B = (part.astype(np.float32).astype(float) for part in (X_train, X_new))
tree = grow(A, y_train, max_depth=3, min_leaf=5)
mine = np.array([predict_one(tree, row) for row in B])
theirs = DecisionTreeRegressor(max_depth=3, min_samples_leaf=5, random_state=0).fit(X_train, y_train).predict(X_new)
print("largest difference below 1e-9:", bool(np.abs(mine - theirs).max() < 1e-9))
```

```text
largest difference below 1e-9: True
```

A leaf here is a number and a question is a tuple, which is a little shorter than the dictionaries of the lesson.

## 9. The serial number

```python
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

rng = np.random.default_rng(3)
falls = rng.integers(0, 40, 600)
age = rng.integers(1, 72, 600)
serial = rng.integers(10_000, 99_999, 600)
retired = ((falls > 25) | (age > 48)).astype(int) ^ (rng.random(600) < 0.1)
X = np.column_stack([falls, age, serial])
X_train, X_test, y_train, y_test = train_test_split(X, retired, test_size=200, random_state=0)

for leaf in [1, 20]:
    for name, columns in [("with serial", [0, 1, 2]), ("without", [0, 1])]:
        model = DecisionTreeClassifier(min_samples_leaf=leaf, random_state=0).fit(X_train[:, columns], y_train)
        print(f"min_samples_leaf={leaf:<2d} {name:11s} test {model.score(X_test[:, columns], y_test):.3f}  "
              f"importances {model.feature_importances_.round(3).tolist()}")
```

```text
min_samples_leaf=1  with serial test 0.785  importances [0.329, 0.472, 0.199]
min_samples_leaf=1  without     test 0.825  importances [0.434, 0.566]
min_samples_leaf=20 with serial test 0.925  importances [0.426, 0.521, 0.052]
min_samples_leaf=20 without     test 0.925  importances [0.455, 0.545]
```

The full tree gives `serial` 0.20 of the importance and scores 4 points higher without it. With large leaves its importance drops to 0.05 and the accuracy is the same either way. The number says nothing about the rope: it only offers many thresholds, some of which happen to separate the surprising rows in the training set.

## 10. The missing product

```python
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier

rng = np.random.default_rng(5)
falls = rng.uniform(1, 60, 500)
weight = rng.uniform(45, 105, 500)
retired = (falls * weight > 2200).astype(int)
X = np.column_stack([falls, weight])

folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
for name, data in [("raw columns", X), ("with product", np.column_stack([X, falls * weight]))]:
    scores = [cross_val_score(DecisionTreeClassifier(max_depth=d, random_state=0), data, retired, cv=folds).mean()
              for d in [1, 3, 5, None]]
    print(f"{name:13s} depth 1, 3, 5, unlimited:", "  ".join(f"{s:.3f}" for s in scores))
```

```text
raw columns   depth 1, 3, 5, unlimited: 0.880  0.938  0.960  0.958
with product  depth 1, 3, 5, unlimited: 0.998  0.998  0.998  0.998
```

The rule `falls * weight > 2200` is a curve in the (falls, weight) plane. A tree on the raw columns can only build a staircase along it, and more depth gives smaller steps that need data in every step. With the product as a column, one threshold is the whole rule.
