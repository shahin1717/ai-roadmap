# Exercises: Decision Trees

Ten problems, easy to harder, set in an invented climbing gym. Do the first six on paper. For the rest you need NumPy and scikit-learn. Worked answers are in [solutions.md](solutions.md); give each problem a real attempt before you open them. Back to the [topic](../README.md).

## Warm up

**1. Read a tree.** The gym checks used ropes. This tree was built from past inspections, with (kept, retired) counts in each leaf.

```text
falls <= 20
    yes: age_months <= 36
        yes: leaf (45, 5)
        no:  leaf (12, 18)
    no:  stiff_spot <= 0.5
        yes: leaf (6, 14)
        no:  leaf (0, 20)
```

`stiff_spot` is 1 if the inspector felt a stiff place in the rope, else 0.

1. Predict the class and the probability of "retired" for a rope with 8 falls, 50 months and no stiff spot.
2. Do the same for 30 falls, 10 months and a stiff spot.
3. How many leaves does the tree have, and what is its depth?
4. How many past ropes is the tree built from?

**2. Impurity by hand.** Compute the Gini impurity and the entropy in bits for nodes with these class counts: $(6, 2)$, $(5, 5)$, $(9, 0)$ and, with three classes, $(2, 2, 4)$.

**3. Same mistakes, different questions.** A node holds 10 kept and 10 retired ropes. Question A makes children $(7, 3)$ and $(3, 7)$. Question B makes children $(10, 6)$ and $(0, 4)$. Compute the gain of both with the error rate, with Gini and with entropy. Which does each measure prefer?

**4. The best threshold.** Seven ropes, sorted by age in months, with 1 meaning retired:

| age | 2 | 4 | 5 | 9 | 12 | 15 | 20 |
|---|---|---|---|---|---|---|---|
| retired | 0 | 0 | 1 | 0 | 1 | 1 | 1 |

Which midpoint threshold has the largest Gini gain?

## Core

**5. A regression split.** Five climbers, with years of climbing and the hardest grade they have finished (a number): $(1, 3)$, $(2, 4)$, $(3, 8)$, $(4, 9)$, $(5, 11)$. Find the threshold on years that gives the smallest sum of squared errors, the two predictions and the mean squared error. What does the tree predict for someone with 20 years?

**6. Pruning by hand.** A tree has a root with a left child A and a right child B. $R$ below is the share-weighted impurity.

| node | $R$ if it were a leaf | $R$ of its full branch | leaves in the branch |
|---|---|---|---|
| root | 0.40 | 0.10 | 5 |
| A | 0.12 | 0.02 | 3 |
| B | 0.09 | 0.08 | 2 |

Find which branch is cut first, the next `alpha` values in order (recompute after each cut), and how many leaves are left for `ccp_alpha` of 0.03 and of 0.1.

**7. Two equally good questions.** Run this and explain the output. Then say what you would do about it in a real project.

```python
import numpy as np
from sklearn.tree import DecisionTreeClassifier

X = np.array([[1, 10], [2, 20], [3, 30], [4, 40]])
y = np.array([0, 0, 1, 1])
answers = [int(DecisionTreeClassifier(random_state=s).fit(X, y).predict([[2, 35]])[0]) for s in range(10)]
print(answers)
```

**8. Grow a regression tree.** Write `best_split(X, y, min_leaf)` for a numeric target, using cumulative sums of `y` and of `y**2` so that each feature needs one sort and one sweep. Then write a recursive `grow` and `predict_one`, and check that with `max_depth=3` and `min_leaf=5` your predictions equal those of `DecisionTreeRegressor` on this data.

```python
import numpy as np

rng = np.random.default_rng(10)
X = np.column_stack([rng.uniform(5, 40, 300), rng.uniform(4, 9, 300)])      # route length (m), grade
minutes = 0.3 * X[:, 0] + 0.15 * np.maximum(X[:, 1] - 6, 0) * X[:, 0] + rng.normal(0, 1, 300)
X_train, X_new, y_train = X[:200], X[200:], minutes[:200]
```

## Harder

**9. The serial number.** Fit a fully grown tree and a tree with `min_samples_leaf=20` to the data below, with and without the `serial` column. Report the importances and the test accuracy. What does the importance of `serial` tell you about the rope?

```python
import numpy as np

rng = np.random.default_rng(3)
falls = rng.integers(0, 40, 600)
age = rng.integers(1, 72, 600)
serial = rng.integers(10_000, 99_999, 600)
retired = ((falls > 25) | (age > 48)).astype(int) ^ (rng.random(600) < 0.1)
X = np.column_stack([falls, age, serial])
```

**10. The missing product.** A rope is retired when the total energy it has absorbed is large, roughly falls times the weight of the climbers. Compare the 5-fold cross-validation accuracy of trees of depth 1, 3, 5 and unlimited, on the two raw columns and then with the product added. Explain the difference in terms of the shape of the boundary.

```python
import numpy as np

rng = np.random.default_rng(5)
falls = rng.uniform(1, 60, 500)
weight = rng.uniform(45, 105, 500)
retired = (falls * weight > 2200).astype(int)
X = np.column_stack([falls, weight])
```
