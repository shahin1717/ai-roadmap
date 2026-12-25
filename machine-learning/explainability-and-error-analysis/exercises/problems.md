# Exercises: Explainability and Error Analysis

Ten problems, easy to harder. Do the first four on paper. For the rest you need NumPy, pandas, scikit-learn and SciPy. All the data is invented. Worked answers are in [solutions.md](solutions.md); give each problem a real attempt before you open them. Back to the [topic](../README.md).

## Warm up

**1. Same error rate, different harm.** A model flags library members as likely to lose a book. Counts for two age groups:

| Group | True positives | False positives | False negatives | True negatives |
|---|---|---|---|---|
| under 25 | 30 | 30 | 10 | 130 |
| 25 and over | 10 | 10 | 30 | 150 |

For each group compute the error rate, the false alarm rate and the miss rate. Which group bears which harm?

**2. What to fix first.** A model is wrong on 240 of 1500 validation rows. You read 80 errors at random and tag them: 36 from a wrong unit in one branch's records, 20 from a product type the model has rarely seen, 24 with no visible cause. Estimate the error rate if each cause were fixed completely. The unit fix takes a day and the product fix a month. What would you do, and why is the estimate only rough?

**3. Shapley by hand.** A price model has three features, A, B and C. Its output for each set of known features is:

| Known | none | A | B | C | A, B | A, C | B, C | A, B, C |
|---|---|---|---|---|---|---|---|---|
| Output | 10 | 18 | 14 | 10 | 22 | 30 | 14 | 34 |

Compute the three Shapley values over all six orders. Check efficiency. C alone adds nothing: why is its value not zero?

**4. Permutation by hand.** A model predicts 1 when $x_1 > 5$ and ignores $x_2$. Four rows:

| $x_1$ | $x_2$ | $y$ |
|---|---|---|
| 2 | 7 | 0 |
| 9 | 1 | 1 |
| 4 | 3 | 0 |
| 8 | 9 | 1 |

What is the accuracy? A shuffle moves the $x_1$ column to $9, 4, 8, 2$. What is the accuracy now, and what is the importance? Give the importance of $x_2$ without any arithmetic. Why repeat shuffles?

## Core

**5. Slices that mean nothing.** Make 2000 predictions that are wrong at random with probability 0.2:

```python
import numpy as np

rng = np.random.default_rng(4)
wrong = rng.random(2000) < 0.2
```

Cut the rows into 40 slices of 50. For each, compute the 95% Wilson interval of the error rate. How many intervals miss 0.2? What is the highest slice error rate? What does this say about reading a long slice table?

**6. Find the weak slice.** A parcel sorter's model has a problem that is not spread evenly. Run this, then use a shallow decision tree on the absolute error to find where.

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
```

Train on the first 2000 rows and inspect the errors on the rest. Report the slice and its mean absolute error against the rest. Can any model repair it?

**7. Two copies of one feature.** Fit a linear regression and a `HistGradientBoostingRegressor` to $y = 3a + b$, where $a$ and $b$ are standard normal. Then add an exact copy of $a$ and fit again. Compare the permutation importances (MAE) before and after. Explain what each model did with the copy, and what this means for deleting "unimportant" features.

**8. The linear shortcut.** For $f(x) = w \cdot x + b$ with a background set, show on paper that with two features the interventional Shapley value of feature 1 is $w_1 (x_1 - \bar x_1)$. Then check the formula numerically for a model with four features, using a function that computes all sets.

**9. An interaction that hides.** Run this data:

```python
import numpy as np

rng = np.random.default_rng(8)
x1 = rng.uniform(-1, 1, 3000)
group = rng.integers(0, 2, 3000)
y = np.where(group == 1, 2 * x1, -2 * x1) + rng.normal(0, 0.2, 3000)
X = np.column_stack([x1, group])
```

Fit a `HistGradientBoostingRegressor`. Plot or print the partial dependence of $x_1$ and then the same average for each group separately. What would a reader of the first curve conclude?

## Harder

**10. Umbrellas and a wet-floor sign.** A café sells more umbrellas on rainy days, and on rainy days staff also put out a wet-floor sign.

```python
import numpy as np


def world(sign=None, n=5000, seed=2):
    rng = np.random.default_rng(seed)
    rain = (rng.random(n) < 0.3).astype(int)
    put_out = (rng.random(n) < np.where(rain == 1, 0.95, 0.05)).astype(int)
    if sign is not None:
        put_out = np.full(n, sign)                # someone forces the sign out, or away
    umbrellas = rng.poisson(1 + 6 * rain)
    return put_out.reshape(-1, 1), umbrellas
```

Fit a linear model that predicts umbrellas from the sign alone. What do its weight and permutation importance say? Now force the sign to 0 and to 1 with `world(sign=0)` and `world(sign=1)` and compare the mean sales. Write two sentences for the manager that separate the two results.
