# Exercises: Regularization and Hyperparameter Tuning

Eleven problems, easy to harder. Do 1 to 8 with pencil and paper first, then check with code where you like. Worked answers are in [solutions.md](solutions.md). Give each problem a real attempt before you open them. Back to the [topic](../README.md).

Unless a problem says otherwise, $\lambda$ is the strength in the cost used in the topic: the average of half squared errors, plus $\tfrac{\lambda}{2}\sum w_j^2$ for ridge or $\lambda \sum \lvert w_j \rvert$ for lasso.

## Warm up

**1. Learned or chosen?** Say whether each is a parameter or a hyperparameter: a ridge weight; the intercept; `alpha`; `l1_ratio`; the mean that `StandardScaler` stores; the number of folds; the degree of a polynomial feature expansion.

**2. Translating the strength.** You have $n = 500$ examples.

1. Which `alpha` for `Ridge` and which for `Lasso` match $\lambda = 0.02$?
2. `ElasticNet(alpha=0.4, l1_ratio=0.25)`: what are the L1 and L2 strengths?
3. You keep `Ridge(alpha=10)` and collect twice as much data. Is each example now penalized more, less or the same?

**3. Shrink by hand.** A model has four standardized, uncorrelated features (each with mean square 1), and the weights without a penalty are $1.7$, $-0.4$, $0.9$ and $-2.2$. Give the lasso and the ridge weights for $\lambda = 0.9$. For uncorrelated features, the one-weight rules apply to each weight separately.

## Core

**4. Ridge with one feature.** The feature values are 1, 2, 3, 4, 5 and the targets 3, 4, 8, 8, 12. Compute the weight and intercept for `Ridge` alpha values 0, 1 and 10. Then check with scikit-learn.

**5. Twins.** Use the centred feature $x = (-2, -1, 0, 1, 2)$ twice, so $x_1 = x_2 = x$, with centred targets $y = (-4, -3, 1, 1, 5)$.

1. Solve $(X^\top X + \alpha I) w = X^\top y$ for $\alpha = 1$. What do you notice about the two weights?
2. For lasso, explain why $(w_1, w_2) = (1, 1)$ and $(2, 0)$ have the same cost, for any $\lambda$.
3. Fit `Lasso(alpha=0.2)` and see which split scikit-learn returns.

**6. Read the curves.** A baseline has validation MSE 40, and the noise variance is believed to be about 4. For each result, name the problem and one action.

| Case | Training MSE | Validation MSE | As examples are added |
|---|---|---|---|
| A | 1.2 | 19 | validation error still falling fast |
| B | 31 | 33 | both curves flat |
| C | 4.1 | 4.6 | both curves flat |
| D | 12 | 30 | validation error flat, gap stays wide |

**7. Count the fits.** Do not count scoring, only calls that fit a model.

1. A grid with 4 values of `alpha` and 3 of `l1_ratio`, 5 folds, `refit=True`.
2. A random search with `n_iter=40`, 10 folds, `refit=True`.
3. The search of part 1 inside nested cross-validation with 6 outer folds.

**8. One standard error.** A lasso search gave these results over `alpha`. Which `alpha` has the best score, and which does the one-standard-error rule pick?

| alpha | 0.01 | 0.03 | 0.1 | 0.3 | 1 |
|---|---|---|---|---|---|
| mean CV MSE | 8.9 | 7.4 | 6.8 | 7.1 | 9.5 |
| standard error | 0.6 | 0.5 | 0.4 | 0.4 | 0.7 |

## Stretch

**9. Find the mistakes.** This script runs and prints a good-looking number. List everything that is wrong and fix it. `X` has 500 rows and features on very different scales.

```python
X_scaled = StandardScaler().fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, random_state=0)

scores = {}
for alpha in np.linspace(0.001, 1000, 10):
    model = Ridge(alpha=alpha).fit(X_train, y_train)
    scores[alpha] = mean_squared_error(y_test, model.predict(X_test))

best = min(scores, key=scores.get)
print("expected error of my model:", scores[best])
```

**10. A penalized intercept.** Write `ridge_all(X, y, alpha)` that adds a column of ones to `X` and penalizes **every** weight, including the one on the ones column. Fit the data of problem 4 with `alpha=10`, then fit again after adding 100 to every target. How much does the prediction at $x = 3$ move? Compare with `Ridge(alpha=10)`.

**11. Nesting by hand.** Write the two loops of nested cross-validation yourself: for each outer fold, run `GridSearchCV` on the other folds and score it on the held-out one. Use the data below. Check that your five numbers equal those of `cross_val_score(search, X, y, cv=outer)`.

```python
import numpy as np
from sklearn.linear_model import Lasso
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score

rng = np.random.default_rng(3)
X = rng.standard_normal((80, 20))
y = 2 * X[:, 0] - X[:, 1] + rng.standard_normal(80)
search = GridSearchCV(Lasso(), {"alpha": np.logspace(-3, 0, 10)},
                      cv=KFold(4, shuffle=True, random_state=0),
                      scoring="neg_mean_squared_error")
outer = KFold(5, shuffle=True, random_state=1)
```
