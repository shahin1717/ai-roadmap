# Solutions: Regularization and Hyperparameter Tuning

Worked answers to the [problems](problems.md). Back to the [topic](../README.md). Other correct solutions exist. Code blocks that show output run on their own unless they say otherwise.

## 1. Learned or chosen?

Parameters, learned by `fit`: the ridge weight, the intercept and the mean stored by `StandardScaler`. Hyperparameters, chosen before fitting: `alpha`, `l1_ratio` and the polynomial degree. The number of folds is a choice too, but it belongs to how you evaluate, not to the model. You do not pick it to get a better score.

## 2. Translating the strength

1. `Ridge`: $\alpha = n\lambda = 500 \times 0.02 = 10$. `Lasso`: $\alpha = \lambda = 0.02$.
2. L1 strength $\alpha\rho = 0.4 \times 0.25 = 0.1$. L2 strength $\alpha(1-\rho) = 0.3$.
3. Less. `alpha` stays at 10 while the sum of squared errors roughly doubles, so $\lambda = \alpha/n$ is halved.

## 3. Shrink by hand

Lasso moves each weight toward zero by 0.9 and stops at zero. Ridge divides each by $1 + 0.9 = 1.9$.

| Without penalty | 1.7 | -0.4 | 0.9 | -2.2 |
|---|---|---|---|---|
| Lasso | 0.8 | 0 | 0 | -1.3 |
| Ridge | 0.89 | -0.21 | 0.47 | -1.16 |

The third weight sits exactly on the threshold, so lasso sets it to zero.

## 4. Ridge with one feature

The means are $\bar x = 3$ and $\bar y = 7$. Centred: $x = (-2,-1,0,1,2)$ and $y = (-4,-3,1,1,5)$. Then $\sum x^2 = 10$ and $\sum xy = 8 + 3 + 0 + 1 + 10 = 22$. With one feature the system is $`(10 + \alpha)\, w = 22`$, and $b = 7 - 3w$.

| alpha | $w = 22 / (10 + \alpha)$ | $b$ |
|---|---|---|
| 0 | 2.2 | 0.4 |
| 1 | 2 | 1 |
| 10 | 1.1 | 3.7 |

```python
import numpy as np
from sklearn.linear_model import Ridge

X = np.arange(1, 6, dtype=float).reshape(-1, 1)
y = np.array([3, 4, 8, 8, 12], float)
for alpha in [1e-10, 1, 10]:                   # a tiny alpha stands for 0
    m = Ridge(alpha=alpha).fit(X, y)
    print(f"w {m.coef_[0]:.2f}  b {m.intercept_:.2f}")
```

```text
w 2.20  b 0.40
w 2.00  b 1.00
w 1.10  b 3.70
```

The line always passes through the point of means $(3, 7)$, whatever the penalty, because the intercept is not penalized.

## 5. Twins

1. $`X^\top X = \begin{pmatrix} 10 & 10 \\ 10 & 10 \end{pmatrix}`$ cannot be inverted, but adding $I$ can: the equations are $11 w_1 + 10 w_2 = 22$ and $10 w_1 + 11 w_2 = 22$. By symmetry $w_1 = w_2 = 22/21 \approx 1.05$. Ridge splits the weight equally.
2. The predictions are $`(w_1 + w_2)\, x`$, so both choices predict $2x$. The L1 penalty is $\lambda(\lvert 1 \rvert + \lvert 1 \rvert) = 2\lambda = \lambda(\lvert 2 \rvert + \lvert 0 \rvert)$. Equal errors plus equal penalties give equal costs. The same holds for every split with two weights of the same sign.
3. scikit-learn updates the first column first, gives it everything, and leaves nothing for the second.

```python
import numpy as np
from sklearn.linear_model import Lasso, Ridge

x = np.array([-2, -1, 0, 1, 2], float)
X = np.column_stack([x, x])
y = np.array([-4, -3, 1, 1, 5], float)
print("ridge", Ridge(alpha=1).fit(X, y).coef_.round(3))
print("lasso", Lasso(alpha=0.2).fit(X, y).coef_.round(3) + 0.0)
```

```text
ridge [1.048 1.048]
lasso [2.1 0. ]
```

Check the lasso number with soft thresholding: the mean square of $x$ is 2 and the mean of $xy$ is 4.4, so the single weight is $(4.4 - 0.2)/2 = 2.1$. The division by 2 appears because this feature is not standardized.

## 6. Read the curves

- **A:** overfitting (training error below the noise, large gap). More data is helping, so collect more; a stronger penalty also helps now.
- **B:** underfitting. The model is barely better than the baseline of 40. Weaken the penalty or add better features. More examples will not help.
- **C:** close to the noise level of 4. There is little left to gain; stop tuning.
- **D:** overfitting that more examples are not curing within this range. Try a stronger penalty or fewer features. Also check whether the validation data differ from the training data, for example because they come from a later period.

## 7. Count the fits

1. $4 \times 3 \times 5 + 1 = 61$.
2. $40 \times 10 + 1 = 401$.
3. Each outer fold runs the whole search, refit included: $6 \times 61 = 366$. Fitting the final model on all data afterwards adds another 61.

## 8. One standard error

The best mean is 6.8 at `alpha=0.1`, with standard error 0.4, so the limit is $6.8 + 0.4 = 7.2$. The candidates within it are 0.1 (6.8) and 0.3 (7.1). The rule picks the stronger penalty, `alpha=0.3`.

## 9. Find the mistakes

1. The scaler is fitted on all rows, so test rows influence the training features. Put it in a `Pipeline` and split first.
2. `alpha` is chosen by test error. Choose it by cross-validation on the training data.
3. The reported number is the best of ten test scores, so it is optimistic. Score the test set once, after choosing.
4. `np.linspace(0.001, 1000, 10)` jumps from 0.001 to about 111, skipping every value in between. Use `np.logspace`.

```python
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(0)                      # invented data to run the fix on
X = rng.standard_normal((500, 8)) * np.logspace(-2, 3, 8)
y = X @ (np.ones(8) / np.logspace(-2, 3, 8)) + 2 * rng.standard_normal(500)

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)
pipe = Pipeline([("scale", StandardScaler()), ("model", Ridge())])
search = GridSearchCV(pipe, {"model__alpha": np.logspace(-3, 3, 13)}, cv=5,
                      scoring="neg_mean_squared_error").fit(X_train, y_train)
print("cross-validation MSE:", round(float(-search.best_score_), 2))
print("test MSE:", round(float(mean_squared_error(y_test, search.predict(X_test))), 2))
```

```text
cross-validation MSE: 4.08
test MSE: 4.42
```

## 10. A penalized intercept

```python
import numpy as np
from sklearn.linear_model import Ridge

def ridge_all(X, y, alpha):
    A = np.column_stack([np.ones(len(y)), X])
    return np.linalg.solve(A.T @ A + alpha * np.eye(A.shape[1]), A.T @ y)

X = np.arange(1, 6, dtype=float).reshape(-1, 1)
y = np.array([3, 4, 8, 8, 12], float)
for shift in [0, 100]:
    b, w = ridge_all(X, y + shift, alpha=10)
    ours = Ridge(alpha=10).fit(X, y + shift).predict([[3.0]])[0]
    print(f"shift {shift:3d}: penalized intercept {b + 3 * w:6.2f}   Ridge {ours:6.2f}")
```

```text
shift   0: penalized intercept   6.01   Ridge   7.00
shift 100: penalized intercept  79.35   Ridge 107.00
```

Adding 100 to every target should add 100 to the prediction. `Ridge` does that. With a penalized intercept the prediction moves by only about 73, because the model pays for the larger level.

## 11. Nesting by hand

Run the problem's setup lines first, then:

```python
mine = []
for train, test in outer.split(X):
    search.fit(X[train], y[train])              # chooses alpha without the test rows
    mine.append(-search.score(X[test], y[test]))
theirs = -cross_val_score(search, X, y, cv=outer, scoring="neg_mean_squared_error")
print(np.round(mine, 3))
print("equal:", np.allclose(mine, theirs))
```

```text
[2.01  1.63  0.598 2.237 1.257]
equal: True
```

`search.score` uses the search's own `scoring`, so it returns the negated MSE. `cross_val_score` clones the search for each outer fold, which gives the same result as refitting it in your loop.
