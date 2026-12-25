# Solutions: Linear Regression

Worked answers to the [problems](problems.md). Back to the [topic](../README.md). Code under one heading runs on its own, and other correct solutions exist.

## 1. A line by hand

The means are $\bar x = 2.5$ and $\bar y = 5$. The deviations are $-1.5, -0.5, 0.5, 1.5$ for $x$ and $-2, 0, -1, 3$ for $y$. The sum of products is $3 + 0 - 0.5 + 4.5 = 7$ and the sum of squared $x$ deviations is $5$, so

```math
w = \frac{7}{5} = 1.4, \qquad b = 5 - 1.4 \times 2.5 = 1.5.
```

The predictions are $2.9, 4.3, 5.7, 7.1$, so the residuals are $0.1, 0.7, -1.7, 0.9$ (they add to zero). Their squares add to $4.2$, the cost is $4.2/4 = 1.05$, and since the squared deviations of $y$ add to $14$, $R^2 = 1 - 4.2/14 = 0.7$.

## 2. Scores by hand

The squared deviations of the true values from their mean, 12, add to 8.

| Predictions | Squared errors | RMSE | $R^2$ |
|---|---|---|---|
| (a) 11, 12, 13 | 1 + 0 + 1 = 2 | 0.82 | 0.75 |
| (b) 15, 12, 9 | 25 + 0 + 25 = 50 | 4.08 | -5.25 |
| (c) 12, 12, 12 | 4 + 0 + 4 = 8 | 1.63 | 0 |

A constant equal to the mean needs no features, and it is (c). So (b), with its negative $R^2$, is beaten by it. The RMSE values are in the units of the target.

## 3. One gradient step

At the start every prediction is 0, so the errors (prediction minus target) are $-2, -8, -4, -10$.

```math
\frac{\partial J}{\partial w} = \frac{2}{4}\big[(-2)(-1) + (-8)(1) + (-4)(-1) + (-10)(1)\big] = -6, \qquad \frac{\partial J}{\partial b} = \frac{2}{4}(-24) = -12.
```

With rate $0.5$, $w = 3$ and $b = 6$. These are the best values: $\bar y = 6$, and the slope formula gives $12/4 = 3$. The feature has mean 0 and standard deviation 1, so the cost is a round bowl, and this rate jumps straight to the bottom.

For the original feature, $x = (u - 50)/10$, so $\hat y = 3(u - 50)/10 + 6 = 0.3u - 9$.

## 4. Reading a model

1. $12 + 3.5 \times 6 + 2 \times 3 - 4 = 35$ minutes.
2. Among trips with the same number of stops and the same bicycle type, one extra kilometre raises the predicted time by 3.5 minutes.
3. It becomes $0.0035$ minutes per metre. Predictions do not change.
4. Any one of these: riders with electric bicycles may be given flatter or easier routes; the faster or more experienced riders may have picked them; the bicycles may have arrived in a season with less traffic. The weight compares trips as they happened, and an experiment that assigns bicycles at random would be needed.

## 5. One typing mistake

```python
import numpy as np

x = np.arange(1.0, 11.0)
y = np.array([3.2, 4.8, 7.1, 9.0, 10.9, 13.2, 14.8, 17.1, 19.0, 20.9])


def line(x, y):
    slope, intercept = np.polyfit(x, y, 1)               # least-squares line
    rmse = np.sqrt(np.mean((y - slope * x - intercept) ** 2))
    return slope, intercept, rmse


typo, middle = y.copy(), y.copy()
typo[9] = 209.0
middle[4] += 209.0 - 20.9

for name, values in [("clean", y), ("typo at x=10", typo), ("same error at x=5", middle)]:
    slope, intercept, rmse = line(x, values)
    print(f"{name:18s} slope {slope:6.2f}  intercept {intercept:7.2f}  RMSE {rmse:6.2f}")

slope, intercept, _ = line(x, y)
squared = (typo - slope * x - intercept) ** 2
print(f"share of squared error from the typo: {squared[9] / squared.sum():.5f}")
```

```text
clean              slope   1.99  intercept    1.05  RMSE   0.14
typo at x=10       slope  12.25  intercept  -36.57  RMSE  48.10
same error at x=5  slope   0.85  intercept   26.13  RMSE  56.30
share of squared error from the typo: 0.99999
```

One value out of ten moves the slope from about 2 to about 12. Squaring turns an error of 188 into roughly 35,000, so the old line's cost is almost entirely that point, and the fit tilts to shrink it even though the other nine points get worse.

The same error at $x = 5$ changes the slope much less and mostly lifts the whole line. A point far from $\bar x$ has a long lever arm: the slope formula multiplies its error by $x - \bar x$, which is $4.5$ at $x = 10$ and $-0.5$ at $x = 5$.

Before deleting a point, check where it came from: the original record, the units, whether it can happen at all. A rare but real event belongs in the data. More on this in [data cleaning](../../data-cleaning/README.md).

## 6. Categories by hand

With only the category as a feature, the best prediction for each station is its mean: 11, 16 and 10 minutes. The intercept is the dropped station's mean, **11**, and each weight is a difference from it: **5** for `b` and **-1** for `c`.

```python
import numpy as np

station = np.repeat(["a", "b", "c"], 2)
M = np.column_stack([np.ones(6)] + [station == s for s in "abc"]).astype(float)
print("columns:", M.shape[1], " rank:", np.linalg.matrix_rank(M))
```

```text
columns: 4  rank: 3
```

The three station columns add up to the column of ones, so the four columns are [linearly dependent](../../../math/linear-algebra/independence-basis-and-dimension/README.md). Many different weight vectors give the same predictions, and the weights cannot be interpreted until one column is dropped.

## 7. "The ID helps."

On the training set, adding any column can never lower $R^2$, because least squares can give it weight zero. A rise of 0.001 is what a column of random numbers would do. Compare the error with and without the column on validation data. If rows were collected in time order, a row number may act as a stand-in for the date, which a model cannot use sensibly on future data, so look into that too.

## 8. Write your own fit

```python
import numpy as np


def fit(X, y, rate=0.1, steps=2000):
    mean, std = X.mean(axis=0), X.std(axis=0)
    std = np.where(std == 0, 1.0, std)                   # guard for constant columns
    Z = (X - mean) / std
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(steps):
        error = Z @ w + b - y
        w -= rate * 2 * Z.T @ error / len(y)
        b -= rate * 2 * error.mean()
    w = w / std
    return b - w @ mean, w


rng = np.random.default_rng(3)
X = np.column_stack([rng.uniform(1000, 5000, 80), rng.uniform(0, 1, 80)])
y = 40 + 0.02 * X[:, 0] - 15 * X[:, 1] + rng.normal(0, 2, 80)

intercept, weights = fit(X, y)
exact = np.linalg.lstsq(np.column_stack([np.ones(80), X]), y, rcond=None)[0]
print(np.round(intercept, 4), np.round(weights, 4))
print(np.allclose(np.r_[intercept, weights], exact))
```

```text
40.3528 [  0.02   -15.7785]
True
```

A constant column has standard deviation 0, and dividing by it gives `nan` everywhere. Replacing 0 by 1 turns the column into zeros, so it gets weight 0 and the intercept carries its effect.

## 9. Find the missing shape

```python
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error

rng = np.random.default_rng(12)
X = np.column_stack([rng.uniform(0, 10, 300), rng.uniform(-3, 3, 300)])
y = 5 + 1.5 * X[:, 0] + 2 * X[:, 1] ** 2 + rng.normal(0, 1, 300)
X_train, X_val, y_train, y_val = X[:200], X[200:], y[:200], y[200:]


def score(A_train, A_val):
    m = LinearRegression().fit(A_train, y_train)
    return root_mean_squared_error(y_val, m.predict(A_val))


squared = lambda A: np.column_stack([A, A[:, 1] ** 2])
print(f"before {score(X_train, X_val):.2f}, after {score(squared(X_train), squared(X_val)):.2f}")
```

```text
before 5.92, after 0.93
```

The residual plot against the second feature is a clear U shape, while the plot against the first is a level band. Adding the square of the second feature brings the error down to about the size of the noise put into the data (1). To draw the plots, use `plt.scatter(X_train[:, j], y_train - m.predict(X_train))` for `j` equal to 0 and 1.

## 10. An interval that is right on average

```python
import numpy as np
from sklearn.linear_model import LinearRegression

rng = np.random.default_rng(6)
area = rng.uniform(20, 300, 2000)
minutes = 0.8 * area * np.exp(rng.normal(0, 0.2, 2000))
A = area.reshape(-1, 1)
A_train, A_val, m_train, m_val = A[:1000], A[1000:], minutes[:1000], minutes[1000:]


def report(name, low, high):
    inside = (m_val >= low) & (m_val <= high)
    small, large = A_val[:, 0] < 100, A_val[:, 0] > 200
    print(f"{name}: overall {inside.mean():.1%}, under 100 {inside[small].mean():.1%}, "
          f"over 200 {inside[large].mean():.1%}")


model = LinearRegression().fit(A_train, m_train)
sigma = np.std(m_train - model.predict(A_train), ddof=2)
pred = model.predict(A_val)
report("raw", pred - 1.96 * sigma, pred + 1.96 * sigma)

log_model = LinearRegression().fit(np.log(A_train), np.log(m_train))
sigma = np.std(np.log(m_train) - log_model.predict(np.log(A_train)), ddof=2)
pred = log_model.predict(np.log(A_val))
report("log", np.exp(pred - 1.96 * sigma), np.exp(pred + 1.96 * sigma))
```

```text
raw: overall 92.4%, under 100 100.0%, over 200 81.7%
log: overall 94.4%, under 100 95.2%, over 200 94.5%
```

The raw model uses one width everywhere. That width is an average of the noise, so it is too wide for small areas and too narrow for large ones, and the overall share hides both. On the log scale the noise has the same size everywhere, so one width is right, and converting the ends back gives an interval that grows with the area. `ddof=2` divides by $n - 2$, the $n - p - 1$ of the lesson with one feature.
