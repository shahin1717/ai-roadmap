# Exercises: Linear Regression

Ten problems, easy to harder. Do the first four on paper. For the rest you need NumPy, pandas and scikit-learn. All the data is invented. Worked answers are in [solutions.md](solutions.md); give each problem a real attempt before you open them. Back to the [topic](../README.md).

## Warm up

**1. A line by hand.** A bicycle courier records distance (km) and delivery time (in units of ten minutes) for four trips: $(1, 3)$, $(2, 5)$, $(3, 4)$, $(4, 8)$. Find the least-squares slope and intercept, the four residuals, the cost (mean squared error) and $R^2$.

**2. Scores by hand.** The true values are $10, 12, 14$. Compute RMSE and $R^2$ for each set of predictions: (a) $11, 12, 13$; (b) $15, 12, 9$; (c) $12, 12, 12$. Which of these could you beat without looking at any feature?

**3. One gradient step.** A feature takes the values $-1, 1, -1, 1$ and the targets are $2, 8, 4, 10$. Start at $w = 0$, $b = 0$ and take one gradient descent step on the mean squared error with learning rate $0.5$. Then check whether you reached the best line. The feature is a standardized version of an original feature $u = 50 + 10x$. What are the weight and intercept for $u$?

**4. Reading a model.** A courier company fits

```math
\text{minutes} = 12 + 3.5 \cdot \text{km} + 2 \cdot \text{stops} - 4 \cdot \text{electric},
```

where `electric` is 1 for an electric bicycle and 0 otherwise.

1. Predict a 6 km trip with 3 stops on an electric bicycle.
2. State in words what $3.5$ means.
3. What happens to the weight if distance is recorded in metres?
4. The manager says: "buying electric bicycles saves 4 minutes per trip". Give one reason why the model alone does not show this.

## Core

**5. One typing mistake.** Here are ten points close to the line $y = 2x + 1$.

```python
import numpy as np

x = np.arange(1.0, 11.0)
y = np.array([3.2, 4.8, 7.1, 9.0, 10.9, 13.2, 14.8, 17.1, 19.0, 20.9])
```

1. Fit a line and note slope, intercept and RMSE.
2. Someone types the last value as $209$ instead of $20.9$. **Before running anything**, guess the new slope. Then fit again. What share of the total squared error of the old line, on the mistyped data, comes from that one point?
3. Put the value back and instead add the same error, $188.1$, to the point at $x = 5$. Compare the change in slope with part 2 and explain the difference.
4. Name one thing you should do before simply deleting a strange point.

**6. Categories by hand.** A shop has three packing stations. Packing times in minutes: station `a`: $10, 12$; station `b`: $15, 17$; station `c`: $9, 11$. You fit linear regression with an intercept and one-hot columns, dropping `a`. Without a computer, what are the intercept and the two weights? Then use `np.linalg.matrix_rank` on a matrix with a column of ones and all **three** station columns, and explain the result.

**7. "The ID helps."** A colleague adds the row number of each record as a feature. Training $R^2$ goes up from $0.812$ to $0.813$, and they say the row number carries information. Explain in two or three sentences why this proves nothing, and say what comparison would be informative.

**8. Write your own fit.** Write `fit(X, y, rate=0.1, steps=2000)` that standardizes the features, runs gradient descent, and returns the intercept and weights **in original units**. It must agree with `np.linalg.lstsq` on this data:

```python
rng = np.random.default_rng(3)
X = np.column_stack([rng.uniform(1000, 5000, 80), rng.uniform(0, 1, 80)])
y = 40 + 0.02 * X[:, 0] - 15 * X[:, 1] + rng.normal(0, 2, 80)
```

What goes wrong in your function if one column is constant, and how would you guard against it?

## Harder

**9. Find the missing shape.** Run this, fit `LinearRegression` on both features, and plot the residuals against each one. Which feature needs a different form? Fix it with one added column and report the validation RMSE before and after.

```python
import numpy as np

rng = np.random.default_rng(12)
X = np.column_stack([rng.uniform(0, 10, 300), rng.uniform(-3, 3, 300)])
y = 5 + 1.5 * X[:, 0] + 2 * X[:, 1] ** 2 + rng.normal(0, 1, 300)
X_train, X_val, y_train, y_val = X[:200], X[200:], y[:200], y[200:]
```

**10. An interval that is right on average.** Cleaning times grow with floor area, and the noise grows with them.

```python
import numpy as np

rng = np.random.default_rng(6)
area = rng.uniform(20, 300, 2000)
minutes = 0.8 * area * np.exp(rng.normal(0, 0.2, 2000))
A = area.reshape(-1, 1)
A_train, A_val, m_train, m_val = A[:1000], A[1000:], minutes[:1000], minutes[1000:]
```

1. Fit `minutes` on `area`, build the interval prediction $`\pm 1.96\,\hat\sigma`$ from the training residuals, and report the share of validation values inside it: overall, for areas below 100, and for areas above 200.
2. Explain the pattern.
3. Now fit $\log(\text{minutes})$ on $\log(\text{area})$, build the interval on the log scale, and convert its ends back with `np.exp`. Report the same three shares.
