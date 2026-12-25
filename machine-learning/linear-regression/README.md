# Linear Regression

**Course:** [Machine Learning](../README.md) · **Hands-on:** [notebook.ipynb](notebook.ipynb) · **Practice:** [exercises](exercises/problems.md), [assignment](assignment.md)

A removal company has to quote a price before anyone has lifted a box, and the price depends on how many hours the move will take. It has records of past moves: how much there was to carry, how many flights of stairs, how far the drive was. Linear regression turns those records into a formula that predicts the hours for the next move, and it tells you how much to trust the answer. It is usually the first model to try when the target is a number.

## Learning goals

By the end of this topic you can:

- fit a line by hand and with NumPy and scikit-learn, and say what the squared-error cost measures;
- train the same model with gradient descent on standardized features and convert the weights back to the original units;
- judge a fit with RMSE against a baseline, with R squared and with residual plots;
- read coefficients correctly, including when features are correlated or categorical;
- add polynomial and interaction features and spot underfitting, overfitting and risky extrapolation;
- say which assumptions matter for predictions and which matter for uncertainty statements.

## Prerequisites

- [Projections and Least Squares](../../math/linear-algebra/projections-and-least-squares/README.md#3-least-squares-and-fitting-models): normal equations, `lstsq`, design matrices.
- [Gradient Descent](../../math/calculus-and-optimization/gradient-descent-and-its-variants/README.md#3-valleys-the-condition-number-and-feature-scaling): learning rate, condition number, feature scaling.
- [Estimation and MLE](../../math/probability-and-statistics/estimation-and-mle/README.md#least-squares-is-maximum-likelihood-with-gaussian-noise), [correlation](../../math/probability-and-statistics/expectation-variance-and-covariance/README.md#6-covariance-and-correlation) and [confidence intervals](../../math/probability-and-statistics/hypothesis-testing-and-confidence-intervals/README.md#6-confidence-intervals).
- [KNN and Model Evaluation](../knn-and-model-evaluation/README.md) for data splits, and [Data Science Stack](../data-science-stack/README.md) for pandas and `fit` / `predict`. Python 3.10 or newer with NumPy, pandas, scikit-learn and Matplotlib.

## Outline

Fitting: [a line](#1-one-feature-a-line-and-its-cost), [many features](#2-many-features-and-the-matrix-form), [gradient descent](#3-fitting-with-gradient-descent). Judging: [RMSE and R squared](#4-how-good-is-it-rmse-and-r-squared), [noise and intervals](#5-the-probabilistic-view), [coefficients](#6-reading-the-coefficients), [residuals and assumptions](#7-residual-plots-a-log-target-and-the-assumptions). Richer features: [categories and interactions](#8-categories-and-interactions), [polynomials](#9-polynomial-features-overfitting-and-extrapolation). Then a [mini-project](#mini-project-a-quoting-tool).

> [!NOTE]
> **Concept ownership.** This topic teaches linear regression as a model. Least squares, gradient descent and maximum likelihood are recapped and linked (see the [ownership map](../../docs/design-notes.md)).

| Left for later | Where |
|---|---|
| Splits, cross-validation, the bias-variance trade-off, metrics | [KNN and model evaluation](../knn-and-model-evaluation/README.md) |
| Ridge, lasso and choosing model settings | [Regularization and tuning](../regularization-and-hyperparameter-tuning/README.md) |
| Encoding, missing values and outliers | [Data cleaning](../data-cleaning/README.md) |
| Predicting classes instead of numbers | [Logistic regression](../logistic-regression-and-naive-bayes/README.md) |

## Key intuition

| Word | Meaning |
|---|---|
| example, target | one past move, and the number to predict for it |
| weight $w_j$, intercept $b$ | the learned parameters of the model |
| prediction $\hat y$ | what the model outputs for an example |
| residual $r = y - \hat y$ | how much the model missed by |
| cost $J$ | the average squared residual over the training set |

We write $n$ for the number of examples and $p$ for the number of features. All the data on this page is invented. Run the code blocks in order in one Python session.

### 1. One feature: a line and its cost

With one feature $x$, the volume to move in cubic metres, the **model** is a straight line:

```math
\hat y = w x + b.
```

The **weight** $w$ is the extra hours per extra cubic metre, and the **intercept** $b$ is the prediction at $x = 0$. To choose between lines we need a score. The **loss** of one example is its squared residual $(y_i - \hat y_i)^2$, and the **cost** is the average loss over the training set:

```math
J(w, b) = \frac{1}{n}\sum_{i=1}^{n} (y_i - w x_i - b)^2.
```

For one feature the cheapest line has a formula, where bars mean averages:

```math
w = \frac{\sum (x_i - \bar x)(y_i - \bar y)}{\sum (x_i - \bar x)^2}, \qquad b = \bar y - w\,\bar x.
```

It is the [normal equations](../../math/linear-algebra/projections-and-least-squares/README.md#3-least-squares-and-fitting-models) solved for a column of ones and one feature. Take five moves, with $\bar x = 30$ and $\bar y = 6$:

| volume $x$ | hours $y$ | $x - \bar x$ | $y - \bar y$ | $\hat y$ | residual | squared |
|---|---|---|---|---|---|---|
| 10 | 3 | -20 | -3 | 2.6 | 0.4 | 0.16 |
| 20 | 4 | -10 | -2 | 4.3 | -0.3 | 0.09 |
| 30 | 6 | 0 | 0 | 6.0 | 0.0 | 0.00 |
| 40 | 7 | 10 | 1 | 7.7 | -0.7 | 0.49 |
| 50 | 10 | 20 | 4 | 9.4 | 0.6 | 0.36 |

The top of the fraction is $60 + 20 + 0 + 10 + 80 = 170$ and the bottom is $1000$, so $w = 0.17$ and $b = 6 - 0.17 \times 30 = 0.9$. The squares add to $1.10$, so $J = 0.22$. A guess such as $\hat y = 0.15x + 1$ costs $0.55$. The same slope equals $`r\,s_y/s_x`$, the [correlation](../../math/probability-and-statistics/expectation-variance-and-covariance/README.md#6-covariance-and-correlation) times the ratio of the standard deviations.

![Five points, a rising line through them, and a vertical segment from each point to the line.](assets/line-and-residuals.png)

*The segments are the residuals. Least squares picks the line with the smallest average of their squares.*

**Check yourself:** (1) What does this line predict for 60 cubic metres? (2) Why not add up the residuals themselves as the score?

<details><summary>Answers</summary>

(1) $0.17 \times 60 + 0.9 = 11.1$ hours, outside the volumes seen, so treat it with care. (2) Positive and negative misses cancel. Here they add to zero although four of the five moves are missed.
</details>

### 2. Many features and the matrix form

With $p$ features, each example $x_i$ is a row of $p$ numbers and there is one weight per feature:

```math
\hat y_i = w_1 x_{i1} + w_2 x_{i2} + \dots + w_p x_{ip} + b.
```

Stack the rows into the $n$ by $p$ **feature matrix** $X$. Add a first column of ones, call the result $\tilde X$, and put the intercept and weights into one vector $\theta = (b, w_1, \dots, w_p)$. Then all predictions are $\hat{\mathbf{y}} = \tilde X\theta$, and minimizing $J$ is the least-squares problem you already know. The letters differ from the math topic:

| [Projections topic](../../math/linear-algebra/projections-and-least-squares/README.md) | Here |
|---|---|
| $A$, with a column of ones | $\tilde X$ |
| unknown $\hat{\mathbf{x}}$ | $\theta = (b, w)$ |
| $\mathbf{b}$, the data to fit | $\mathbf{y}$ (here $b$ means the intercept) |
| projection $\mathbf{p}$, error $\mathbf{e}$ | predictions $\hat{\mathbf{y}}$, residuals $\mathbf{y} - \hat{\mathbf{y}}$ |

Now make a larger invented data set of 400 moves. The function hides a rule that the models will try to recover.

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split


def make_moves(n=400, seed=4):
    rng = np.random.default_rng(seed)
    volume = rng.uniform(8, 60, n).round(1)          # cubic metres
    floors = rng.integers(0, 5, n)                   # flights of stairs
    distance = rng.uniform(2, 40, n).round(1)        # kilometres
    parking = rng.choice(["door", "street", "far"], n, p=[0.5, 0.3, 0.2])
    boxes = np.round(2 * volume + rng.normal(0, 4, n)).astype(int)
    crew = np.clip(np.round(volume / 15 + rng.normal(0, 0.5, n)), 2, 5).astype(int)
    extra = np.select([parking == "street", parking == "far"], [0.4, 1.1], 0.0)
    hours = (1.5 + 0.14 * volume + 0.03 * distance + 0.012 * volume * floors
             + extra - 0.5 * (crew - 2) + rng.normal(0, 0.5, n)).round(2)
    return pd.DataFrame(dict(volume=volume, floors=floors, distance=distance,
                             parking=parking, boxes=boxes, crew=crew, hours=hours))


jobs = make_moves()
rest, test = train_test_split(jobs, test_size=80, random_state=0)
train, val = train_test_split(rest, test_size=80, random_state=0)
```

That gives 240 training, 80 validation and 80 test moves. We choose things using the validation set and leave the [test set](../knn-and-model-evaluation/README.md) alone until the end. Fit three features twice, with NumPy and with scikit-learn:

```python
cols = ["volume", "floors", "distance"]
X = train[cols].to_numpy()
y = train["hours"].to_numpy()

X1 = np.column_stack([np.ones(len(X)), X])          # add the column of ones
theta = np.linalg.lstsq(X1, y, rcond=None)[0]

model = LinearRegression().fit(train[cols], train["hours"])
print(theta.round(4))
print(np.allclose(theta, np.r_[model.intercept_, model.coef_]))
```

```text
[1.2238 0.1474 0.4217 0.0313]
True
```

`LinearRegression` adds the intercept itself (`fit_intercept=True`), so you pass $X$ without a column of ones. It stores the weights in `coef_` and the intercept in `intercept_`.

**Check yourself:** (1) What is the shape of $\tilde X$ for this fit? (2) Predict the hours for 30 cubic metres, 2 flights and 10 km.

<details><summary>Answers</summary>

(1) $240 \times 4$: one row per training move, three features plus the ones. (2) About $1.22 + 0.147 \times 30 + 0.422 \times 2 + 0.031 \times 10 = 6.79$ hours.
</details>

### 3. Fitting with gradient descent

`lstsq` solves the problem in one go. [Gradient descent](../../math/calculus-and-optimization/gradient-descent-and-its-variants/README.md#1-gradient-descent-walk-downhill) reaches the same answer by repeated small steps, which is how larger models are trained. Differentiating $J$ with respect to each parameter gives

```math
\frac{\partial J}{\partial w_j} = \frac{2}{n}\sum_{i=1}^{n} (\hat y_i - y_i)\,x_{ij}, \qquad \frac{\partial J}{\partial b} = \frac{2}{n}\sum_{i=1}^{n} (\hat y_i - y_i).
```

For all weights at once this is $`\nabla_w J = \frac{2}{n} X^\top(\hat{\mathbf{y}} - \mathbf{y})`$. Each step subtracts the learning rate $\eta$ times the gradient.

Features on very different scales make this slow, so **standardize** them: $z_{ij} = (x_{ij} - \mu_j)/s_j$, with the mean $\mu_j$ and standard deviation $s_j$ taken from the training set. The model trained on $z$ has weights $w^z$ and intercept $b^z$. Substituting $z$ and collecting terms converts them back to original units:

```math
w_j = \frac{w^z_j}{s_j}, \qquad b = b^z - \sum_{j} w_j\,\mu_j.
```

*By hand, on the five moves.* The volumes have $\mu = 30$ and $s = \sqrt{200} = 14.14$. Start at zero, so every residual $\hat y - y$ is $-y$. The gradients are $\partial J/\partial b^z = -2 \times 6 = -12$ and $\partial J/\partial w^z = -\frac25 \times 170/14.14 = -4.81$. One step with $\eta = 0.5$ gives $b^z = 6$ and $w^z = 2.404$. Converting, $w = 2.404/14.14 = 0.17$ and $b = 6 - 0.17 \times 30 = 0.9$: the exact line. One step is enough only because a single standardized feature makes the cost a perfectly round bowl.

```python
def gradient_descent(Z, y, rate, steps):
    w, b = np.zeros(Z.shape[1]), 0.0
    for _ in range(steps):
        error = Z @ w + b - y                        # prediction minus target
        w -= rate * 2 * Z.T @ error / len(y)
        b -= rate * 2 * error.mean()
    return w, b


mu, s = X.mean(axis=0), X.std(axis=0)
w_z, b_z = gradient_descent((X - mu) / s, y, rate=0.1, steps=100)
w_gd = w_z / s
b_gd = b_z - w_gd @ mu
print("standardized:", np.r_[b_gd, w_gd].round(4))

w_raw, b_raw = gradient_descent(X, y, rate=0.0005, steps=100)
print("raw features:", np.r_[b_raw, w_raw].round(4))
```

```text
standardized: [1.2238 0.1474 0.4217 0.0313]
raw features: [0.0244 0.1753 0.1233 0.0619]
```

After 100 steps on standardized features the answer matches `lstsq`. On raw features the learning rate must be tiny, or the steep directions blow up (a rate of 0.01 diverges here), and the intercept has barely moved. The [condition number](../../math/calculus-and-optimization/gradient-descent-and-its-variants/README.md#3-valleys-the-condition-number-and-feature-scaling) of the problem is about 24,000 raw and 1.1 standardized. scikit-learn's `StandardScaler` does this scaling; see [feature scaling](../feature-engineering-and-scaling/README.md).

**Check yourself:** (1) If every prediction is too high, which way does $b$ move? (2) A standardized weight is 3 and that feature has $s = 0.5$. What is the weight in original units?

<details><summary>Answers</summary>

(1) The errors $\hat y - y$ are positive, so the gradient for $b$ is positive and $b$ decreases. (2) $3/0.5 = 6$ target units per unit of the feature.
</details>

### 4. How good is it: RMSE and R squared

The **root mean squared error**, RMSE $`= \sqrt{\frac1n \sum (y_i - \hat y_i)^2}`$, is in the units of the target, hours here. A number alone means little, so compare it with a **baseline**: always predict the mean of the training targets.

**R squared** puts that comparison on a fixed scale:

```math
R^2 = 1 - \frac{\sum (y_i - \hat y_i)^2}{\sum (y_i - \bar y)^2},
```

where $\bar y$ is the mean of the targets being scored. It is 1 for perfect predictions and 0 for a model no better than predicting that mean. For the five moves it is $1 - 1.10/30 = 0.963$. It can be **negative**: if the true values are 5, 6, 7 and you predict 7, 6, 5, then $R^2 = 1 - 8/2 = -3$. On new data nothing forces a model to beat the mean.

```python
from sklearn.metrics import r2_score, root_mean_squared_error

baseline = np.full(len(val), train["hours"].mean())
pred = model.predict(val[cols])
for name, p in [("baseline", baseline), ("linear", pred)]:
    print(f"{name:9s} RMSE {root_mean_squared_error(val['hours'], p):.3f} h   R2 {r2_score(val['hours'], p):.3f}")
```

```text
baseline  RMSE 2.141 h   R2 -0.006
linear    RMSE 0.734 h   R2 0.882
```

The baseline's $R^2$ is slightly below zero because it predicts the training mean, not the validation mean. On the **training** set, adding a feature can never lower $R^2$. Least squares could give the new feature weight zero and keep the old fit, so the best fit with more columns is at least as good. That holds even for columns of pure noise:

```python
rng = np.random.default_rng(0)
few = train.head(30)
noise_few, noise_val = rng.normal(size=(30, 25)), rng.normal(size=(len(val), 25))

for k in [0, 10, 20, 25]:
    A = np.column_stack([few[cols], noise_few[:, :k]])
    B = np.column_stack([val[cols], noise_val[:, :k]])
    m = LinearRegression().fit(A, few["hours"])
    print(f"{k:2d} noise columns: train R2 {m.score(A, few['hours']):.3f}, validation R2 {m.score(B, val['hours']):.3f}")
```

```text
 0 noise columns: train R2 0.924, validation R2 0.844
10 noise columns: train R2 0.933, validation R2 0.824
20 noise columns: train R2 0.971, validation R2 0.499
25 noise columns: train R2 0.998, validation R2 -2.846
```

Here `score` returns $R^2$. Training $R^2$ climbs toward 1 while validation $R^2$ collapses and turns negative. The model is learning the noise, which is [overfitting](../knn-and-model-evaluation/README.md).

**Check yourself:** (1) Your model has RMSE 2.1 h and the baseline 2.0 h. What does that say about $R^2$? (2) Is a training $R^2$ of 0.99 good news?

<details><summary>Answers</summary>

(1) It is at or below about zero: the model is no better than a constant. (2) Not by itself. With enough columns relative to rows it happens with noise too. Look at validation data.
</details>

### 5. The probabilistic view

Suppose the targets are a linear function plus random noise: $y_i = w \cdot x_i + b + \varepsilon_i$, with independent $\varepsilon_i \sim N(0, \sigma^2)$. Then the maximum likelihood weights are exactly the least-squares weights ([shown in the MLE topic](../../math/probability-and-statistics/estimation-and-mle/README.md#least-squares-is-maximum-likelihood-with-gaussian-noise)). The same view adds one thing least squares alone does not give: an estimate of the noise, and with it a range for a new target.

The MLE of $\sigma^2$ is the average squared residual. Dividing by $n - p - 1$ instead corrects for the parameters already fitted to the data. A rough 95% **prediction interval** for a new example is then $`\hat y \pm 1.96\,\hat\sigma`$. It ignores the uncertainty in the weights, which is small when $n$ is much larger than $p$, and it trusts the noise to be Gaussian with the same spread everywhere. Check it on data the model has not seen:

```python
res_train = train["hours"] - model.predict(train[cols])
n, p = len(train), len(cols)
sigma = np.sqrt(np.sum(res_train**2) / (n - p - 1))
inside = np.abs(val["hours"] - pred) <= 1.96 * sigma
print(f"sigma = {sigma:.3f} h, interval = prediction +/- {1.96 * sigma:.2f} h")
print(f"validation moves inside the interval: {inside.sum()} of {len(val)}")
```

```text
sigma = 0.745 h, interval = prediction +/- 1.46 h
validation moves inside the interval: 77 of 80
```

The observed share is close to 95%. With 80 examples a few points either way is ordinary chance, while a share of 70% would mean the assumed noise is wrong.

**Check yourself:** (1) Does collecting more moves shrink $\hat\sigma$ toward zero? (2) Why check coverage on held-out data?

<details><summary>Answers</summary>

(1) No. It estimates the scatter the features cannot explain, which more rows do not remove. Better features can. (2) Training residuals are smaller than new ones, because the weights were chosen to make them small.
</details>

### 6. Reading the coefficients

A coefficient $w_j$ is the change in the **prediction** when feature $j$ goes up by one unit **with the other features held fixed**. It carries units: hours per cubic metre, hours per flight. A weight's size therefore says nothing about importance until you account for the scale of its feature.

Which features are held fixed changes the answer. Dispatchers send larger crews to larger jobs:

```python
for features in [["crew"], ["volume", "crew"]]:
    m = LinearRegression().fit(train[features], train["hours"])
    print(features, m.coef_.round(3))
```

```text
['crew'] [2.002]
['volume', 'crew'] [ 0.17  -0.561]
```

Alone, `crew` looks as if each extra mover **adds** two hours, because it stands in for job size. With volume held fixed, an extra mover goes with shorter jobs.

Correlated features make individual weights unstable. `boxes` is nearly twice `volume` (correlation 0.99), so the data can hardly tell them apart. Refit on [bootstrap](../../math/probability-and-statistics/hypothesis-testing-and-confidence-intervals/README.md#10-testing-by-simulation) resamples of the training set and watch the weights move:

```python
rng = np.random.default_rng(1)
for features in [["volume"], ["volume", "boxes"]]:
    weights = []
    for _ in range(200):
        sample = train.iloc[rng.integers(0, len(train), len(train))]
        weights.append(LinearRegression().fit(sample[features], sample["hours"]).coef_)
    weights = np.array(weights)
    print(features, "spread of volume weight:", weights[:, 0].std().round(4),
          " lowest and highest:", weights[:, 0].min().round(3), weights[:, 0].max().round(3))
```

```text
['volume'] spread of volume weight: 0.0039  lowest and highest: 0.134 0.156
['volume', 'boxes'] spread of volume weight: 0.0349  lowest and highest: 0.104 0.295
```

Adding `boxes` makes the volume weight about nine times less certain, although predictions barely change. This is the nearly dependent columns problem from [least squares](../../math/linear-algebra/projections-and-least-squares/README.md#why-this-matters-for-aiml).

> [!WARNING]
> A coefficient is not a causal effect. It describes how the target varies with a feature in the data you have. Something you did not record, such as awkward furniture, may move both, so "hire one more mover and save this much" needs an experiment.

**Check yourself:** (1) You measure distance in metres instead of kilometres. What happens to its weight and to the predictions? (2) Can a feature with a tiny weight matter a lot?

<details><summary>Answers</summary>

(1) The weight becomes 1000 times smaller and the predictions stay the same. (2) Yes, if its values vary over a large range.
</details>

### 7. Residual plots, a log target and the assumptions

A single score hides where a model goes wrong. Plot the residuals against the predictions, and against each feature. A healthy plot is a level band around zero with no shape.

![Three residual plots: a level band, a U-shaped curve, and a funnel that widens to the right.](assets/residual-patterns.png)

*Left: nothing left to explain. Middle: a curve, so a term is missing. Right: a funnel, so the noise grows with the prediction.*

A curve suggests a missing feature such as a square or a product. A funnel is common when errors are proportional ("about 20% either way"). Then modelling $\log y$ often helps, because it turns proportional noise into noise of constant size. You fit on the log and undo it with `np.exp`, which needs targets above zero:

```python
log_model = LinearRegression().fit(train[cols], np.log(train["hours"]))
typical_hours = np.exp(log_model.predict(val[cols]))
```

A weight now acts by multiplying: one more unit of feature $j$ multiplies the prediction by $e^{w_j}$. The result is closer to the typical (median) value than to the mean, so it tends to run a little low as an average. Compare a raw and a log model by RMSE in the original units, since their $R^2$ values are measured on different scales. The notebook shows a funnel and its repair.

Each of the usual "assumptions of linear regression" matters for predictions, for uncertainty statements, or both. A weight's **standard error** says how much it would vary across new samples; scikit-learn does not report it, so use a bootstrap or a library such as statsmodels. Neither the features nor the target need to be Gaussian.

| Assumption | Needed for good predictions? | Needed for standard errors and intervals? |
|---|---|---|
| The average target is linear in the features used | yes | yes |
| New data come from the same process as training data | yes | yes |
| Errors are independent of each other | less | yes |
| Errors have the same spread everywhere | less | yes |
| Errors are roughly Gaussian | no | for prediction intervals; less for weights when $n$ is large |
| No feature is a near copy of others | no | it makes weight uncertainty large |

**Check yourself:** (1) Residuals are positive for small and large predictions and negative in between. What do you try? (2) You have daily measurements and each error resembles yesterday's. Which column of the table is hurt most?

<details><summary>Answers</summary>

(1) A curved term, such as the square of the feature, or a transformation. (2) The uncertainty statements: standard errors usually come out too small.
</details>

### 8. Categories and interactions

`parking` holds words: `door`, `street` or `far`. **One-hot encoding** replaces it by one 0/1 column per category. With an intercept, three such columns are one too many, since they always add to 1, which is the column of ones. The weights would not be unique. `drop="first"` removes one column (`door`, first in alphabetical order), and the other weights mean "compared with parking at the door".

```python
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

def parking_model():
    encode = ColumnTransformer([("parking", OneHotEncoder(drop="first"), ["parking"])],
                               remainder="passthrough", verbose_feature_names_out=False)
    return make_pipeline(encode, LinearRegression())


numeric = ["volume", "floors", "distance", "crew"]
plain = parking_model().fit(train[numeric + ["parking"]], train["hours"])

for name, weight in zip(plain[0].get_feature_names_out(), plain[1].coef_):
    print(f"{name:15s} {weight: .3f}")
```

```text
parking_far      1.072
parking_street   0.453
volume           0.168
floors           0.407
distance         0.031
crew            -0.488
```

A `ColumnTransformer` applies a step to chosen columns, and a pipeline chains it with the model ([first look](../data-science-stack/README.md)). The model predicts about an hour more when the parking is far than when it is at the door. More on encodings is in [data cleaning](../data-cleaning/README.md).

Stairs need a second change. So far each flight adds the same time whether the move is small or large. In reality every cubic metre has to be carried down every flight. An **interaction** feature is a product of two features, here $\text{volume} \times \text{floors}$. The model stays linear in its weights, so the fitting method is unchanged.

```python
def add_stairs_load(frame):
    return frame.assign(volume_x_floors=frame["volume"] * frame["floors"])


train2, val2 = add_stairs_load(train), add_stairs_load(val)
features = numeric + ["parking", "volume_x_floors"]
best = parking_model().fit(train2[features], train2["hours"])
for name, m in [("without", plain), ("with", best)]:
    rmse = root_mean_squared_error(val2["hours"], m.predict(val2[m.feature_names_in_]))
    print(f"{name:7s} interaction: validation RMSE {rmse:.3f} h")
```

```text
without interaction: validation RMSE 0.586 h
with    interaction: validation RMSE 0.482 h
```

With the product included, the effect of one more flight is $w_{\text{floors}} + w_{\times}\cdot\text{volume}$, so it grows with the size of the job. Do not read $w_{\text{floors}}$ alone any more: it is the effect of a flight at volume zero.

**Check yourself:** (1) How many columns does a feature with 7 categories become with `drop="first"`? (2) With $w_{\text{floors}} = 0.02$ and $w_{\times} = 0.012$, what does one flight add to a 50 cubic metre move?

<details><summary>Answers</summary>

(1) Six. (2) $0.02 + 0.012 \times 50 = 0.62$ hours.
</details>

### 9. Polynomial features, overfitting and extrapolation

Fuel use of the removal van depends on average speed in a curve: high in slow town traffic, lowest at moderate speed, rising again when fast. A line cannot bend, so we add powers $x, x^2, \dots, x^d$ as columns (`PolynomialFeatures`). The **degree** $d$ is a **hyperparameter**: we choose it, and training does not learn it.

```python
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


def make_fuel(n=90, seed=0):
    rng = np.random.default_rng(seed)
    speed = rng.uniform(20, 100, n).round(1)                       # km per hour
    litres = 3 + 200 / speed + 0.0012 * speed**2 + rng.normal(0, 0.6, n)
    return speed.reshape(-1, 1), litres.round(2)                   # litres per 100 km


S, fuel = make_fuel()
S_train, S_val, S_test = S[:20], S[20:55], S[55:]
f_train, f_val, f_test = fuel[:20], fuel[20:55], fuel[55:]

fits = {}
for d in [1, 2, 4, 9, 12]:
    fits[d] = make_pipeline(StandardScaler(), PolynomialFeatures(d, include_bias=False), LinearRegression())
    fits[d].fit(S_train, f_train)
    print(f"degree {d:2d}: train RMSE {root_mean_squared_error(f_train, fits[d].predict(S_train)):.2f}, "
          f"validation RMSE {root_mean_squared_error(f_val, fits[d].predict(S_val)):6.2f}, "
          f"largest weight {np.abs(fits[d][-1].coef_).max():6.1f}")
```

```text
degree  1: train RMSE 1.59, validation RMSE   1.62, largest weight    1.0
degree  2: train RMSE 0.63, validation RMSE   0.67, largest weight    2.0
degree  4: train RMSE 0.56, validation RMSE   0.59, largest weight    2.5
degree  9: train RMSE 0.48, validation RMSE   1.16, largest weight    8.0
degree 12: train RMSE 0.29, validation RMSE  17.65, largest weight  204.5
```

Degree 1 has high error on both sets: it **underfits**. Degrees 2 and 4 do well. From degree 9 on, the training error keeps falling while the validation error explodes: **overfitting**, with huge weights as the symptom. We pick the degree with the lowest validation error, 4, and only then score it on the test set.

![Left: curves of degree 1, 4 and 12 through 20 points, the degree 12 curve swinging wildly. Right: training error falling with degree while validation error rises sharply.](assets/degree-fits.png)

*Training error alone would always choose the highest degree.*

**Extrapolation** means predicting outside the range of the training features. The speeds ran from about 20 to 100. Ask about 10 and 120:

```python
print(f"degree 4, test RMSE {root_mean_squared_error(f_test, fits[4].predict(S_test)):.2f} litres per 100 km")
for d in [2, 4]:
    print(f"degree {d} at 10, 60, 120:", fits[d].predict([[10.0], [60.0], [120.0]]).round(1))
speeds = np.array([10.0, 60.0, 120.0])
print("truth:   ", (3 + 200 / speeds + 0.0012 * speeds**2).round(1))
```

```text
degree 4, test RMSE 0.59 litres per 100 km
degree 2 at 10, 60, 120: [15.  10.5 24.6]
degree 4 at 10, 60, 120: [17.4 10.6 20.7]
truth:    [23.1 10.7 21.9]
```

At 60 km/h both models agree with the truth. At 10 both are more than 5 litres too low, at 120 they differ from each other by almost 4, and nothing in the output warns you.

**Check yourself:** (1) Training and validation error are both high and close together. More degree or less? (2) Why can a straight line also extrapolate badly?

<details><summary>Answers</summary>

(1) More: the model underfits. (2) The linear pattern may stop holding outside the data. A line only changes more slowly than a high-degree curve.
</details>

## Mini-project: a quoting tool

Put the pieces together for the removal company. On the validation set the RMSE was 2.141 hours for the mean alone, 0.734 with volume, floors and distance, 0.586 after adding crew and parking, and 0.482 with the interaction. The last model wins. Check its residuals, and only then use the test set.

```python
res = train2["hours"] - best.predict(train2[features])
for low, high in [(8, 25), (25, 43), (43, 60)]:
    part = res[train2["volume"].between(low, high, inclusive="left")]
    print(f"volume {low:2d} to {high}: mean residual {part.mean(): .2f}, spread {part.std():.2f}")

sigma = np.sqrt(np.sum(res**2) / (len(res) - best[-1].coef_.size - 1))
test2 = add_stairs_load(test)
p = best.predict(test2[features])
print(f"test RMSE {root_mean_squared_error(test2['hours'], p):.3f} h, "
      f"coverage {np.mean(np.abs(test2['hours'] - p) <= 1.96 * sigma):.0%}")

new = pd.DataFrame([dict(volume=35.0, floors=3, distance=12.0, crew=3, parking="street")])
quote = best.predict(add_stairs_load(new)[features])[0]
print(f"quote: {quote:.1f} h, likely between {quote - 1.96 * sigma:.1f} and {quote + 1.96 * sigma:.1f} h")
```

```text
volume  8 to 25: mean residual -0.00, spread 0.49
volume 25 to 43: mean residual -0.00, spread 0.50
volume 43 to 60: mean residual  0.00, spread 0.51
test RMSE 0.521 h, coverage 92%
quote: 7.9 h, likely between 6.9 and 8.9 h
```

The residuals show no trend or widening across volume bands, the test error agrees with the validation error, and the interval holds about as often as promised. A real tool should also refuse, or flag, a move far outside the training range, say 200 cubic metres.

## Common mistakes

- **Scaling or encoding with statistics from all the data.** Compute $\mu$, $s$ and categories from the training set only ([data leakage](../knn-and-model-evaluation/README.md)).
- **Reading weights as importance or cause.** They depend on units and on which other features are present.
- **Reporting training $R^2$ as quality.** It can only rise as you add columns.
- **Judging a fit from one number.** Look at the residuals.
- **Trusting predictions far outside the data.**

## Why this matters for AI/ML

A linear model trains in a moment and its weights can be read, so it is the first baseline for a numeric target. If a far more complex model barely beats it, the extra complexity may not be worth it. A neural-network layer also computes weighted sums plus an intercept (there called the **bias**) before applying a nonlinear function, and the squared-error loss, the gradient and input scaling from this page return in [neural network basics](../../deep-learning/neural-network-basics/README.md).

### The problem regularization solves

Section 9 and the noise columns of section 4 showed the weak point: with many features or a high degree, least squares uses every column to chase noise, and the weights grow large and unstable. Removing features by hand or collecting more data helps, but not always. **Regularization** adds a penalty on large weights to the cost, with a strength $\lambda$ (called `alpha` in scikit-learn) chosen on validation data. That is [the next topic](../regularization-and-hyperparameter-tuning/README.md).

## Summary

Linear regression predicts $\hat y = w \cdot x + b$ with the smallest mean squared error, which is also the Gaussian maximum likelihood answer. Judge it by RMSE against a mean baseline, by $R^2$ on new data and by its residual plots. A weight is a change in the prediction with the other features held fixed, and it proves no causation. Powers, products, one-hot columns and log targets extend what the model can express; validation data chooses among them.

## Further reading

Free books and documentation pages are listed in [resources.md](resources.md).

## Practice

- [Notebook](notebook.ipynb): repeat the ideas on invented pottery-kiln energy data and change them.

  | Lesson section | Notebook section |
  |---|---|
  | 1 to 3. Line, matrix form, gradient descent | 1. One feature, 2. Many features, 3. Gradient descent |
  | 4 and 5. Scores and intervals | 4. RMSE and R squared, 5. Prediction intervals |
  | 6 to 8. Coefficients, residuals, categories and interactions | 6. Correlated features, 7. Residuals, 8. Categories and interactions |
  | 9. Polynomials | 9. Degrees and extrapolation |

- [Exercises](exercises/problems.md) (with [solutions](exercises/solutions.md)): ten problems, easy to harder.
- [Assignment](assignment.md): predict the daily electricity use of a sports hall and pass a checker on new days.

---

[← Previous: KNN and Model Evaluation](../knn-and-model-evaluation/README.md) | [Next: Regularization and Hyperparameter Tuning →](../regularization-and-hyperparameter-tuning/README.md)
