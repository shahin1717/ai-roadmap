# Regularization and Hyperparameter Tuning

**Course:** [Machine Learning](../README.md) · **Hands-on:** [notebook.ipynb](notebook.ipynb) · **Practice:** [exercises](exercises/problems.md), [assignment](assignment.md)

A model can fit its training data almost perfectly and still be badly wrong on the next example. One cause is that it was free to use very large weights to chase noise. This topic shows how to put a price on large weights, and how to choose that price, and other settings like it, without fooling yourself about how good the result is.

## Learning goals

By the end of this topic you can:

- recognise overfitting caused by many or correlated features;
- write the ridge, lasso and elastic net costs, solve small cases by hand, and translate them into scikit-learn's `alpha`;
- explain why lasso sets weights to exactly zero, and why that does not prove which features matter;
- read validation and learning curves and say what to try next;
- tune a `Pipeline` with grid or random search;
- report an honest score with nested cross-validation and a test set that is opened once.

## Prerequisites

- [Linear Regression](../linear-regression/README.md): a prediction is $\hat y = w \cdot x + b$, with **weights** $w$ and **intercept** $b$, fitted by least squares.
- [KNN and Model Evaluation](../knn-and-model-evaluation/README.md): training, validation and test sets, cross-validation, data leakage and the bias-variance trade-off.
- [Data Science Stack](../data-science-stack/README.md): scikit-learn's `fit`, `predict` and `Pipeline`.
- From the math courses: [least squares](../../math/linear-algebra/projections-and-least-squares/README.md#3-least-squares-and-fitting-models), the [condition number](../../math/linear-algebra/singular-value-decomposition/README.md#3-the-four-subspaces-the-rank-and-the-condition-number) and [gradient descent](../../math/calculus-and-optimization/gradient-descent-and-its-variants/README.md).

## Outline

Penalties: [the symptom](#1-the-symptom-weights-out-of-control), [ridge](#2-ridge-regression), [standardizing](#3-standardize-before-you-penalize), [lasso](#4-lasso-weights-that-become-zero), [elastic net and paths](#5-elastic-net-and-coefficient-paths), [other views](#6-three-other-views-of-a-penalty). Tuning: [validation curves](#7-hyperparameters-and-the-validation-curve), [learning curves](#8-learning-curves-what-to-try-next), [search](#9-grid-search-and-random-search), [honest scores](#10-how-good-is-the-tuned-model-really). Then a [mini-project](#11-mini-project-from-raw-readings-to-one-test-score).

> [!NOTE]
> **Concept ownership.** This topic teaches L1 and L2 regularization, weight decay, elastic net, validation and learning curves, hyperparameter search and nested cross-validation in full. Later topics recap them and link back (see the [ownership map](../../docs/design-notes.md)).

| Left for later | Where |
|---|---|
| The same penalties in a classifier | [Logistic Regression and Naive Bayes](../logistic-regression-and-naive-bayes/README.md) |
| Other ways to scale and build features | [Feature Engineering and Scaling](../feature-engineering-and-scaling/README.md) |
| Dropout, early stopping and other tools for networks | [Regularization in deep learning](../../deep-learning/regularization/README.md) |

## Key intuition

| Word | Meaning |
|---|---|
| overfitting | low error on the training data, much higher error on new data |
| regularization | changing the fit so that it prefers simpler models, here by penalizing large weights |
| parameter | a number the fit learns from data, such as a weight |
| hyperparameter | a setting you choose before fitting, such as the strength of the penalty |

Throughout, $n$ is the number of examples, $p$ the number of features, $X$ the $n \times p$ table of features (one example $x_i$ per row) and $y$ the targets. The **loss** of one example here is half its squared error, $`\tfrac12 (y_i - \hat y_i)^2`$, and the **cost** is the average loss over the training set, sometimes plus a penalty. [Linear Regression](../linear-regression/README.md) used the average squared error without the half. The half does not move the minimum of an unpenalized cost; it only cancels the 2 that appears when you differentiate. **MSE** means mean squared error.

The code blocks build on each other, so run them in order. All data on this page are invented.

### 1. The symptom: weights out of control

A beekeeper logs 40 readings per hive per week and wants to predict the week's honey gain in kilograms. Eight thermometers sit in the same hive and report nearly the same temperature. Flower counts and bee-traffic counters also come in groups, and 25 readings have nothing to do with honey. There are only 60 training examples.

```python
import numpy as np
from sklearn.linear_model import LinearRegression

def make_hive_weeks(n, seed):
    """Invented data: one row per hive and week, target = honey gain in kg."""
    rng = np.random.default_rng(seed)
    warmth, bloom, strength = rng.standard_normal((3, n))       # hidden causes
    thermometers = 35 + warmth[:, None] + 0.1 * rng.standard_normal((n, 8))
    flowers = 50 + 10 * (bloom[:, None] + 0.3 * rng.standard_normal((n, 4)))
    traffic = 200 + 40 * (strength[:, None] + 0.3 * rng.standard_normal((n, 3)))
    other = rng.standard_normal((n, 25))                        # unrelated to honey
    X = np.hstack([thermometers, flowers, traffic, other])
    y = 10 + warmth + 2 * bloom + 1.5 * strength + 1.5 * rng.standard_normal(n)
    return X, y

def mse(model, X, y):
    return np.mean((y - model.predict(X)) ** 2)

X_train, y_train = make_hive_weeks(60, seed=1)
X_val, y_val = make_hive_weeks(1000, seed=2)        # validation set

plain_fit = LinearRegression().fit(X_train, y_train)
print("training MSE  ", round(mse(plain_fit, X_train, y_train), 2))
print("validation MSE", round(mse(plain_fit, X_val, y_val), 2))
print("baseline MSE  ", round(np.mean((y_val - y_train.mean()) ** 2), 2))
print("thermometer weights", plain_fit.coef_[:8].round(1))
```

```text
training MSE   0.58
validation MSE 6.66
baseline MSE   9.6
thermometer weights [ 0.3 10.3  4.2 -2.5 -4.8  2.9 -8.  -1.3]
```

The training error is far below the noise we put into $y$ (variance $1.5^2 = 2.25$), so the model has memorised noise. On new data it is almost three times as bad as that noise floor. The **baseline**, which always predicts the training mean, is the score any model has to beat.

The thermometer weights say that one degree on the second thermometer adds 10 kg of honey while one degree on the seventh removes 8 kg. Nearly identical features let large positive and negative weights cancel on the training data. This is the small-singular-value problem from the [SVD topic](../../math/linear-algebra/singular-value-decomposition/README.md#why-this-matters-for-aiml). With 40 features and 60 examples, there is also plenty of room to fit noise.

**Check yourself:** (1) Which two numbers tell you the model overfits? (2) Why can two nearly identical features get large weights of opposite signs?

<details><summary>Answers</summary>

(1) The training MSE and the much larger validation MSE. (2) Their contributions almost cancel, so the training error barely notices how large the pair is.
</details>

### 2. Ridge regression

**Ridge regression** adds the sum of the squared weights to the cost:

```math
J(w, b) = \frac1n \sum_{i=1}^{n} \tfrac12 (y_i - \hat y_i)^2 + \frac{\lambda}{2} \sum_{j=1}^{p} w_j^2 .
```

The **regularization strength** $\lambda \ge 0$ sets the price of large weights. At $\lambda = 0$ you have least squares; as $\lambda$ grows, the weights shrink toward zero. This is also called an **L2 penalty**, after the L2 norm $`\lVert w \rVert_2 = \sqrt{\sum_j w_j^2}`$.

The intercept $b$ is **not** penalized. It only sets the overall level, and if you added 100 kg to every target you would want every prediction to rise by exactly 100. To handle this, subtract each column's mean from $X$ and the mean from $y$ (**centring**), solve for $w$ without an intercept, and recover $b = \bar y - \bar x \cdot w$.

With centred data, setting the gradient to zero gives $`-\frac1n X^\top (y - Xw) + \lambda w = 0`$. Multiply by $n$, write $\alpha = n\lambda$, and you get $`(X^\top X + \alpha I)\, w = X^\top y`$, where $I$ is the identity matrix. For any $\alpha \gt 0$ this system has exactly one solution, even with more features than examples.

**By hand, with two thermometers.** Five hives have readings (33, 33), (34, 34), (35, 36), (36, 35), (37, 37) and honey gains 6, 8, 9, 13, 14. After centring,

```math
X^\top X = \begin{pmatrix} 10 & 9 \\ 9 & 10 \end{pmatrix}, \qquad X^\top y = \begin{pmatrix} 21 \\ 17 \end{pmatrix}.
```

A $2 \times 2$ inverse gives both answers. The determinant is $100 - 81 = 19$ without the penalty and $121 - 81 = 40$ with $\alpha = 1$:

```math
w_{\alpha=0} = \frac{1}{19}\begin{pmatrix} 10 & -9 \\ -9 & 10 \end{pmatrix}\begin{pmatrix} 21 \\ 17 \end{pmatrix} = \begin{pmatrix} 3 \\ -1 \end{pmatrix}, \qquad w_{\alpha=1} = \frac{1}{40}\begin{pmatrix} 11 & -9 \\ -9 & 11 \end{pmatrix}\begin{pmatrix} 21 \\ 17 \end{pmatrix} = \begin{pmatrix} 1.95 \\ -0.05 \end{pmatrix}.
```

The sum of the weights hardly moved (2 to 1.9), while their difference halved (4 to 2). The data pin down the sum well (eigenvalue 19 of $X^\top X$) and the difference poorly (eigenvalue 1). Ridge multiplies each direction by $\text{eigenvalue}/(\text{eigenvalue} + \alpha)$: here $19/20$ and $1/2$. In [SVD terms](../../math/linear-algebra/singular-value-decomposition/README.md#1-every-matrix-is-rotate-stretch-rotate) the eigenvalue is a squared singular value, so ridge shrinks hardest where singular values are small.

```python
from sklearn.linear_model import Ridge

X_pair = np.array([[33, 33], [34, 34], [35, 36], [36, 35], [37, 37]], float)
y_pair = np.array([6, 8, 9, 13, 14], float)

def ridge_fit(X, y, alpha):
    Xc, yc = X - X.mean(axis=0), y - y.mean()          # centring: b is not penalized
    w = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(X.shape[1]), Xc.T @ yc)
    return w, y.mean() - X.mean(axis=0) @ w

for alpha in [0, 1]:
    w, b = ridge_fit(X_pair, y_pair, alpha)
    print("from scratch", alpha, w.round(2), round(b, 2))

model = Ridge(alpha=1).fit(X_pair, y_pair)
print("scikit-learn", 1, model.coef_.round(2), round(model.intercept_, 2))
```

```text
from scratch 0 [ 3. -1.] -60.0
from scratch 1 [ 1.95 -0.05] -56.5
scikit-learn 1 [ 1.95 -0.05] -56.5
```

scikit-learn calls the strength `alpha`, and **its three classes do not scale the cost the same way**. $\ell_1$ below is $`\sum_j \lvert w_j \rvert`$, and $\rho$ is `l1_ratio` (section 5).

| Class | What it minimizes | Relation to $\lambda$ on this page |
|---|---|---|
| `Ridge` | sum of squared errors $`+\ \alpha \lVert w \rVert_2^2`$ | `alpha` $= n\lambda$ |
| `Lasso` | sum of squared errors $`/(2n) + \alpha\, \ell_1`$ | `alpha` $= \lambda$ |
| `ElasticNet` | sum of squared errors $`/(2n) + \alpha\rho\, \ell_1 + \tfrac12 \alpha (1-\rho) \lVert w \rVert_2^2`$ | L1 strength $\alpha\rho$, L2 strength $\alpha(1-\rho)$ |

So `alpha=1` means different things in `Ridge` and `Lasso`, and you cannot compare their values. Because `Ridge` uses a sum, a fixed `alpha` also becomes weaker per example as $n$ grows.

**Check yourself:** (1) With $n = 200$, which `Ridge` alpha equals $\lambda = 0.1$? (2) Why leave $b$ out of the penalty?

<details><summary>Answers</summary>

(1) $\alpha = n\lambda = 20$. (2) Otherwise the predicted level would be pulled toward zero, and shifting all targets would no longer shift all predictions by the same amount.
</details>

### 3. Standardize before you penalize

A penalty charges every weight at the same rate, but the size of a weight depends on the unit of its feature. Write a flower count in hundreds and its number becomes 100 times smaller, so its weight must be 100 times larger to say the same thing, and costs far more. The choice of unit leaves least squares unchanged in exact arithmetic, but it changes a penalized fit.

The usual fix is to **standardize** each feature: subtract its mean and divide by its standard deviation (`StandardScaler`; more in [feature scaling](../feature-engineering-and-scaling/README.md)). Put the scaler in a `Pipeline`, so that it learns the means and standard deviations from the data passed to `fit` and nothing else. Inside cross-validation that means from the training folds only, which avoids [data leakage](../knn-and-model-evaluation/README.md#6-data-leakage).

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

scaled = Pipeline([("scale", StandardScaler()), ("model", Ridge(alpha=30))])
for name, model in [("Ridge alone", Ridge(alpha=30)), ("scaler + Ridge", scaled)]:
    print(f"{name:15s} validation MSE {mse(model.fit(X_train, y_train), X_val, y_val):.2f}")
```

```text
Ridge alone     validation MSE 2.84
scaler + Ridge  validation MSE 2.62
```

The penalty alone cut the validation MSE from 6.66 to 2.84, and standardizing lowers it further. The notebook also rewrites one group of features in another unit: the error of the unscaled model jumps, while the pipeline gives the same result.

**Check yourself:** (1) A feature is the mass of a hive. In which unit, grams or kilograms, does ridge penalize its effect less? (2) Why not call `StandardScaler` on the whole data set before cross-validation?

<details><summary>Answers</summary>

(1) Grams: the numbers are large, so the weight needed is small and cheap. (2) The means and standard deviations would use the validation rows, which is leakage.
</details>

### 4. Lasso: weights that become zero

**Lasso** swaps the squares for absolute values, an **L1 penalty**:

```math
J(w, b) = \frac1n \sum_{i=1}^{n} \tfrac12 (y_i - \hat y_i)^2 + \lambda \sum_{j=1}^{p} \lvert w_j \rvert .
```

To see what this does, take one standardized feature (mean 0, mean square 1) and centred targets. Let $c$ be the weight without a penalty. Then the cost is $`\tfrac12 (w - c)^2 + \lambda \lvert w \rvert`$ plus a constant.

For $w \gt 0$ the slope is $w - c + \lambda$, which is zero at $w = c - \lambda$; that point is positive only if $c \gt \lambda$. For $w \lt 0$ the same steps give $w = c + \lambda$, only if $c \lt -\lambda$. In every other case the cost falls down to $w = 0$ and rises after it, so the minimum is exactly there.

Together this is **soft thresholding**: move $c$ toward zero by $\lambda$, and stop at zero.

```math
w_{\text{lasso}} = \operatorname{sign}(c)\, \max(\lvert c \rvert - \lambda,\ 0), \qquad w_{\text{ridge}} = \frac{c}{1 + \lambda}.
```

With $\lambda = 0.5$: $c = 2$ becomes 1.5 under lasso and 1.33 under ridge, while $c = 0.3$ becomes 0 under lasso and 0.2 under ridge. Ridge divides, so it reaches zero only if $c$ was zero already. With many weights, scikit-learn applies this rule to one weight at a time and cycles until the changes are tiny (**coordinate descent**).

You can also see the zeros in a picture. A penalty corresponds to a [limit on the size of the weights](../../math/calculus-and-optimization/constrained-optimization-and-kkt/README.md#regularisation-is-a-constraint-in-disguise), and the solution is where the smallest error contour touches the allowed region. For the thermometer pair:

![Three panels. Left: elongated error contours touching a disc just below the horizontal axis at (1.95, -0.05). Middle: contours touching the right-hand corner of a diamond at (1.9, 0). Right: the ridge line has a gentler slope through zero, while the lasso line is flat at zero over a band and then parallel to the unpenalized line.](assets/ridge-lasso-geometry.png)
*A diamond has corners on the axes, where one weight is exactly zero, and contours often touch there first.*

```python
from sklearn.linear_model import ElasticNet, Lasso

def soft_threshold(c, lam):
    return np.sign(c) * np.maximum(np.abs(c) - lam, 0)

c = np.array([2.0, 0.3, -1.2])
print("lasso", soft_threshold(c, 0.5), " ridge", (c / 1.5).round(2))

lasso = Lasso(alpha=0.4, tol=1e-10).fit(X_pair, y_pair)
print("pair:", lasso.coef_.round(2) + 0.0, round(lasso.intercept_, 2))  # + 0.0 hides -0.0
```

```text
lasso [ 1.5  0.  -0.7]  ridge [ 1.33  0.2  -0.8 ]
pair: [1.9 0. ] -56.5
```

Zero weights make a model shorter to read and cheaper to run. Be careful about what they mean. When features are correlated, lasso tends to keep one and drop the others, and which one can depend on the noise in your sample. With two identical columns, every split of a same-signed weight between them has the same cost, so the solver's order decides. **A feature that lasso dropped may matter as much as the one it kept**, and a kept feature is not shown to cause anything.

**Check yourself:** (1) For $c = -3$ and $\lambda = 1$, what are the lasso and ridge weights? (2) Lasso keeps thermometer 2. Is thermometer 1 useless?

<details><summary>Answers</summary>

(1) Lasso $-2$, ridge $-1.5$. (2) No. It carries nearly the same information, and another sample could keep it instead.
</details>

### 5. Elastic net and coefficient paths

**Elastic net** uses both penalties. In scikit-learn, `alpha` sets the total strength and `l1_ratio` ($\rho$) the share of L1: 1 is lasso, and values near 0 behave like ridge. The L2 part makes correlated features share weight, and the L1 part can still produce zeros.

All eight thermometers were generated the same way. Compare what each method does with them on two different samples of 60 weeks:

```python
def fit_hives(model, seed):
    X, y = make_hive_weeks(60, seed)
    return Pipeline([("scale", StandardScaler()), ("model", model)]).fit(X, y)

models = [("no penalty", LinearRegression()), ("ridge", Ridge(alpha=30)),
          ("lasso", Lasso(alpha=0.2, max_iter=100_000)),
          ("elastic net", ElasticNet(alpha=0.2, l1_ratio=0.5, max_iter=100_000))]
for seed in [1, 4]:
    print(f"seed {seed}: weights of the 8 thermometers")
    for name, model in models:
        print(f"  {name:11s}", fit_hives(model, seed)[-1].coef_[:8].round(1) + 0.0)
```

```text
seed 1: weights of the 8 thermometers
  no penalty  [ 0.3  8.8  3.8 -2.2 -4.2  2.5 -7.1 -1.1]
  ridge       [0.1 0.2 0.2 0.  0.1 0.1 0.1 0.1]
  lasso       [0.  0.8 0.  0.  0.  0.  0.  0. ]
  elastic net [0.  0.5 0.2 0.  0.  0.2 0.  0. ]
seed 4: weights of the 8 thermometers
  no penalty  [-1.1  0.5  0.6 -2.9 -1.5 -1.4  1.9  4.5]
  ridge       [0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1]
  lasso       [0.  0.  0.  0.  0.  0.  0.6 0. ]
  elastic net [0.  0.1 0.1 0.  0.  0.  0.3 0.2]
```

The weights now belong to standardized features, so they differ in scale from section 1. Without a penalty they swing wildly, ridge spreads a similar small weight over all eight, lasso picks one (a different one in each sample), and elastic net sits between.

![Two panels of weights against alpha on a log scale. Ridge weights start large and all shrink smoothly toward zero without reaching it. Lasso weights reach exactly zero one after another, the unrelated readings mostly before the flower and traffic features.](assets/coefficient-paths.png)
*A **coefficient path** plots every weight against `alpha`. From right to left, lasso lets features in one at a time, while ridge keeps all of them.*

Ridge is a sound default when many features each help a little. Try lasso when you expect few useful features or need a short model, and elastic net when you want zeros but features come in correlated groups. Let validation decide between them.

**Check yourself:** (1) What does `l1_ratio=1` give? (2) In the path plot, where is the model that predicts the same value for everything?

<details><summary>Answers</summary>

(1) The lasso. (2) At the far right of the lasso panel, where all weights are zero and only the intercept is left.
</details>

### 6. Three other views of a penalty

If you believe before seeing data that weights are probably small, [Bayes' rule](../../math/probability-and-statistics/bayesian-probability/README.md#l2-regularisation-is-a-gaussian-prior) turns that belief into a penalty. A Gaussian prior on each weight gives ridge; a Laplace prior, which is more peaked at zero, gives lasso. The penalized fit is the [MAP estimate](../../math/probability-and-statistics/estimation-and-mle/README.md#12-priors-and-wrong-models), the single most probable weight vector, and a tighter prior means a larger $\lambda$.

A [gradient descent](../../math/calculus-and-optimization/gradient-descent-and-its-variants/README.md#1-gradient-descent-walk-downhill) step on the ridge cost with learning rate $\eta$ is $`w \leftarrow (1 - \eta\lambda)\, w - \eta g`$, where $g$ is the gradient of the unpenalized cost. Each step first multiplies the weights by a number slightly below 1, so they **decay**, and that is why neural-network libraries call the L2 penalty **weight decay**. For plain gradient descent the two are the same thing. For adaptive optimizers such as Adam they differ, and AdamW applies the decay directly to the weights. **Early stopping**, which halts training when validation error stops improving, also limits the weights; see [regularization in deep learning](../../deep-learning/regularization/README.md).

**Check yourself:** (1) With $\eta = 0.1$ and $\lambda = 0.5$, by what factor does a weight shrink per step before the data term? (2) Which prior gives lasso?

<details><summary>Answers</summary>

(1) $1 - 0.05 = 0.95$. (2) A Laplace prior.
</details>

### 7. Hyperparameters and the validation curve

The weights are **parameters**: `fit` learns them. `alpha` and `l1_ratio` are **hyperparameters**: you set them before `fit` runs. You cannot choose them by training error, which is always lowest with no penalty at all. Choose them by error on data the weights did not see.

A **validation curve** shows training and validation error across values of one hyperparameter. `validation_curve` computes it with [cross-validation](../knn-and-model-evaluation/README.md#5-cross-validation). The name `model__alpha` means the parameter `alpha` of the pipeline step called `model`, with two underscores. Scores in scikit-learn are "higher is better", so MSE appears negated. Penalty strengths act by ratios, so space them on a logarithmic scale.

```python
from sklearn.model_selection import KFold, validation_curve

cv = KFold(n_splits=5, shuffle=True, random_state=0)
ridge = Pipeline([("scale", StandardScaler()), ("model", Ridge())])
alphas = np.logspace(-2, 4, 7)                  # 0.01, 0.1, ..., 10000
train_scores, val_scores = validation_curve(
    ridge, X_train, y_train, param_name="model__alpha", param_range=alphas,
    cv=cv, scoring="neg_mean_squared_error")

for a, tr, va in zip(alphas, -train_scores.mean(axis=1), -val_scores.mean(axis=1)):
    print(f"alpha {a:8g}   train {tr:5.2f}   validation {va:5.2f}")
```

```text
alpha     0.01   train  0.29   validation 11.10
alpha      0.1   train  0.41   validation  6.59
alpha        1   train  0.73   validation  5.22
alpha       10   train  1.16   validation  3.48
alpha      100   train  2.36   validation  3.46
alpha     1000   train  5.78   validation  6.31
alpha    10000   train  7.23   validation  7.53
```

On the left the training error is tiny and the validation error large: **overfitting**. On the right both are large and close: **underfitting**, because the weights are squeezed almost to nothing. The best value is in between, somewhere from 10 to 100.

![Three panels. Left: validation error against alpha is U-shaped while training error rises steadily. Middle: for a very weak penalty the two learning curves start far apart and close in toward 2.25 as examples are added. Right: for a model that sees only thermometers both curves stay together near 9.](assets/tuning-curves.png)
*Left: pick the bottom of the validation curve. Middle and right: the gap and the height tell you different things.*

**Check yourself:** (1) Which end of the validation curve has high variance? (2) The best value is at the edge of your grid. What do you do?

<details><summary>Answers</summary>

(1) The left end, with the weak penalty. (2) Extend the grid past that edge and search again, since the best value may lie outside it.
</details>

### 8. Learning curves: what to try next

A **learning curve** fixes the model and varies the number of training examples. To call an error high you need a reference, such as the baseline, the error of an existing system, or here the noise variance 2.25. Here one model is too flexible (40 features, almost no penalty) and one too simple (it sees only the thermometers).

```python
from sklearn.model_selection import learning_curve

def ridge_pipeline(alpha):
    return Pipeline([("scale", StandardScaler()), ("model", Ridge(alpha=alpha))])

X_big, y_big = make_hive_weeks(400, seed=1)
for name, alpha, Xs in [("too flexible", 0.01, X_big), ("too simple", 1, X_big[:, :8])]:
    sizes, tr, va = learning_curve(
        ridge_pipeline(alpha), Xs, y_big, train_sizes=[50, 100, 320], cv=cv,
        shuffle=True, random_state=0, scoring="neg_mean_squared_error")
    print(name)
    for n, a, b in zip(sizes, -tr.mean(axis=1), -va.mean(axis=1)):
        print(f"  n = {n:3d}   train {a:5.2f}   validation {b:5.2f}")
```

```text
too flexible
  n =  50   train  0.66   validation 12.61
  n = 100   train  1.51   validation  3.95
  n = 320   train  2.14   validation  2.85
too simple
  n =  50   train  8.35   validation  9.16
  n = 100   train  8.09   validation  9.15
  n = 320   train  8.61   validation  8.90
```

| What the curves show | Diagnosis | What to try |
|---|---|---|
| training error low, validation error much higher | overfitting | stronger penalty, fewer or better features, more data |
| both errors high and close together | underfitting | weaker penalty, new features, a more flexible model |
| gap still closing at the right end | more data would help | collect more examples |
| both flat and close | more data will not help | change the features or the model |

**Check yourself:** (1) Would a million more hive weeks rescue the thermometer-only model? (2) In the first table, training error rises with $n$. Is that a fault?

<details><summary>Answers</summary>

(1) No. Its curves are flat, and it never sees the flowers or the traffic. (2) No. More examples are harder to fit all at once.
</details>

### 9. Grid search and random search

With several hyperparameters, you search combinations. **Grid search** (`GridSearchCV`) tries every combination of the lists you give. **Random search** (`RandomizedSearchCV`) draws `n_iter` combinations from distributions; `loguniform(a, b)` spreads draws evenly over powers of ten.

```python
from scipy.stats import loguniform, uniform
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

enet = Pipeline([("scale", StandardScaler()), ("model", ElasticNet(max_iter=100_000))])
grid = {"model__alpha": np.logspace(-2, 1, 7), "model__l1_ratio": [0.2, 0.5, 0.8, 1.0]}
space = {"model__alpha": loguniform(1e-2, 1e1),
         "model__l1_ratio": uniform(0.2, 0.8)}         # uniform(start, width)

common = dict(cv=cv, scoring="neg_mean_squared_error")
grid_search = GridSearchCV(enet, grid, **common)
random_search = RandomizedSearchCV(enet, space, n_iter=28, random_state=0, **common)

for name, search in [("grid", grid_search), ("random", random_search)]:
    search.fit(X_train, y_train)
    a, r = search.best_params_["model__alpha"], search.best_params_["model__l1_ratio"]
    print(f"{name:6s} alpha {a:.3f}  l1_ratio {r:.2f}  CV MSE {-search.best_score_:.2f}")
```

```text
grid   alpha 0.316  l1_ratio 0.50  CV MSE 2.68
random alpha 0.234  l1_ratio 0.65  CV MSE 2.67
```

`max_iter=100_000` gives the solver enough steps to converge. Both searches fitted $28 \times 5 = 140$ models. With `refit=True`, the default, each then fits the winning setting once more on all the data passed to `fit`, and `search.predict` uses that model. The attribute `cv_results_` holds every candidate's scores, including `mean_test_score`, `std_test_score` (spread over folds) and `rank_test_score`. Random search often does better for the same budget when only some hyperparameters matter: 25 grid points over two settings try just 5 values of each, while 25 random draws try 25 values of each.

The scores of the best few candidates often differ by less than their spread across folds. The **one-standard-error rule** says you may prefer the simplest model whose score is within one **standard error** of the best (the standard deviation of the fold scores divided by $\sqrt{5}$). Fold scores are not independent, so treat this as a rule of thumb. `refit` also accepts a function that receives `cv_results_` and returns the index to use. The code below divides by $\sqrt{5-1}$ because `std_test_score` is computed with 5 in the denominator instead of $5-1$; the result is the same standard error.

```python
def one_se_rule(results):
    mean = results["mean_test_score"]
    se = results["std_test_score"] / np.sqrt(5 - 1)        # 5 folds
    best = mean.argmax()
    good_enough = np.flatnonzero(mean >= mean[best] - se[best])
    return good_enough.max()          # alphas ascend, so this is the strongest penalty

lasso_pipe = Pipeline([("scale", StandardScaler()), ("model", Lasso(max_iter=100_000))])
alpha_grid = {"model__alpha": np.logspace(-2, 1, 19)}

for name, refit in [("best score", True), ("one-SE rule", one_se_rule)]:
    search = GridSearchCV(lasso_pipe, alpha_grid, refit=refit, **common)
    search.fit(X_train, y_train)
    score = -search.cv_results_["mean_test_score"][search.best_index_]
    used = np.count_nonzero(search.best_estimator_[-1].coef_)
    print(f"{name:11s} alpha {search.best_params_['model__alpha']:.3f}  "
          f"CV MSE {score:.2f}  features used {used}")
```

```text
best score  alpha 0.147  CV MSE 2.69  features used 14
one-SE rule alpha 0.316  CV MSE 2.79  features used 8
```

To spend a computing budget well, count fits first: candidates times folds. Start with a coarse logarithmic grid, then refine around the best region. Tune the settings that matter most, use `n_jobs` to run fits in parallel if memory allows, and stop when gains are smaller than the fold-to-fold spread. Two smarter strategies exist: **Bayesian optimization** fits a model of score against settings to pick the next trial, and **successive halving** (`HalvingGridSearchCV`, experimental) tests many candidates cheaply and gives more data only to the good ones.

**Check yourself:** (1) A $6 \times 5$ grid with 10 folds: how many fits, including the refit? (2) Why `loguniform` for `alpha`?

<details><summary>Answers</summary>

(1) $6 \times 5 \times 10 + 1 = 301$. (2) The interesting values span several powers of ten, and a plain uniform draw on 0.01 to 10 would fall above 1 about nine times in ten.
</details>

### 10. How good is the tuned model really?

`best_score_` is the highest of many noisy scores, so it is **optimistic**: part of the winner's lead is luck on those particular folds. A simulation makes this visible. The 50 features and the target below are independent noise, so no model can truly do better than an MSE of 1. The hyperparameter is which single feature to use.

**Nested cross-validation** fixes the estimate. An **outer** loop holds out a fold; the whole search, with its own **inner** cross-validation, runs on the rest; the winner is scored on the held-out fold, which played no part in choosing it.

```python
def line_mse(X, y, train, test):
    """Fit one least-squares line per feature on train; return each line's test MSE."""
    dx = X[train] - X[train].mean(axis=0)
    w = dx.T @ (y[train] - y[train].mean()) / (dx**2).sum(axis=0)
    pred = y[train].mean() + (X[test] - X[train].mean(axis=0)) * w
    return ((y[test, None] - pred) ** 2).mean(axis=0)

def cv_mse(X, y, rows, rng):
    folds = np.array_split(rng.permutation(rows), 5)
    return np.mean([line_mse(X, y, np.setdiff1d(rows, f), f) for f in folds], axis=0)

rng = np.random.default_rng(0)
rows, best_scores, nested_scores = np.arange(40), [], []
for repeat in range(300):
    X, y = rng.standard_normal((40, 50)), rng.standard_normal(40)
    best_scores.append(cv_mse(X, y, rows, rng).min())       # what a search reports
    errors = []
    for test in np.array_split(rng.permutation(rows), 5):
        rest = np.setdiff1d(rows, test)
        j = cv_mse(X, y, rest, rng).argmin()                # choose without the test fold
        errors.append(line_mse(X, y, rest, test)[j])
    nested_scores.append(np.mean(errors))

print(f"best CV score, average  {np.mean(best_scores):.2f}")
print(f"nested CV, average      {np.mean(nested_scores):.2f}")
```

```text
best CV score, average  0.92
nested CV, average      1.24
```

The search reports 0.92, better than is possible. Nested CV reports 1.24, correctly saying that picking a "best" noise feature is worse than predicting the mean. It scores the **procedure** "tune, then fit"; the model you ship comes from running the search on all the training data. In scikit-learn, nesting means passing a search object to `cross_val_score`, as the mini-project does.

A **test set** serves the same purpose once: keep it aside from the start, finish every choice, then score the final model. If you change something because of that score, it has become a validation set.

**Check yourself:** (1) Why is `best_score_` optimistic? (2) Does nested CV return one best `alpha`?

<details><summary>Answers</summary>

(1) It was selected for being the highest, so it includes whatever luck helped it win. (2) No. Each outer fold may choose its own; it estimates how well the procedure does.
</details>

### 11. Mini-project: from raw readings to one test score

Put the pieces together for the beekeeper. One search chooses both the kind of model and its settings: a parameter grid may be a list of dictionaries, and a whole pipeline step (`"model"`) may be a candidate.

```python
from sklearn.model_selection import cross_val_score

outer = KFold(n_splits=5, shuffle=True, random_state=1)
candidates = [
    {"model": [Ridge()], "model__alpha": np.logspace(-1, 3, 13)},
    {"model": [Lasso(max_iter=100_000)], "model__alpha": np.logspace(-2, 1, 10)},
    {"model": [ElasticNet(max_iter=100_000)], "model__alpha": np.logspace(-2, 1, 10),
     "model__l1_ratio": [0.2, 0.5, 0.8]},
]
search = GridSearchCV(ridge, candidates, **common)
estimate = -cross_val_score(search, X_train, y_train, cv=outer,
                            scoring="neg_mean_squared_error").mean()
search.fit(X_train, y_train)                     # all choices are made here

X_test, y_test = make_hive_weeks(1000, seed=3)   # opened once, after all choices
final = search.best_estimator_
chosen = search.best_params_
print("chosen:", type(chosen["model"]).__name__, f"alpha {chosen['model__alpha']:.3f}",
      "l1_ratio", chosen.get("model__l1_ratio"))
print(f"nested CV estimate {estimate:.2f}")
print(f"test MSE           {mse(final, X_test, y_test):.2f}")
print(f"baseline test MSE  {np.mean((y_test - y_train.mean()) ** 2):.2f}")
print("features used:", np.count_nonzero(final["model"].coef_), "of 40")
```

```text
chosen: ElasticNet alpha 0.215 l1_ratio 0.8
nested CV estimate 2.96
test MSE           2.77
baseline test MSE  9.52
features used: 14 of 40
```

The test MSE is near the noise floor of 2.25 and far below the baseline, and the nested estimate is close to it. With only 60 training examples, expect such estimates to move by a few tenths from one sample to another.

## Common mistakes

- **Comparing `alpha` across `Ridge` and `Lasso`.** Their costs are scaled differently.
- **Penalizing unscaled features**, or fitting the scaler before cross-validation. Put it in the `Pipeline`.
- **Reading lasso's zeros as "these features do not matter".** Correlated features stand in for each other.
- **Searching on a linear scale**, such as `np.linspace(0.001, 100, 10)`, which puts almost no points below 1.
- **Quoting `best_score_` as the expected performance**, or going back to tune after seeing the test score.

## Why this matters for AI/ML

- Gene measurements, text counts and sensor logs often have more features than examples. Least squares then has no unique answer, and a penalty makes the problem usable.
- Weight decay is a standard setting when training large neural networks, usually applied through AdamW. It is tuned alongside the learning rate and batch size, often by random search on logarithmic scales.
- Logistic regression and support vector machines have `C`, the inverse of a penalty strength. Trees have depth limits and boosting has a learning rate. The curves, searches and honest scoring on this page apply to each of these later models.

## Summary

- Many or correlated features allow large, unstable weights that fit noise.
- Ridge shrinks all weights, most where the data say least; lasso soft-thresholds and produces zeros; elastic net mixes the two.
- Standardize inside a `Pipeline`, leave the intercept unpenalized, and remember how each class scales `alpha`.
- Validation curves choose a setting; learning curves tell you whether data or flexibility is missing.
- Search on logarithmic scales, expect the best score to be optimistic, and open the test set once.
- Next, [logistic regression](../logistic-regression-and-naive-bayes/README.md) uses the same penalties to classify.

## Further reading

See [resources.md](resources.md).

## Practice

- [Notebook](notebook.ipynb): the same ideas on invented cheese-ripening data.

  | Lesson section | Notebook section |
  |---|---|
  | 1 to 3. Symptom, ridge, scaling | 1. Too many readings, 2. Ridge from scratch, 3. Units |
  | 4 to 6. Lasso, elastic net, weight decay | 4. Soft thresholding, 5. Correlated features, 6. Paths, 7. Weight decay |
  | 7 and 8. Curves | 8. Validation curve, 9. Learning curves |
  | 9 to 11. Search and honest scores | 10. Grid and random search, 11. Nested CV, 12. One test score |

- [Exercises](exercises/problems.md) (with [solutions](exercises/solutions.md)): eleven problems, easy to harder.
- [Assignment](assignment.md): tune a penalized model that predicts an ice rink's electricity use, and check it with a script.

---

[← Previous: Linear Regression](../linear-regression/README.md) | [Next: Logistic Regression and Naive Bayes →](../logistic-regression-and-naive-bayes/README.md)
