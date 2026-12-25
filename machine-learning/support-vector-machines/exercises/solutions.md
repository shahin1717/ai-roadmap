# Solutions: Support Vector Machines

Worked answers to the [problems](problems.md). Back to the [topic](../README.md). Code under one heading runs on its own together with the data block of that problem, and other correct solutions exist.

## 1. Distances to a line

$\lVert w \rVert = \sqrt{9 + 16} = 5$.

1. $A$ has score $-12$ and distance $12/5 = 2.4$. $B$ has score $12 + 12 - 12 = 12$ and distance 2.4. $C$ has score $6 + 6 - 12 = 0$: it lies on the line.
2. Divide by 12: $w = (0.25, 1/3)$, $b = -1$. Now $\lVert w \rVert = 5/12$ and the width is $2 / (5/12) = 4.8$, which is $2.4 + 2.4$.

## 2. Slack by hand

| Example | $y f(x)$ | slack |
|---|---|---|
| $(3,1)$, $+1$ | 2 | 0 |
| $(1,0.5)$, $+1$ | 0.5 | 0.5 |
| $(1,2)$, $+1$ | -1 | 2 |
| $(0,2)$, $-1$ | 2 | 0 |

The objective is $\tfrac12 \lVert w \rVert^2 + C \sum \xi = 1 + 2 \times 2.5 = 6$. With $n = 4$, $\lambda = 1/8$ and $J = 2.5/4 + \tfrac1{16} \times 2 = 0.75$. Then $nC \cdot J = 8 \times 0.75 = 6$.

## 3. One subgradient step

At the start every $y f(x)$ is 0, so all three are short of 1, and the cost is 1.

```math
g_w = 0 - \tfrac13 (1 + 1 + 2) = -\tfrac43, \qquad g_b = -\tfrac13 (-1 + 1 + 1) = -\tfrac13.
```

A step of size 1 gives $w = 4/3$, $b = 1/3$. The values $y f(x)$ are now $1, 5/3, 3$. No loss is left, so the cost is only the penalty, $\tfrac14 \times 16/9 = 0.44$. With slope 0 at the corner, the subgradient is $g_w = \lambda w = 2/3$ and $g_b = 0$: the next step shrinks $w$, and the first example then falls inside the street again.

## 4. From multipliers to a model

1. $`w = 0.25\,(3,4) - 0.25\,(1,2) = (0.5, 0.5)`$. The point $(3,4)$ has $y f = 1$, so $3.5 + b = 1$ and $b = -2.5$.
2. $f(5,1) = 0.5$: class $+1$, and inside the street since it is below 1. $f(0,0) = -2.5$: class $-1$, outside.
3. The width is $2/\sqrt{0.5} = 2.83$ and the distance between the support vectors is $\sqrt{8} = 2.83$. With two support vectors, the street runs across the segment that joins them.

## 5. Kernels by hand

1. $\phi(x) = (1, \sqrt2 x, x^2)$, since $1 + 2xz + x^2 z^2 = (xz + 1)^2$.
2. $f(x) = -e^{-x^2/2} + e^{-(x-2)^2/2}$. At 0.5 it is $-0.882 + 0.325 = -0.558$. At 1 the two cancel: 0, the boundary. At 4 it is $-0.0003 + 0.135 = 0.135$. Far away both terms vanish and $f(x)$ approaches $b = 0$.

## 6. Class weights in the hinge loss

With $c_i = 5$ for class $+1$ and $c_i = 1$ otherwise:

```math
J(w, b) = \frac1n \sum_{i=1}^{n} c_i \max(0, 1 - y_i f(x_i)) + \frac{\lVert w \rVert^2}{2 n C}.
```

```python
from sklearn.svm import SVC


def fit_weighted(Z, y, weight, C=1.0, steps=20_000):
    lam, c = 1 / (len(y) * C), np.where(y == 1, weight, 1.0)
    w, b, best = np.zeros(Z.shape[1]), 0.0, (np.inf, None, None)
    for t in range(1, steps + 1):
        short = y * (Z @ w + b) < 1
        gw = lam * w - (c * y)[short] @ Z[short] / len(y)
        gb = -(c * y)[short].sum() / len(y)
        w, b = w - gw / np.sqrt(t), b - gb / np.sqrt(t)
        J = np.mean(c * np.maximum(0, 1 - y * (Z @ w + b))) + lam / 2 * w @ w
        if J < best[0]:
            best = (J, w, b)
    return best[1], best[2]


w, b = fit_weighted(Z, y, 5)
svc = SVC(kernel="linear", class_weight={1: 5}, tol=1e-6).fit(Z, y)
print("mine: ", w.round(2), round(float(b), 2))
print("SVC:  ", svc.coef_[0].round(2), round(float(svc.intercept_[0]), 2))
for name, weight in [("no weight", 1), ("weight 5 ", 5)]:
    w, b = fit_weighted(Z, y, weight)
    print(name, "recall of class +1:", round(float(np.mean((Z @ w + b)[y == 1] > 0)), 2))
```

```text
mine:  [1.28 0.66] -1.89
SVC:   [1.28 0.66] -1.89
no weight recall of class +1: 0.51
weight 5  recall of class +1: 0.73
```

The recall here is measured on the training data, to show the direction of the effect. A higher weight moves the boundary toward the common class, which also raises the number of false alarms.

## 7. What `gamma="scale"` sees

```python
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

gamma = 1 / (X.shape[1] * X.var())
print(f"gamma = {gamma:.2e}")
print("kernel for 3 degrees apart:", round(float(np.exp(-gamma * 3**2)), 6))
print("raw:   ", cross_val_score(SVC(), X, y, cv=5).mean().round(2))
print("scaled:", cross_val_score(make_pipeline(StandardScaler(), SVC()), X, y, cv=5).mean().round(2))
```

```text
gamma = 5.64e-08
kernel for 3 degrees apart: 0.999999
raw:    0.53
scaled: 0.94
```

The variance is taken over all numbers in `X` at once, and the pressures, in the thousands, make it enormous. `gamma` comes out so small that 3 degrees apart gives a kernel value of almost 1: the model cannot tell the two apart, while pressure differences of hundreds of units still count. Standardizing gives both columns the same spread.

## 8. Leave one out

If the example left out is not a support vector, its $\alpha$ is 0, and the model fitted without it is the same model. That model already had $y f(x) \ge 1$ for it, so it is classified correctly. Errors can happen only when a support vector is left out, so the number of errors is at most the number of support vectors. This needs `gamma` to stay the same in every fit, so set it to a number.

```python
from sklearn.model_selection import LeaveOneOut, cross_val_score
from sklearn.svm import SVC

for C in [0.1, 1, 100]:
    model = SVC(C=C, gamma=0.5, tol=1e-6)
    errors = 1 - cross_val_score(model, X, y, cv=LeaveOneOut()).mean()
    share = len(model.fit(X, y).support_) / len(y)
    print(f"C={C:>5}: leave-one-out error {errors:.3f}, share of support vectors {share:.3f}")
```

```text
C=  0.1: leave-one-out error 0.200, share of support vectors 0.925
C=    1: leave-one-out error 0.175, share of support vectors 0.512
C=  100: leave-one-out error 0.150, share of support vectors 0.312
```

The bound can be very loose. At `C=0.1` it only says that the error is at most 0.925, which tells you nothing useful, although the model is far better than that.

## 9. Find the mistake

They tried 49 settings and kept the best **test** score, so the test set chose the model. With 20 test rows, one of 49 settings is often lucky. The honest version chooses the setting by cross-validation on the training rows and uses the test rows once.

```python
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.svm import SVC

values = [0.001, 0.01, 0.1, 1, 10, 100, 1000]
honest = []
for seed in range(20):
    rng = np.random.default_rng(seed)
    X, y = rng.normal(0, 1, (60, 5)), rng.integers(0, 2, 60)
    A, B, a, b = train_test_split(X, y, test_size=20, random_state=0)
    search = GridSearchCV(SVC(), {"C": values, "gamma": values}, cv=5).fit(A, a)
    honest.append(search.score(B, b))
print(f"average honest accuracy: {np.mean(honest):.2f}")
```

```text
average honest accuracy: 0.51
```

## 10. Costs and calibrated probabilities

```python
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

base = make_pipeline(StandardScaler(), SVC())
calibrated = CalibratedClassifierCV(base, ensemble=False, cv=5).fit(X_train, y_train)
risk = calibrated.predict_proba(X_test)[:, 1]
choices = {"SVC.predict": base.fit(X_train, y_train).predict(X_test) == 1,
           "probability above 0.5": risk > 0.5,
           "probability above 1/20": risk > 1 / 20}
for name, inspect in choices.items():
    missed = int(np.sum(~inspect & (y_test == 1)))
    needless = int(np.sum(inspect & (y_test == 0)))
    print(f"{name:23s} missed {missed:3d}, needless {needless:3d}, cost {20 * missed + needless}")
```

```text
SVC.predict             missed  43, needless  25, cost 885
probability above 0.5   missed  39, needless  26, cost 806
probability above 1/20  missed   5, needless 161, cost 261
```

Inspecting a part with fault probability $p$ costs $1 - p$ on average (the needless case) and skipping it costs $20p$. Inspect when $20p > 1 - p$, that is $p > 1/21$, close to 1/20. Both of the first two rules act as if the two mistakes cost the same. The threshold works only as well as the probabilities, which is why they were calibrated.
