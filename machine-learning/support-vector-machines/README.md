# Support Vector Machines

**Course:** [Machine Learning](../README.md) · **Hands-on:** [notebook.ipynb](notebook.ipynb) · **Practice:** [exercises](exercises/problems.md), [assignment](assignment.md)

A small chocolate workshop wants to know, before a batch is poured, whether the bars will set glossy or dull. Many lines can separate the two groups in last month's records. A support vector machine (SVM) picks the one that leaves the most room on both sides. The answer turns out to depend on only some of the examples, and one extra idea, the kernel, lets the same method draw curved boundaries.

## Learning goals

By the end of this topic you can:

- compute the distance from a point to a boundary and the width of the margin, and say what hard and soft margin SVMs minimize;
- write the SVM as hinge loss plus an L2 penalty, train a linear one with NumPy, and match scikit-learn;
- say what `C` does, identify support vectors, and use the dual to explain why the other examples drop out;
- use polynomial and RBF kernels, and rebuild a prediction from the stored support vectors;
- tune `C` and `gamma` on scaled features, and turn scores into probabilities when you need them;
- decide when an SVM is a sensible choice and when to use something else.

## Prerequisites

- [Logistic regression](../logistic-regression-and-naive-bayes/README.md#2-the-decision-boundary-and-the-weight-vector) (decision boundaries, [log loss](../logistic-regression-and-naive-bayes/README.md#3-log-loss-and-gradient-descent)) and the [dot product](../../math/linear-algebra/vectors-and-matrices/README.md#2-length-and-the-dot-product).
- [Constrained optimization and KKT](../../math/calculus-and-optimization/constrained-optimization-and-kkt/README.md#4-inequality-constraints-and-the-kkt-conditions), mainly for section 4.
- [Regularization](../regularization-and-hyperparameter-tuning/README.md), [feature scaling](../feature-engineering-and-scaling/README.md) and [cross-validation](../knn-and-model-evaluation/README.md#5-cross-validation). Python 3.10 or newer with NumPy, scikit-learn and Matplotlib.

## Outline

Linear: [margin](#1-the-widest-street), [hard and soft margin](#2-hard-margin-soft-margin-and-c), [hinge loss](#3-hinge-loss-and-a-linear-svm-from-scratch), [support vectors and the dual](#4-support-vectors-and-the-dual). Curved: [kernels](#5-the-kernel-trick), [RBF](#6-the-rbf-kernel), [scaling and tuning](#7-scaling-c-and-gamma). Around the model: [classes and probabilities](#8-several-classes-and-probabilities), [regression](#9-support-vector-regression), [cost](#10-cost-and-when-to-use-an-svm), then a [mini-project](#mini-project-a-fair-comparison).

> [!NOTE]
> **Concept ownership.** This topic teaches margins, hinge loss, support vectors, the SVM dual and kernels. KKT, penalties, scaling and evaluation are recapped and linked (see the [ownership map](../../docs/design-notes.md)).

| Left for later | Where |
|---|---|
| Explaining why a model made one prediction | [Explainability and error analysis](../explainability-and-error-analysis/README.md) |
| Trees and boosting, the main alternatives on tables | [Gradient boosting](../gradient-boosting/README.md) |
| Learning the features instead of choosing a kernel | [Neural network basics](../../deep-learning/neural-network-basics/README.md) |

## Key intuition

| Word | Meaning |
|---|---|
| score $f(x) = w \cdot x + b$ | positive on one side of the boundary, negative on the other |
| margin | the empty room between the boundary and the nearest examples |
| support vector | a training example that the fitted boundary depends on |
| slack | how far an example falls short of being safely on its own side |
| kernel | a similarity function that takes the place of a dot product |

Here $x_i$ is one example with $p$ features, $n$ is the number of examples, $w$ holds the weights and $b$ is the intercept. In SVM formulas the target $y_i$ is $-1$ or $+1$. scikit-learn accepts any two labels and treats the second of `classes_` as $+1$. All data here is invented. Run the code blocks in order in one Python session.

### 1. The widest street

Think of the boundary as the centre line of a street that must contain no examples. Among all separating lines, the SVM takes the one with the widest street. To measure width we need the distance from a point to a boundary. The weight vector $w$ is [perpendicular to the boundary](../logistic-regression-and-naive-bayes/README.md#2-the-decision-boundary-and-the-weight-vector), so walking a distance $d$ straight away from it changes the score by $`d\,\lVert w \rVert`$. The score is zero on the boundary, so

```math
\text{distance from } x \text{ to the boundary} = \frac{\lvert w \cdot x + b \rvert}{\lVert w \rVert}.
```

Take three examples of class $-1$ at $(0,2)$, $(2,0)$, $(0,0)$ and three of class $+1$ at $(3,3)$, $(4,3)$, $(3,5)$. For the line $x_1 + x_2 - 4 = 0$, the point $(3,3)$ has score 2 and $\lVert w \rVert = \sqrt{2}$, so its distance is $2/\sqrt{2} = 1.41$. The point $(0,2)$ is at the same distance on the other side, and $(0,0)$ is at $4/\sqrt{2} = 2.83$.

Multiplying $w$ and $b$ by 10 keeps the line and multiplies every score by 10, so we may choose the scale. The SVM chooses it so that the nearest examples have $y f(x) = 1$. Then the nearest distance is $`1/\lVert w \rVert`$ and the width of the whole street is $`2/\lVert w \rVert`$. Here that means dividing by 2: $w = (0.5, 0.5)$, $b = -2$, width $2/0.707 = 2.83$. Some books call the half width $`1/\lVert w \rVert`$ the margin and others the full width; on this page the width is $`2/\lVert w \rVert`$. The vertical line $x_1 = 2.5$ also separates the six points, but $(2,0)$ and $(3,3)$ are only 0.5 from it, so its widest street is 1.

![Six points in two classes. A solid diagonal boundary has two dashed edges through three circled support vectors, and a dotted vertical line separates the classes with much less room.](assets/street.png)

*Both lines classify all six points correctly. The diagonal one leaves almost three times as much room.*

**Check yourself:** (1) How far is $(1, 1)$ from the line $3x_1 + 4x_2 - 12 = 0$? (2) A street has $w = (3, 4)$ in the scaled form. How wide is it?

<details><summary>Answers</summary>

(1) $\lvert 3 + 4 - 12 \rvert / 5 = 1$. (2) $2/5 = 0.4$.
</details>

### 2. Hard margin, soft margin and C

A wide street means a short $w$. The **hard-margin SVM** therefore solves

```math
\min_{w,\,b}\ \tfrac12 \lVert w \rVert^2 \quad \text{subject to} \quad y_i (w \cdot x_i + b) \ge 1 \ \text{ for every } i.
```

The constraints put every example on its own side, outside the street. The problem is [convex](../../math/calculus-and-optimization/constrained-optimization-and-kkt/README.md#2-convex-sets-and-convex-functions), so there is one best street, and the KKT topic solves a [small case with SciPy](../../math/calculus-and-optimization/constrained-optimization-and-kkt/README.md#hard-margin-svm-complementary-slackness-picks-the-support-vectors). It breaks easily on real data: one unusual example can shrink the street to a sliver, and overlapping classes leave no solution at all.

The **soft margin** lets examples break the rule at a price. Each gets a **slack** $\xi_i \ge 0$:

```math
\min_{w,\,b,\,\xi}\ \tfrac12 \lVert w \rVert^2 + C \sum_{i=1}^{n} \xi_i \quad \text{subject to} \quad y_i f(x_i) \ge 1 - \xi_i, \quad \xi_i \ge 0.
```

At the optimum $\xi_i = \max(0,\ 1 - y_i f(x_i))$. It is 0 for an example safely outside the street, between 0 and 1 inside the street on the correct side, and above 1 on the wrong side. With $w = (0.5, 0.5)$, $b = -2$, a $+1$ example at $(3, 2)$ has $f = 0.5$ and $\xi = 0.5$, and one at $(2, 1)$ has $f = -0.5$ and $\xi = 1.5$.

`C` is the price per unit of slack. A small `C` accepts violations to get a wide street and short weights, which is **more regularization**. A large `C` gives up width to reduce violations. With rare classes, `class_weight` gives each class its own price ([class weights](../imbalanced-data/README.md#5-class-weights-and-random-resampling)).

The workshop stores finished bars and some of them **bloom** (grow pale streaks). The features are room temperature in °C and humidity in percent. A huge `C` stands in for the hard margin:

```python
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X_hand = np.array([[0, 2], [2, 0], [0, 0], [3, 3], [4, 3], [3, 5]], float)
y_hand = np.array([-1, -1, -1, 1, 1, 1])
hard = SVC(kernel="linear", C=1e10).fit(X_hand, y_hand)
print("six points: w =", hard.coef_[0].round(3), " b =", hard.intercept_.round(3))


def make_bloom(n=200, seed=3):
    rng = np.random.default_rng(seed)
    room = rng.uniform(14, 30, n).round(1)
    humid = rng.uniform(30, 75, n).round(1)
    score = 0.45 * (room - 22) + 0.12 * (humid - 52) + rng.normal(0, 1.0, n)
    return np.column_stack([room, humid]), np.where(score > 0, 1, -1)


X_bloom, y_bloom = make_bloom()
Z = StandardScaler().fit_transform(X_bloom)          # we only describe the fit, so no split yet
for C in [0.01, 1, 100]:
    m = SVC(kernel="linear", C=C).fit(Z, y_bloom)
    print(f"C={C:>6}: width {2 / np.linalg.norm(m.coef_[0]):.2f}, support vectors {len(m.support_):3d},"
          f" training mistakes {(m.predict(Z) != y_bloom).sum()}")
```

```text
six points: w = [0.5 0.5]  b = [-2.]
C=  0.01: width 2.55, support vectors 164, training mistakes 28
C=     1: width 0.78, support vectors  72, training mistakes 25
C=   100: width 0.63, support vectors  65, training mistakes 25
```

![Two panels of the same two-class data. With C of 0.01 the dashed street is very wide and holds most of the points. With C of 100 it is narrow and circles mark fewer support vectors.](assets/soft-margin-c.png)

*Small `C` on the left, large `C` on the right. The width changes far more than the direction of the boundary.*

**Check yourself:** (1) Your model overfits. Raise or lower `C`? (2) What is the slack of an example of class $-1$ with score $0.4$?

<details><summary>Answers</summary>

(1) Lower it. (2) $y f = -0.4$, so $\xi = 1.4$: it is on the wrong side.
</details>

### 3. Hinge loss and a linear SVM from scratch

Put $\xi_i = \max(0, 1 - y_i f(x_i))$ into the objective and divide by $nC$. The constraints vanish:

```math
J(w, b) = \frac1n \sum_{i=1}^{n} \max\big(0,\ 1 - y_i f(x_i)\big) + \frac{\lambda}{2} \lVert w \rVert^2, \qquad \lambda = \frac{1}{nC}.
```

So a linear SVM is an average loss plus an [L2 penalty](../regularization-and-hyperparameter-tuning/README.md#2-ridge-regression), and the intercept is not penalized. Write $m = y f(x)$. The loss $\max(0, 1-m)$ is the **hinge loss**.

At $m = -2,\ 0,\ 0.5,\ 1,\ 3$ the hinge loss is $3,\ 1,\ 0.5,\ 0,\ 0$, and the [log loss](../logistic-regression-and-naive-bayes/README.md#3-log-loss-and-gradient-descent) $\ln(1 + e^{-m})$ is $2.13,\ 0.69,\ 0.47,\ 0.31,\ 0.05$. The zero-one loss, 1 for a mistake ($m \le 0$) and 0 otherwise, is $1,\ 1,\ 0,\ 0,\ 0$.

![Loss against y times f(x). Zero-one loss is a step at zero. Hinge loss is a straight ramp that reaches zero at 1. Log loss is a smooth curve that stays above zero.](assets/losses.png)

*Hinge loss is exactly zero beyond 1, and log loss only approaches zero.*

Zero-one loss counts mistakes, but it is flat almost everywhere and gives gradient descent nothing to follow. Hinge and log loss are convex stand-ins for it. Once an example has $m > 1$, hinge loss stops caring about it, while log loss still pushes it a little further.

Hinge loss has a corner at $m = 1$, where there is no single derivative. Any slope between the two sides works, and such a slope is called a **subgradient**. Using slope 0 at the corner,

```math
g_w = \lambda w - \frac1n \sum_{m_i < 1} y_i x_i, \qquad g_b = -\frac1n \sum_{m_i < 1} y_i.
```

**Subgradient descent** is [gradient descent](../../math/calculus-and-optimization/gradient-descent-and-its-variants/README.md#1-gradient-descent-walk-downhill) with these. A single step can raise the cost, so we shrink the step size as $1/\sqrt{t}$ and keep the best point seen.

```python
def cost(w, b, Z, y, lam):
    return np.mean(np.maximum(0, 1 - y * (Z @ w + b))) + lam / 2 * w @ w


def fit_hinge(Z, y, lam, steps=20_000):
    w, b, best = np.zeros(Z.shape[1]), 0.0, (np.inf, None, None)
    for t in range(1, steps + 1):
        short = y * (Z @ w + b) < 1                       # inside the street or wrong side
        gw = lam * w - y[short] @ Z[short] / len(y)
        gb = -y[short].sum() / len(y)
        w, b = w - gw / np.sqrt(t), b - gb / np.sqrt(t)
        J = cost(w, b, Z, y, lam)
        if J < best[0]:
            best = (J, w, b)
    return best[1], best[2]


from sklearn.linear_model import SGDClassifier
from sklearn.svm import LinearSVC

C = 1.0
lam = 1 / (len(y_bloom) * C)                              # the mapping between C and lambda
svc = SVC(kernel="linear", C=C, tol=1e-6).fit(Z, y_bloom)
fits = {"NumPy": fit_hinge(Z, y_bloom, lam)}
for name, m in [("SVC", svc),
                ("LinearSVC matched", LinearSVC(C=C, loss="hinge", intercept_scaling=10, tol=1e-6, max_iter=1_000_000)),
                ("LinearSVC default", LinearSVC(C=C)),
                ("SGD", SGDClassifier(loss="hinge", alpha=lam, tol=1e-6, max_iter=10_000, random_state=0))]:
    m.fit(Z, y_bloom)
    fits[name] = (m.coef_[0], m.intercept_[0])
for name, (w, b) in fits.items():
    print(f"{name:18s} w = {w.round(2)}  b = {float(b):.2f}  cost = {cost(w, b, Z, y_bloom, lam):.5f}")
```

```text
NumPy              w = [2.05 1.49]  b = 0.14  cost = 0.33542
SVC                w = [2.06 1.5 ]  b = 0.14  cost = 0.33542
LinearSVC matched  w = [2.06 1.5 ]  b = 0.14  cost = 0.33542
LinearSVC default  w = [1.03 0.77]  b = 0.06  cost = 0.38616
SGD                w = [2.33 1.39]  b = 0.18  cost = 0.34363
```

The NumPy loop reaches the same cost as `SVC` to about five decimals. `LinearSVC` matches when you ask for the hinge loss and set `intercept_scaling` high, which makes the penalty on $b$ small. These "linear SVMs" do not all minimize $J$ by default:

| Estimator | Loss | Penalizes $b$? | Strength |
|---|---|---|---|
| `SVC(kernel="linear")` | hinge, summed | no | `C` $= 1/(n\lambda)$ |
| `LinearSVC()` by default | **squared** hinge, summed | **yes** | `C` $= 1/(n\lambda)$ |
| `SGDClassifier(loss="hinge")` | hinge, averaged | no | `alpha` $= \lambda$ |
| `LogisticRegression()` | log loss, summed | no (default solver) | `C` $= 1/(n\lambda)$ |

The default `LinearSVC` minimizes a different function, so its weights and best `C` differ. `SGDClassifier` takes noisy steps one example at a time and lands near the optimum.

**Check yourself:** (1) With $n = 500$ and `C=0.1`, what `alpha` gives `SGDClassifier` the same objective? (2) Which examples contribute to the subgradient?

<details><summary>Answers</summary>

(1) $1/(500 \times 0.1) = 0.02$. (2) Those with $y f(x) < 1$. The penalty term adds $\lambda w$ on top.
</details>

### 4. Support vectors and the dual

An example with $y f(x) > 1$ has zero loss, and moving it a little changes nothing. Only examples with $y f(x) \le 1$ can hold the street in place, and the ones that do are the **support vectors**. The [dual problem](../../math/calculus-and-optimization/constrained-optimization-and-kkt/README.md#5-duality-gently), a second view of the same optimization with one unknown per example, shows why the others drop out.

Give each margin constraint a multiplier $\alpha_i \ge 0$ and each $\xi_i \ge 0$ a multiplier $\beta_i \ge 0$, and form the Lagrangian. Setting its derivatives to zero gives $`w = \sum_i \alpha_i y_i x_i`$ (for $w$), $\sum_i \alpha_i y_i = 0$ (for $b$) and $\alpha_i + \beta_i = C$ (for $\xi_i$). Put these back, and the slacks, $w$ and $b$ all cancel:

```math
\max_{\alpha}\ \sum_i \alpha_i - \tfrac12 \sum_i \sum_j \alpha_i \alpha_j y_i y_j\, (x_i \cdot x_j) \quad \text{subject to} \quad 0 \le \alpha_i \le C, \ \ \sum_i \alpha_i y_i = 0.
```

[Complementary slackness](../../math/calculus-and-optimization/constrained-optimization-and-kkt/README.md#4-inequality-constraints-and-the-kkt-conditions) then sorts the examples. If $\alpha_i = 0$, then $y_i f(x_i) \ge 1$ and the example plays no part. If $0 < \alpha_i < C$, it sits exactly on an edge, $y_i f(x_i) = 1$. If $\alpha_i = C$, then $y_i f(x_i) \le 1$: on an edge, inside the street, or wrong.

On the six hand points, $\alpha = 1/8$ for $(0,2)$ and for $(2,0)$, $1/4$ for $(3,3)$ and 0 for the rest. Then $w = \tfrac14 (3,3) - \tfrac18 (0,2) - \tfrac18 (2,0) = (0.5, 0.5)$. The dual value $\sum \alpha_i - \tfrac12 \lVert w \rVert^2 = 0.25$ equals the primal $\tfrac12 \lVert w \rVert^2$, so no other $w$ can do better.

scikit-learn lists the support vectors in `support_` and stores $\alpha_i y_i$ for them in `dual_coef_`. The last lines test the claim about the other examples by refitting without them.

```python
print("hand points, alpha * y:", hard.dual_coef_[0].round(3), "for rows", hard.support_)
sv, a = svc.support_, np.abs(svc.dual_coef_[0])        # svc is the bloom model with C = 1
free = a < C - 1e-8
print(f"{len(sv)} support vectors of {len(y_bloom)}: {free.sum()} with alpha < C, {(~free).sum()} with alpha = C")
print("y f where alpha < C:", (y_bloom[sv] * svc.decision_function(Z[sv]))[free].round(3))
rest = np.delete(np.arange(len(y_bloom)), sv[np.argmax(a)])              # all but one support vector
for name, rows in [("all examples        ", slice(None)), ("support vectors only", sv), ("one of them removed ", rest)]:
    m = SVC(kernel="linear", C=C, tol=1e-6).fit(Z[rows], y_bloom[rows])
    print(name, " w =", m.coef_[0].round(3), " b =", m.intercept_.round(3))
```

```text
hand points, alpha * y: [-0.125 -0.125  0.25 ] for rows [0 1 3]
72 support vectors of 200: 3 with alpha < C, 69 with alpha = C
y f where alpha < C: [1. 1. 1.]
all examples          w = [2.065 1.5  ]  b = [0.135]
support vectors only  w = [2.065 1.5  ]  b = [0.135]
one of them removed   w = [2.162 1.571]  b = [0.189]
```

Dropping all the other examples leaves $w$ and $b$ unchanged, while dropping just one support vector moved them. Notice also where the features appear in the dual: only inside dot products $x_i \cdot x_j$. The same holds for prediction, $`f(x) = \sum_i \alpha_i y_i\, (x_i \cdot x) + b`$.

**Check yourself:** (1) An example is misclassified. What is its $\alpha$? (2) You add 1000 examples far outside the street on their correct sides. What happens to the boundary?

<details><summary>Answers</summary>

(1) $\alpha = C$, the largest value allowed. (2) Nothing. Their $\alpha$ is 0.
</details>

### 5. The kernel trick

A straight boundary is often too simple. You can add [squares and products](../linear-regression/README.md#9-polynomial-features-overfitting-and-extrapolation) as new features, $x \to \phi(x)$, and fit a linear SVM there. As section 4 showed, it only ever needs $\phi(x) \cdot \phi(z)$. A **kernel** $k(x, z)$ computes that number without building $\phi$.

For two features, take $k(x, z) = (x \cdot z + 1)^2$ and

```math
\phi(x) = \big(1,\ \sqrt2 x_1,\ \sqrt2 x_2,\ x_1^2,\ x_2^2,\ \sqrt2 x_1 x_2\big).
```

Check it with $x = (1, 2)$ and $z = (3, -1)$. The short way: $x \cdot z = 1$, so $k = (1+1)^2 = 4$. The long way: the six products are $`1,\ 6,\ -4,\ 9,\ 4,\ -12`$, which also add to 4. In scikit-learn this is `kernel="poly"`, which computes $`(\gamma\, x \cdot z + \text{coef0})^{\text{degree}}`$. A kernel SVM and a linear SVM on the six columns should then be the same model:

```python
def phi(X):
    x1, x2, r = X[:, 0], X[:, 1], np.sqrt(2)
    return np.column_stack([np.ones(len(X)), r * x1, r * x2, x1**2, x2**2, r * x1 * x2])


by_kernel = SVC(kernel="poly", degree=2, gamma=1, coef0=1, tol=1e-8).fit(Z, y_bloom)
by_features = SVC(kernel="linear", tol=1e-8).fit(phi(Z), y_bloom)
gap = np.abs(by_kernel.decision_function(Z) - by_features.decision_function(phi(Z))).max()
print("all scores agree to within 0.001:", bool(gap < 1e-3))
```

```text
all scores agree to within 0.001: True
```

The saving grows quickly. With 100 features, all terms up to degree 3 make 176,851 columns, while the kernel is still one dot product, one addition and one power. A kernel must be the dot product of some $\phi$, so not every similarity you can invent qualifies.

**Check yourself:** (1) What is $(x \cdot z + 1)^2$ for $x = (1, 0)$, $z = (0, 1)$? (2) Does a kernel SVM compute $\phi(x)$ when it predicts?

<details><summary>Answers</summary>

(1) 1. (2) No. It computes only $k(x_i, x)$ for the support vectors.
</details>

### 6. The RBF kernel

The most used kernel is the **radial basis function** (RBF) kernel, the default in `SVC`:

```math
k(x, z) = e^{-\gamma \lVert x - z \rVert^2}.
```

It is a similarity: 1 when the two points coincide, near 0 when they are far apart. With $\gamma = 0.5$, points at distance 0, 1, 2 and 3 get $`1,\ 0.61,\ 0.14,\ 0.01`$. Its $\phi$ has infinitely many columns, which only a kernel can handle. In the prediction $`f(x) = \sum_i \alpha_i y_i\, k(x_i, x) + b`$, each support vector votes for its class, with weight $\alpha_i$, and the vote fades with distance.

The workshop also **tempers** chocolate (cools and stirs it so that it sets glossy). It works only in a window: the right temperature and neither too little nor too much stirring.

```python
from sklearn.model_selection import train_test_split


def make_temper(n=400, seed=5):
    rng = np.random.default_rng(seed)
    temp = rng.uniform(28, 35, n).round(2)                  # degrees Celsius
    stir = rng.uniform(60, 900, n).round()                  # seconds
    off = ((temp - 31.5) / 1.9) ** 2 + ((stir - 480) / 290) ** 2
    return np.column_stack([temp, stir]), (off + rng.normal(0, 0.25, n) < 1.2).astype(int)


X, y = make_temper()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=100, stratify=y, random_state=0)
scaler = StandardScaler().fit(X_train)
Z_train, Z_test = scaler.transform(X_train), scaler.transform(X_test)

rbf = SVC(kernel="rbf", gamma=0.5, C=1).fit(Z_train, y_train)
S = rbf.support_vectors_
K = np.exp(-0.5 * ((Z_test[:, None, :] - S[None, :, :]) ** 2).sum(axis=2))    # test rows by support vectors
by_hand = K @ rbf.dual_coef_[0] + rbf.intercept_[0]
print(f"{len(S)} support vectors out of {len(y_train)}")
print("by hand:     ", by_hand[:4].round(3))
print("scikit-learn:", rbf.decision_function(Z_test)[:4].round(3))
print(f"test accuracy {rbf.score(Z_test, y_test):.2f}, always 'dull' {np.mean(y_test == 0):.2f}")
```

```text
91 support vectors out of 300
by hand:      [-1.452  2.073 -2.083  1.115]
scikit-learn: [-1.452  2.073 -2.083  1.115]
test accuracy 0.90, always 'dull' 0.65
```

The whole model is the support vectors, their `dual_coef_`, $b$ and $\gamma$. It works like [nearest neighbours](../knn-and-model-evaluation/README.md#1-predict-from-the-nearest-neighbours), except that training chose which examples to keep and how much each counts.

**Check yourself:** (1) Far from every support vector, what is $f(x)$? (2) With $\gamma = 2$, what is $k$ for two points at distance 1?

<details><summary>Answers</summary>

(1) Every kernel value is near 0, so $f(x) \approx b$. (2) $e^{-2} \approx 0.14$.
</details>

### 7. Scaling, C and gamma

An RBF kernel depends on distances, and distances add up raw differences. Here temperature spans 7 degrees and stirring 840 seconds, so without scaling the temperature barely counts ([distance and scaling](../knn-and-model-evaluation/README.md#2-distance-and-scaling)).

```python
from sklearn.pipeline import make_pipeline

for name, m in [("raw features", SVC()), ("standardized", make_pipeline(StandardScaler(), SVC()))]:
    print(name, f"test accuracy {m.fit(X_train, y_train).score(X_test, y_test):.2f}")
```

```text
raw features test accuracy 0.68
standardized test accuracy 0.90
```

Scaling gains about twenty points of accuracy. Linear SVMs need it too, since their [penalty depends on units](../regularization-and-hyperparameter-tuning/README.md#3-standardize-before-you-penalize). Put the scaler in a [pipeline](../data-science-stack/README.md), so that cross-validation fits it on the training folds only.

Two hyperparameters shape an RBF SVM. $\gamma$ sets how far a support vector's influence reaches: a large value gives narrow bumps and can draw islands around single points (**overfitting**), and a small one gives a very smooth boundary that can miss the shape entirely (**underfitting**). `C` sets how hard the model tries to fit each example. They interact, so search them together on a logarithmic grid with [cross-validation](../regularization-and-hyperparameter-tuning/README.md#9-grid-search-and-random-search).

```python
from sklearn.model_selection import GridSearchCV

values = [0.01, 0.1, 1, 10, 100]
pipe = make_pipeline(StandardScaler(), SVC())
search = GridSearchCV(pipe, {"svc__C": values, "svc__gamma": values}, cv=5).fit(X_train, y_train)
table = search.cv_results_["mean_test_score"].reshape(len(values), len(values))   # rows C, columns gamma
for C, row in zip(values, table):
    print(f"C={C:>6}:", row.round(2))
print("best:", search.best_params_, f" test accuracy {search.score(X_test, y_test):.2f}")
```

```text
C=  0.01: [0.65 0.65 0.65 0.65 0.65]
C=   0.1: [0.65 0.65 0.87 0.72 0.65]
C=     1: [0.65 0.91 0.92 0.9  0.79]
C=    10: [0.65 0.93 0.92 0.89 0.8 ]
C=   100: [0.92 0.94 0.92 0.88 0.8 ]
best: {'svc__C': 100, 'svc__gamma': 0.1}  test accuracy 0.90
```

![A heat map of cross-validation accuracy over C and gamma, low in the bottom rows and high in a band across the upper left and middle, beside three decision regions at C of 1: gamma 0.01 colours everything as dull, gamma 1 draws a closed oval, gamma 100 draws a ragged shape with small patches.](assets/gamma-c.png)

*Left: the grid above. Right: the training data with `C=1` and three values of `gamma`. The smallest one calls every batch dull.*

A large `C` can partly make up for a small `gamma`, so good values often lie along a diagonal band. If the best value is on the border of your grid, widen the grid.

The default `gamma="scale"` is `1 / (p * X.var())`, with the variance taken over all entries of the training matrix at once. After standardizing, that variance is 1, so it equals $1/p$. (`"auto"` is $1/p$ regardless.) Because it depends on the data, refitting on a subset can change `gamma`, so set a number when comparing fits.

**Check yourself:** (1) Training accuracy is 1.00 and validation accuracy 0.65. Which way do you move `gamma`? (2) You record stirring time in minutes. Do the scaled pipeline's predictions change?

<details><summary>Answers</summary>

(1) Down, and perhaps `C` too. (2) No. Standardizing removes the unit.
</details>

### 8. Several classes, and probabilities

An SVM separates two classes. For $K$ classes, scikit-learn combines several SVMs. `SVC` uses **one versus one**: one model per pair of classes, $K(K-1)/2$ of them, and the class with most votes wins. `LinearSVC` uses **one versus rest**: $K$ models of "this class or not", and the largest score wins. For four kinds of finished bar that is 6 models against 4. By default `SVC.decision_function` rearranges the pairwise results into one column per class (`decision_function_shape="ovr"`), but training is still one versus one.

The score $f(x)$ is not a probability. Its sign gives the class and a larger absolute value means further from the boundary, but 2.0 is not an 88% chance of anything. To get probabilities, fit a small model that maps scores to frequencies. `CalibratedClassifierCV` collects scores on held-out folds and, by default, fits a sigmoid to them.

```python
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import log_loss

calibrated = CalibratedClassifierCV(search.best_estimator_, ensemble=False, cv=5).fit(X_train, y_train)
scores = search.decision_function(X_test)
naive = 1 / (1 + np.exp(-scores))                       # a tempting shortcut
proba = calibrated.predict_proba(X_test)[:, 1]
print("scores:    ", scores[:5].round(2))
print("calibrated:", proba[:5].round(2))
print(f"log loss: sigmoid of the raw score {log_loss(y_test, naive):.3f}, calibrated {log_loss(y_test, proba):.3f}")
```

```text
scores:     [-2.59  3.65 -4.76  2.34 -2.1 ]
calibrated: [0.02 0.99 0.   0.96 0.04]
log loss: sigmoid of the raw score 0.204, calibrated 0.197
```

`ensemble=False` keeps one SVM, fitted on all the training data, plus one sigmoid. The gain over the shortcut is small here, and nothing guarantees the shortcut will be close elsewhere. Check probabilities with a [calibration curve](../logistic-regression-and-naive-bayes/README.md#9-two-ways-to-model-and-whether-to-believe-them).

> [!WARNING]
> Older code writes `SVC(probability=True)`. scikit-learn deprecated that parameter in version 1.9 and plans to remove it in 1.11. Use `CalibratedClassifierCV(SVC(), ensemble=False)`.

**Check yourself:** (1) How many models does `SVC` train for 10 classes? (2) Why fit the sigmoid on held-out scores?

<details><summary>Answers</summary>

(1) 45. (2) Training examples were used to place the boundary, so their scores look better than new ones.
</details>

### 9. Support vector regression

For a numeric target, **support vector regression** (SVR) fits a function with a **tube** of half width $\varepsilon$ around it. The **epsilon-insensitive loss** $\max(0, \lvert y - f(x) \rvert - \varepsilon)$ ignores errors inside the tube. With $\varepsilon = 0.5$ and $y = 10$, a prediction of 10.3 costs nothing and 11.2 costs 0.7. The penalty, `C` and kernels work as before, and only examples on or outside the tube become support vectors. A wider tube means fewer support vectors, and too wide a tube makes the fit worse. `epsilon` is in the units of the target. In scikit-learn this is `SVR(C=..., epsilon=...)`, and section 10 of the notebook draws the tube.

**Check yourself:** (1) What is the loss for $y = 4$, prediction 3 and $\varepsilon = 2$? (2) All targets lie between 5 and 20. What would $\varepsilon = 100$ give?

<details><summary>Answers</summary>

(1) 0. (2) Every example fits inside the tube, so there are no support vectors and the prediction is a constant.
</details>

### 10. Cost, and when to use an SVM

A kernel SVM compares training examples with each other. The documentation puts the training cost of the underlying solver between order $p n^2$ and $p n^3$, so ten times the data can cost a hundred times as long or more. Prediction needs one kernel value per support vector, and on noisy data their number grows with $n$.

**Nyström approximation** (`Nystroem`) picks some training examples as landmarks (100 below), turns each example into its similarities to them, and lets a fast linear model work on those columns. The times below are from one laptop and yours will differ, so compare how they grow.

```python
import time

from sklearn.kernel_approximation import Nystroem

X_new, y_new = make_temper(2000, seed=99)
for n in [2000, 16000]:
    X_big, y_big = make_temper(n, seed=1)
    exact = make_pipeline(StandardScaler(), SVC(gamma=0.5))
    approx = make_pipeline(StandardScaler(), Nystroem(gamma=0.5, n_components=100, random_state=0), LinearSVC())
    for name, m in [("SVC (RBF)", exact), ("Nystroem + LinearSVC", approx)]:
        start = time.perf_counter()
        m.fit(X_big, y_big)
        seconds = time.perf_counter() - start
        print(f"n={n:5d} {name:21s} fit {seconds:5.2f} s, accuracy {m.score(X_new, y_new):.3f}")
    print(f"n={n:5d} support vectors in SVC: {exact[-1].n_support_.sum()}")
```

```text
n= 2000 SVC (RBF)             fit  0.02 s, accuracy 0.940
n= 2000 Nystroem + LinearSVC  fit  0.04 s, accuracy 0.940
n= 2000 support vectors in SVC: 400
n=16000 SVC (RBF)             fit  1.12 s, accuracy 0.935
n=16000 Nystroem + LinearSVC  fit  0.29 s, accuracy 0.937
n=16000 support vectors in SVC: 2410
```

| Situation | A reasonable first try |
|---|---|
| Up to a few thousand rows, numeric features, curved boundary | `SVC` with RBF |
| Very many sparse features, such as word counts | `LinearSVC` |
| Rows arriving in batches, or too many for memory | `SGDClassifier` with `partial_fit` |
| Curved boundary, far too many rows for `SVC` | `Nystroem` plus a linear model |

SVMs remain a solid choice for small and medium data with well scaled numeric features, and linear SVMs for high-dimensional sparse data. On large mixed tables with categories and missing values, [gradient boosting](../gradient-boosting/README.md) usually takes less preparation, and for probabilities with readable weights use [logistic regression](../logistic-regression-and-naive-bayes/README.md). Treat these as starting points and compare on your own data.

**Check yourself:** (1) Why does the number of support vectors matter after training? (2) You have 5 million rows. What do you try first?

<details><summary>Answers</summary>

(1) Every prediction computes a kernel with each of them. (2) A linear model (`SGDClassifier` or `LinearSVC`), then added kernel features if it underfits.
</details>

## Mini-project: a fair comparison

Which should the workshop use for each question: logistic regression, a linear SVM or an RBF SVM? A fair comparison gives each model the same splits and its own tuning, and never tunes on the test part. Here `GridSearchCV` tunes inside each training set, and each of 10 random splits is scored once ([why](../regularization-and-hyperparameter-tuning/README.md#10-how-good-is-the-tuned-model-really)). A fourth model checks whether feature engineering can replace the kernel.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import PolynomialFeatures


def tuned(*steps, gamma=False):
    grid = [0.01, 0.1, 1, 10, 100]
    model = make_pipeline(StandardScaler(), *steps)
    name = model.steps[-1][0]                                        # "svc" or "logisticregression"
    params = {f"{name}__C": grid} | ({f"{name}__gamma": grid} if gamma else {})
    return GridSearchCV(model, params, cv=5)


lr = LogisticRegression(max_iter=5000)
candidates = {"logistic": tuned(lr), "linear SVM": tuned(SVC(kernel="linear")),
              "RBF SVM": tuned(SVC(), gamma=True), "logistic + squares": tuned(PolynomialFeatures(2), lr)}
for task, (X_task, y_task) in {"bloom": make_bloom(300), "temper": make_temper()}.items():
    results = {name: [] for name in candidates}
    for seed in range(10):
        A, B, ya, yb = train_test_split(X_task, y_task, test_size=0.3, stratify=y_task, random_state=seed)
        for name, model in candidates.items():
            results[name].append(model.fit(A, ya).score(B, yb))
    print(task)
    for name, s in results.items():
        print(f"  {name:19s} mean {np.mean(s):.3f}  lowest {min(s):.3f}  highest {max(s):.3f}")
```

```text
bloom
  logistic            mean 0.874  lowest 0.811  highest 0.944
  linear SVM          mean 0.874  lowest 0.800  highest 0.944
  RBF SVM             mean 0.874  lowest 0.811  highest 0.956
  logistic + squares  mean 0.884  lowest 0.822  highest 0.956
temper
  logistic            mean 0.650  lowest 0.650  highest 0.650
  linear SVM          mean 0.650  lowest 0.650  highest 0.650
  RBF SVM             mean 0.931  lowest 0.908  highest 0.967
  logistic + squares  mean 0.938  lowest 0.883  highest 0.967
```

On the bloom data the true rule is a straight line plus noise. The models are within a few points of each other, far less than the spread between splits, so pick the simplest: logistic regression also gives probabilities. On the tempering data the straight models do no better than always answering "dull", because a line cannot fence in a window, and the RBF SVM succeeds. Logistic regression with squared terms does as well, because someone who knows the window is oval can build that shape in. The kernel's advantage is that you do not need to know it. The ten splits share their data, so the spread is a rough guide to luck and not a confidence interval.

## Common mistakes

- **Skipping scaling**, or fitting the scaler before the split.
- **Reading `decision_function` as a probability**, or expecting `LinearSVC()` to match `SVC(kernel="linear")`.
- **Carrying `C` across estimators or data sizes.** The loss is summed, so the balance with the penalty shifts with $n$.
- **Tuning `C` without `gamma`** with an RBF kernel.
- **Choosing the model by test scores**, which spoils the test score as an estimate.

## Why this matters for AI/ML

Hinge loss shows a general pattern: you optimize a convex stand-in for the count of mistakes, and a penalty keeps the model simple. Swap the loss and you get logistic regression or regression with a tube.

A kernel model predicts from similarities to remembered cases. The same idea, with learned similarity between [embeddings](../../deep-learning/text-representations/README.md), appears in retrieval and [attention](../../deep-learning/attention-and-seq2seq/README.md). A linear SVM or logistic regression on features from a pretrained network is also a common, cheap baseline.

## Summary

A support vector machine looks for the widest street between two classes, of width $`2/\lVert w \rVert`$. The soft margin allows violations at price `C` and is the same as minimizing hinge loss plus an L2 penalty. Only examples on, inside or beyond the street (the support vectors) shape the result, because all others have $\alpha_i = 0$ in the dual. The dual uses dot products only, so a kernel can replace them and draw curved boundaries. Scale the features, tune `C` and `gamma` together, calibrate if you need probabilities, and expect kernel training to slow down sharply as data grows.

## Further reading

Free books, papers and documentation pages are listed in [resources.md](resources.md).

## Practice

- [Notebook](notebook.ipynb): the same ideas on invented sawmill data, with things to change.

  | Lesson section | Notebook section |
  |---|---|
  | 1 to 4. Margins, hinge loss, support vectors, dual | 1. Widest street, 2. What `C` does, 3. Subgradient descent, 4. Support vectors and dual coefficients |
  | 5 to 7. Kernels, scaling, `C` and `gamma` | 5. Kernel by hand, 6. Scaling, 7. Grid |
  | 8 to 10. Classes, probabilities, regression, cost | 8. Three classes, 9. Calibration, 10. SVR, 11. Cost |

- [Exercises](exercises/problems.md) (with [solutions](exercises/solutions.md)): ten problems, easy to harder.
- [Assignment](assignment.md): sort plastic flakes on a recycling line and pass a checker.

---

[← Previous: Imbalanced Data](../imbalanced-data/README.md) | [Next: Explainability and Error Analysis →](../explainability-and-error-analysis/README.md)
