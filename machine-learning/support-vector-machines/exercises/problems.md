# Exercises: Support Vector Machines

Ten problems, easy to harder. Do the first five on paper. For the rest you need NumPy and scikit-learn. All the data is invented. Worked answers are in [solutions.md](solutions.md); give each problem a real attempt before you open them. Back to the [topic](../README.md).

## Warm up

**1. Distances to a line.** Take the line $3x_1 + 4x_2 - 12 = 0$ and the points $A = (0, 0)$, $B = (4, 3)$ and $C = (2, 1.5)$.

1. Give the score and the distance to the line for each point.
2. $A$ has class $-1$, $B$ has class $+1$, and these two are the only examples. Rescale $w$ and $b$ so that both have $y f(x) = 1$. How wide is the street around this line?

**2. Slack by hand.** A model has $w = (1, -1)$ and $b = 0$. The examples are $(3, 1)$, $(1, 0.5)$ and $(1, 2)$ with class $+1$, and $(0, 2)$ with class $-1$.

1. Find $y f(x)$ and the slack of each.
2. Compute the soft-margin objective with $C = 2$.
3. Compute $J(w, b)$ from section 3 of the lesson with $\lambda = 1/(nC)$, and check that $nC \cdot J$ equals your answer to part 2.

**3. One subgradient step.** One feature, three examples: $x = -1, 1, 2$ with $y = -1, +1, +1$. Start at $w = 0$, $b = 0$ with $\lambda = 0.5$ and take one subgradient step of size 1. Compute the cost before and after. What is the subgradient at the new point?

**4. From multipliers to a model.** A hard-margin SVM has two support vectors: $(1, 2)$ with class $-1$ and $(3, 4)$ with class $+1$, both with $\alpha = 0.25$.

1. Find $w$, then $b$.
2. Classify $(5, 1)$ and $(0, 0)$. Is either of them inside the street?
3. Compare the width of the street with the distance between the two support vectors.

**5. Kernels by hand.**

1. For one feature, find a $\phi(x)$ with $\phi(x) \cdot \phi(z) = (xz + 1)^2$.
2. An RBF model with $\gamma = 0.5$ and $b = 0$ has two support vectors on a line: at 0 with $\alpha y = -1$ and at 2 with $\alpha y = +1$. Compute $f(x)$ at $x = 0.5$, $1$ and $4$. What happens far away?

## Core

**6. Class weights in the hinge loss.** A wrong decision on a rare class can cost more. `SVC(class_weight={1: 5})` multiplies `C` by 5 for class 1.

1. Write the cost $J$ that this corresponds to.
2. Change the subgradient loop of the lesson so that it minimizes it, and compare with `SVC` on the data below.
3. Report the recall of class $+1$ with and without the weight.

```python
import numpy as np

rng = np.random.default_rng(1)
y = np.where(rng.random(400) < 0.1, 1, -1)              # about one in ten is positive
Z = rng.normal(0, 1, (400, 2)) + np.outer(y == 1, [1.5, 1.0])
```

**7. What `gamma="scale"` sees.** Run the code below. Compute the `gamma` that `SVC()` uses, then the kernel value between two examples that differ by 3 degrees and not at all in pressure. Explain the accuracy, and fix it.

```python
import numpy as np

rng = np.random.default_rng(2)
temp = rng.uniform(150, 180, 300)                        # degrees Celsius
pressure = rng.uniform(1000, 9000, 300)                  # kilopascals
X = np.column_stack([temp, pressure])
y = (temp + rng.normal(0, 2, 300) > 165).astype(int)     # only temperature matters
```

**8. Leave one out.** Leave-one-out cross-validation fits $n$ models, each without one example, and tests on that example. For an SVM with fixed `C` and `gamma`, argue that the error cannot exceed the share of support vectors. Then check it on 80 examples for `C` equal to 0.1, 1 and 100.

```python
import numpy as np

rng = np.random.default_rng(3)
X = rng.normal(0, 1, (80, 2))
y = np.where(X[:, 0] + X[:, 1]**2 + rng.normal(0, 0.7, 80) > 1, 1, -1)
```

## Harder

**9. Find the mistake.** The labels below are coin flips, so no model can be better than 50% on new data. A colleague reports a much better number. What did they do? Write an honest version.

```python
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

values = [0.001, 0.01, 0.1, 1, 10, 100, 1000]
reported = []
for seed in range(20):
    rng = np.random.default_rng(seed)
    X, y = rng.normal(0, 1, (60, 5)), rng.integers(0, 2, 60)
    A, B, a, b = train_test_split(X, y, test_size=20, random_state=0)
    reported.append(max(SVC(C=C, gamma=g).fit(A, a).score(B, b) for C in values for g in values))
print(f"average reported accuracy: {np.mean(reported):.2f}")
```

**10. Costs and calibrated probabilities.** Missing a faulty part costs 20 units and a needless inspection costs 1. On the data below, fit an RBF SVM with scaling, calibrate it, and compare the total test cost of (a) `SVC.predict`, (b) inspecting when the calibrated probability of a fault is above 0.5, and (c) above the threshold that the costs suggest. Explain the threshold.

```python
import numpy as np
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(4)
X = rng.normal(0, 1, (3000, 2))
p = 1 / (1 + np.exp(-(2.5 * (X[:, 0]**2 + X[:, 1]**2) - 8)))
y = (rng.random(3000) < p).astype(int)                    # 1 means faulty
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=1000, stratify=y, random_state=0)
```
