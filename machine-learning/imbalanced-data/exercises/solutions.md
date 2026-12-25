# Solutions: Imbalanced Data

Back to the [problems](problems.md) or the [topic](../README.md). The code blocks build on each other, so run them from top to bottom in one session.

## 1. Lost bags

| | Flagged | Not flagged |
|---|---|---|
| **Wrong route** | 70 (TP) | 30 (FN) |
| **Right route** | 230 (FP) | 19,670 (TN) |

Accuracy is $19740/20000 = 0.987$. Precision is $70/300 \approx 0.233$, recall $70/100 = 0.7$ and F1 $= 140/400 = 0.35$. The recall of the right-route class is $19670/19900 \approx 0.988$, so balanced accuracy is about $0.844$.

Flagging nothing has accuracy $19900/20000 = 0.995$, higher than the system, and balanced accuracy $0.5$. Balanced accuracy ranks them sensibly. Accuracy prefers the rule that never finds a lost bag.

## 2. What would luck do?

The positive rate is $200/40000 = 0.005$. A random pick of 800 books holds $800 \cdot 0.005 = 4$ damaged ones on average. Precision is $4/800 = 0.005$ and recall $4/200 = 0.02$. The recall of the undamaged class is $1 - 796/39800 = 0.98$, so balanced accuracy is $(0.02 + 0.98)/2 = 0.5$.

The model has precision $80/800 = 0.1$, which is 20 times that of luck. Its recall is $80/200 = 0.4$.

## 3. The top of the list

Precision at 1 is $1/1$, at 3 it is $2/3$, at 5 it is $3/5$. The positives sit at positions 1, 3, 4 and 9, where the precision is $1$, $2/3$, $3/4$ and $4/9$. Their mean is about $0.715$.

```python
import numpy as np
from sklearn.metrics import average_precision_score

labels = np.array([1, 0, 1, 1, 0, 0, 0, 0, 1, 0])
scores = np.arange(10, 0, -1)
print(round(float(average_precision_score(labels, scores)), 3))
```

```text
0.715
```

## 4. Weights and new points

(a) The weights are $1200/(2 \cdot 1160) \approx 0.517$ for negatives and $1200/(2 \cdot 40) = 15$ for positives. The ratio is $29 = 1160/40$.

(b) From $(1, 4)$ the distances to the other rare points are 2, 3 and about 7.07, so with $k = 2$ the neighbours are $(3, 4)$ and $(1, 7)$. With $(1, 7)$ and $u = 0.6$ the new point is $(1, 4) + 0.6 \cdot (0, 3) = (1, 5.8)$. The point $(2, 4)$ is halfway to $(3, 4)$, so it is possible. The point $(3.5, 6.5)$ is halfway to $(6, 9)$, which is not among the two nearest neighbours, so it cannot come from this start.

## 5. Costs and weights

(a) Flag above $2/(2 + 50) = 1/26 \approx 0.038$. (b) The 0.5 rule on the weighted model flags at a true probability of $1/(1 + \beta)$, so $\beta = 25$, which is the ratio of the two costs. (c) The corrected probability is $0.75/(0.75 + 25 \cdot 0.25) = 0.75/7 \approx 0.107$. That is above $1/26$, so flag the case. The weighted model agrees, since 0.75 is above 0.5.

## 6. Find the mistakes

1. Synthetic points made from validation rows reach the training folds, and the validation folds have the wrong positive rate. Run SMOTE inside each training fold only.
2. The held-out part has a positive rate far above the real one, so precision is inflated. Split first, then undersample the training part.
3. Weighted probabilities are too high. Correct them with $\beta$ and check calibration, or train without weights.
4. The threshold was chosen on the test set, so the reported cost is optimistic. Choose it on out-of-fold training scores.
5. Flagging nothing also scores 99.7%. Report precision and recall (or cost) and the number of faults in the test data.

## 7. Undo undersampling

Every positive is kept and a negative is kept with probability $f$, whatever its features. So among cases with features $x$, the number of positives stays and the number of negatives is multiplied by $f$. The odds become

```math
\frac{p_s}{1 - p_s} = \frac{1}{f} \cdot \frac{p}{1 - p}
```

so $`p/(1-p) = f\,p_s/(1-p_s)`$. Solving for $p$ gives $`p = f\,p_s/(f\,p_s + 1 - p_s)`$. This is the lesson's formula with $\beta = 1/f$. The function of $p_s$ on the right is strictly increasing, so it keeps the order of all cases, and ROC AUC depends only on the order.

```python
from sklearn.linear_model import LogisticRegression

def make_cases(n, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, (n, 2))
    z = -4.0 + 1.5 * x[:, 0] - 1.0 * x[:, 1]
    return x, (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)

X, y = make_cases(200_000, 0)
X_new, y_new = make_cases(200_000, 1)
f = 0.05
keep = (y == 1) | (np.random.default_rng(2).random(len(y)) < f)
p_s = LogisticRegression().fit(X[keep], y[keep]).predict_proba(X_new)[:, 1]
p = f * p_s / (f * p_s + 1 - p_s)
print(f"rows kept {keep.sum()}, positives {y[keep].sum()}")
print(f"real rate {y_new.mean():.4f}  raw {p_s.mean():.4f}  corrected {p.mean():.4f}")
```

```text
rows kept 21017, positives 11541
real rate 0.0578  raw 0.3426  corrected 0.0573
```

## 8. Stratified folds by hand

Shuffle the rows of each class, then deal them out to the folds in turn, like cards. The second class continues where the first stopped, which keeps the fold sizes even too.

```python
def stratified_folds(y, k, seed):
    rng = np.random.default_rng(seed)
    fold = np.empty(len(y), dtype=int)
    start = 0
    for c in np.unique(y):
        rows = rng.permutation(np.flatnonzero(y == c))
        fold[rows] = (start + np.arange(len(rows))) % k
        start += len(rows)
    return fold

y = np.repeat([1, 0], [23, 977])
fold = stratified_folds(y, 5, seed=0)
print("positives per fold:", np.bincount(fold[y == 1]))
print("negatives per fold:", np.bincount(fold[y == 0]))
```

```text
positives per fold: [4 4 5 5 5]
negatives per fold: [196 196 195 195 195]
```

## 9. What balanced accuracy really charges

Balanced accuracy is the mean of the two recalls:

```math
\frac{1}{2}\left(\frac{P - FN}{P} + \frac{N - FP}{N}\right) = 1 - \frac{1}{2}\left(\frac{FN}{P} + \frac{FP}{N}\right) = 1 - \frac{1}{2N}\left(\frac{N}{P}\,FN + FP\right)
```

$N$ and $P$ do not depend on the threshold. So balanced accuracy is highest exactly where $(N/P) \cdot FN + FP$ is lowest.

```python
rng = np.random.default_rng(3)
y = (rng.random(5000) < 0.04).astype(int)
score = rng.normal(0, 1, 5000) + 1.5 * y
grid = np.linspace(-2, 4, 601)
P, N = y.sum(), (y == 0).sum()

fn = np.array([((score < t) & (y == 1)).sum() for t in grid])
fp = np.array([((score >= t) & (y == 0)).sum() for t in grid])
balanced = ((P - fn) / P + (N - fp) / N) / 2
charged = N / P * fn + fp
print(f"a miss is charged {N / P:.1f} false alarms")
print("same threshold:", bool(grid[balanced.argmax()] == grid[charged.argmin()]))
```

```text
a miss is charged 20.6 false alarms
same threshold: True
```

## 10. A grid that is too coarse

```python
from sklearn.metrics import make_scorer
from sklearn.model_selection import TunedThresholdClassifierCV

def make_rare(n, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, (n, 2))
    z = -8.0 + 1.6 * x[:, 0] + 1.2 * x[:, 1]
    return x, (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)

def cost(y, flag):
    return int(500 * ((y == 1) & (flag == 0)).sum() + ((y == 0) & (flag == 1)).sum())

X, y = make_rare(100_000, 0)
X_new, y_new = make_rare(1_000_000, 1)
scorer = make_scorer(cost, greater_is_better=False)
print("positives:", y.sum(), " theory:", round(1 / 501, 4))
for name, grid in [("100 even steps", 100), ("log spaced", np.logspace(-5, 0, 100))]:
    model = TunedThresholdClassifierCV(LogisticRegression(), scoring=scorer,
                                       thresholds=grid).fit(X, y)
    flag = model.predict(X_new)
    print(f"{name:15s} threshold {model.best_threshold_:.4f}  flagged {flag.mean():.3f}"
          f"  cost per 1000 {cost(y_new, flag) / 1000:.1f}")
```

```text
positives: 244  theory: 0.002
100 even steps  threshold 0.0076  flagged 0.064  cost per 1000 464.6
log spaced      threshold 0.0015  flagged 0.245  cost per 1000 367.5
```

The 100 even steps run from the smallest score to the largest, which is far above 0.1, so one step (about 0.0076) is several times the theoretical value. The only candidates near the answer are almost 0 (flag nearly everything) and about one step up. The log-spaced grid puts many points between 0.0001 and 0.01 and lands near the theoretical value. When positives are very rare, check the grid as well as the chosen number. `store_cv_results=True` lets you plot the whole curve.
