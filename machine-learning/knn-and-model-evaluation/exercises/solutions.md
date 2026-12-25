# Solutions: KNN and Model Evaluation

Worked answers to the [problems](problems.md). Back to the [topic](../README.md). Each code block runs on its own. Other correct solutions exist.

## 1. Neighbours by hand

The distances from 3 to the points 1, 2, 4, 7, 11 are 2, 1, 1, 4, 8.

| $k$ | Neighbours ($x$) | Class | Target |
|---|---|---|---|
| 1 | 2 or 4, both at distance 1 | B | 14 or 12 |
| 3 | 2, 4, 1 | B (two B, one A) | $(14 + 12 + 10)/3 = 12$ |
| 5 | all | A (three A, two B) | $86/5 = 17.2$ |

At $k = 1$ there is a distance tie. Both tied points are class B, so the class is safe, but the target depends on the order of the training rows. With inverse-distance weights at $k = 3$, the weights are 1, 1 and 0.5. B gets 2 and A gets 0.5, so the class is B. The target is $(14 + 12 + 0.5 \times 10)/2.5 = 12.4$.

## 2. Which is closest?

| Point | Difference from $q$ | Euclidean | Manhattan | Cosine distance |
|---|---|---|---|---|
| $a$ | $(4, 0)$ | 4.00 | 4 | 0.106 |
| $b$ | $(2.5, 2.5)$ | 3.54 | 5 | 0.000 |
| $c$ | $(8, 9)$ | 12.04 | 17 | 0.001 |

Euclidean picks $b$, Manhattan picks $a$ and cosine picks $b$, which points the same way as $q$. Cosine ranks $c$ far ahead of $a$ although $c$ is three times as far away in a straight line.

## 3. Count the mistakes

| | Flagged | Not flagged |
|---|---|---|
| Damaged | 20 | 5 |
| Fine | 20 | 455 |

Accuracy is $475/500 = 0.95$, precision $20/40 = 0.5$, recall $20/25 = 0.8$, and $F_1 = 40/65 \approx 0.615$. Flagging nothing also has accuracy $475/500 = 0.95$, with recall 0, $F_1 = 0$ and an undefined precision. The filter costs $20 + 6 \times 5 = 50$. Flagging nothing costs $6 \times 25 = 150$. Accuracy could not tell them apart.

## 4. Find the leak

1. Leaks. The validation folds shaped the means and spreads. Put the scaler in the pipeline. The effect is often small, but the fix is free.
2. No leak. This is the right way, as long as the test rows stay out.
3. Leaks. The count includes calls made while cancelling, after the moment of prediction. Count calls only up to the day the prediction would be made.
4. Leaks. The model trains on days after the ones it predicts. Use `TimeSeriesSplit`, with a `gap` if the features look back over several days.
5. Leaks. The test set chose $k$. Choose by cross-validation on the training rows and use the test set once.

## 5. Pick the splitter

1. `GroupKFold` or `StratifiedGroupKFold` with the patient as the group, so that no patient is on both sides.
2. `StratifiedKFold`. With 30 positives and 5 folds, each fold gets 6.
3. `TimeSeriesSplit`, with `test_size` equal to one week of hours.
4. `KFold(shuffle=True)`. Without shuffling, each fold would be a price range the model never trained on. This is regression, so `StratifiedKFold` does not apply to the raw prices.

## 6. KNN with scikit-learn's tie rules

```python
import numpy as np
from sklearn.neighbors import KNeighborsClassifier

def knn_predict(X_train, y_train, X_new, k):
    n_classes = y_train.max() + 1
    out = []
    for x in X_new:
        nearest = np.argsort(np.linalg.norm(X_train - x, axis=1))[:k]
        votes = np.bincount(y_train[nearest], minlength=n_classes)
        out.append(votes.argmax())              # first of equal counts = smallest label
    return np.array(out)

rng = np.random.default_rng(0)
X, y, new = rng.normal(size=(200, 3)), rng.integers(0, 3, 200), rng.normal(size=(1000, 3))
for k in [2, 6, 10]:
    theirs = KNeighborsClassifier(k).fit(X, y).predict(new)
    print(k, np.array_equal(knn_predict(X, y, new, k), theirs))
```

```text
2 True
6 True
10 True
```

The features are continuous random numbers, so two equal distances are practically impossible and only vote ties occur. With rounded or integer features, the choice among equally distant neighbours could differ.

## 7. AUC two ways

There are $3 \times 4 = 12$ pairs. The positive with score 4 beats 1 and 3, ties with 4 and loses to 6, which gives 2.5. The positives with 7 and 9 beat all four negatives. The AUC is $10.5/12 = 0.875$.

```python
import numpy as np
from sklearn.metrics import roc_auc_score

actual = np.array([0, 0, 0, 0, 1, 1, 1])
score = np.array([1, 3, 4, 6, 4, 7, 9])

def auc_by_pairs(actual, score):
    diff = score[actual == 1][:, None] - score[actual == 0][None, :]
    return ((diff > 0) + 0.5 * (diff == 0)).mean()

for s in [score, 10 * score + 3, -score]:
    print(auc_by_pairs(actual, s), roc_auc_score(actual, s))
```

```text
0.875 0.875
0.875 0.875
0.125 0.125
```

$10s + 3$ keeps the order, so nothing changes. $-s$ reverses it, and the AUC becomes $1 - 0.875$.

## 8. Prove the decomposition

Write $f$ for $f(x_0)$, $\hat f$ for $\hat f(x_0)$ and $m = E[\hat f]$. Split the error into three parts:

```math
y_0 - \hat f = \varepsilon + (f - m) + (m - \hat f).
```

Square and take expectations. The squares give $E[\varepsilon^2] = \sigma^2$, then $(f - m)^2$, the squared bias, and then $E[(m - \hat f)^2]$, the variance. The three cross terms vanish:

- $`2\,E[\varepsilon](f - m) = 0`$, since $f - m$ is a fixed number and $\varepsilon$ has mean 0.
- $`2\,E[\varepsilon\,(m - \hat f)] = 2\,E[\varepsilon]\,E[m - \hat f] = 0`$, by independence.
- $`2\,(f - m)\,E[m - \hat f] = 0`$, by the definition of $m$.

For fixed inputs, the neighbours of $x_0$ are the same for every training set. The prediction is $`\hat f = \frac1k \sum (f(x_i) + \varepsilon_i)`$ over those $k$ points. Only the noise is random, so $`\mathrm{Var}(\hat f) = \frac{1}{k^2} \cdot k\sigma^2 = \sigma^2/k`$. Section 8 of the notebook checks this. With random inputs the neighbours move too, which adds more variation.

## 9. The cheapest threshold

For one case, flagging costs $c_{FP}$ if it is negative, so the expected cost is $`(1 - q)\,c_{FP}`$. Not flagging has expected cost $`q\,c_{FN}`$. Flagging is cheaper when $`(1 - q)\,c_{FP} \lt q\,c_{FN}`$, which rearranges to $q \gt c_{FP}/(c_{FP} + c_{FN})$. Here the threshold is $0.1$.

```python
import numpy as np

rng = np.random.default_rng(1)
q = rng.random(1_000_000)                   # true probabilities
actual = rng.random(1_000_000) < q
for t in [0.05, 0.1, 0.2, 0.5]:
    flag = q > t
    cost = (flag & ~actual).mean() * 1 + (~flag & actual).mean() * 9
    print(f"threshold {t:4.2f}   cost per case {cost:.4f}")
```

```text
threshold 0.05   cost per case 0.4629
threshold 0.10   cost per case 0.4498
threshold 0.20   cost per case 0.4994
threshold 0.50   cost per case 1.2487
```

The rule needs true probabilities. A model's scores may be far from them, which is why the lesson chose the threshold by measuring cost on held-out scores.

## 10. The winner's score

```python
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

folds = StratifiedKFold(5, shuffle=True, random_state=0)
subsets = [[0, 1, 2, 3, 4], [0], [1], [2], [3], [4]]
for seed in range(3):
    rng = np.random.default_rng(seed)
    X, y = rng.normal(size=(80, 5)), rng.integers(0, 2, 80)
    scores = {(tuple(s), k): cross_val_score(KNeighborsClassifier(k), X[:, s], y, cv=folds).mean()
              for s in subsets for k in range(1, 40, 2)}
    (cols, k), best = max(scores.items(), key=lambda item: item[1])
    model = KNeighborsClassifier(k).fit(X[:, list(cols)], y)
    X_new, y_new = rng.normal(size=(10_000, 5)), rng.integers(0, 2, 10_000)
    print(f"seed {seed}: best of {len(scores)} = {best:.3f}   "
          f"on fresh rows = {model.score(X_new[:, list(cols)], y_new):.3f}")
```

```text
seed 0: best of 120 = 0.650   on fresh rows = 0.507
seed 1: best of 120 = 0.625   on fresh rows = 0.492
seed 2: best of 120 = 0.613   on fresh rows = 0.502
```

Each of the 120 scores is 0.5 plus luck, and `max` picks the luckiest. The luck does not carry over to new rows. A score used to choose a setting can no longer be trusted to describe it, so report a result from data that played no part in the choice. [Regularization and Hyperparameter Tuning](../../regularization-and-hyperparameter-tuning/README.md) shows nested cross-validation for this.
