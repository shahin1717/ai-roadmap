# Imbalanced Data

**Course:** [Machine Learning](../README.md) · **Hands-on:** [notebook.ipynb](notebook.ipynb) · **Practice:** [exercises](exercises/problems.md), [assignment](assignment.md)

A glass works checks every bottle for hairline cracks, and about 3 bottles in 100 have one. A model that passes every bottle is right 97% of the time and finds no crack. When one class is much rarer than the other, the data is **imbalanced**, and several habits that work on balanced data mislead. This topic shows how to tell what is really wrong, what to measure, and what each popular remedy changes.

## Learning goals

By the end of this topic you can:

- tell apart three causes of trouble with a rare class: too few positives, overlapping classes and a poorly chosen threshold;
- choose metrics for rare positives and say what random guessing scores on each;
- choose a threshold from costs, by hand and with `TunedThresholdClassifierCV`;
- use class weights, random resampling and SMOTE, and say what each one changes;
- resample inside the folds only, and correct the predicted probabilities afterwards.

## Prerequisites

- [Precision and recall](../knn-and-model-evaluation/README.md#8-the-confusion-matrix-precision-and-recall), [thresholds and curves](../knn-and-model-evaluation/README.md#9-thresholds-roc-and-precision-recall-curves), [cross-validation](../knn-and-model-evaluation/README.md#5-cross-validation) and [data leakage](../knn-and-model-evaluation/README.md#6-data-leakage), plus [base rates](../../math/probability-and-statistics/bayesian-probability/README.md#2-base-rates-and-false-alarms) and [odds](../../math/probability-and-statistics/bayesian-probability/README.md#3-odds-bayes-factors-and-repeated-updates).
- The model used here is [logistic regression](../logistic-regression-and-naive-bayes/README.md). All you need to know is that it outputs an estimated probability $p$ that an example is positive, computed from a weighted sum $w \cdot x + b$ of its features, and that training minimizes the [**log loss**](../logistic-regression-and-naive-bayes/README.md#3-log-loss-and-gradient-descent): minus the logarithm of the probability given to the correct class, averaged over the examples.

## Outline

The problem: [when it is one](#1-when-is-imbalance-a-problem), [metrics](#2-metrics-for-rare-positives), [splits](#3-splits-with-few-positives). Remedies: [the threshold](#4-move-the-threshold), [class weights and resampling](#5-class-weights-and-random-resampling), [SMOTE](#6-smote-new-rare-points-between-old-ones). Care: [resampling inside folds](#7-resample-inside-the-folds), [probabilities](#8-repairing-the-probabilities). Then a [mini-project](#9-mini-project-which-remedy-helps-on-the-bottle-line) and [very rare cases](#10-very-rare-cases-and-collecting-more).

> [!NOTE]
> **Concept ownership.** This topic teaches resampling, SMOTE, class weights, threshold moving for rare classes and the probability correction. Confusion matrices and curves are recapped from [KNN and Model Evaluation](../knn-and-model-evaluation/README.md) (see the [ownership map](../../docs/design-notes.md)).

| Left for later | Where |
|---|---|
| Imbalance in trees and ensembles | [Gradient Boosting](../gradient-boosting/README.md) |
| Studying which positives are missed | [Explainability and Error Analysis](../explainability-and-error-analysis/README.md) |
| Models of what normal data looks like | [Density Estimation and GMM](../density-estimation-and-gmm/README.md) |

## Key intuition

| Term | Meaning |
|---|---|
| positive class | the class you are looking for, here "cracked", coded as 1 |
| positive rate | the share of examples that are positive, also called prevalence or base rate |
| resampling | changing which training rows the model sees, to change the class shares |
| class weight | a number that multiplies the loss of every example of one class |

All data here are invented. Each bottle has two camera readings, one for stress in the glass and one for uneven wall thickness, both measured in standard units. There are two kinds of crack: most raise mainly the first reading, the rest mainly the second. The code blocks build on each other, so run them from top to bottom in one session.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score

def readings(y, rng, gap=2.8):                  # gap: how far cracks sit from sound glass
    X = rng.normal(0, 1, (len(y), 2))
    thin = rng.random(len(y)) < 0.3             # the second kind of crack
    X[:, 0] += y * np.where(thin, 0.2, 1.0) * gap
    X[:, 1] += y * np.where(thin, 1.0, 0.2) * gap
    return X

def make_bottles(n, seed, rate=0.03, gap=2.8):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < rate).astype(int)
    return readings(y, rng, gap), y
```

### 1. When is imbalance a problem?

A rare class is not a fault in itself. Below, only 1% of bottles are cracked in both runs. In the first the cracks sit far from sound glass, in the second the two overlap. Each model is tested on 100,000 new bottles.

```python
for gap in [7, 2.8]:
    X_a, y_a = make_bottles(3000, 0, rate=0.01, gap=gap)
    X_b, y_b = make_bottles(100_000, 1, rate=0.01, gap=gap)
    p = LogisticRegression().fit(X_a, y_a).predict_proba(X_b)[:, 1]
    print(f"gap {gap}: {y_a.sum()} training positives,",
          f"average precision {average_precision_score(y_b, p):.2f}")
    for t in [0.5, 0.05]:
        print(f"   at {t:4}: recall {recall_score(y_b, p >= t):.2f}  precision {precision_score(y_b, p >= t):.2f}")
```

```text
gap 7: 34 training positives, average precision 1.00
   at  0.5: recall 0.98  precision 0.99
   at 0.05: recall 1.00  precision 0.77
gap 2.8: 34 training positives, average precision 0.44
   at  0.5: recall 0.30  precision 0.67
   at 0.05: recall 0.72  precision 0.17
```

With well separated classes, the imbalance does no harm and needs no remedy. With overlap, the default rule "flag if $p$ is at least 0.5" misses most cracks. The same model at threshold 0.05 finds far more of them, at the price of more false alarms. So the trouble here is the threshold, and the probabilities themselves are usable.

The other possible cause is that there are too few positives to learn from. To separate their number from their share, the next block fixes both counts exactly and repeats each setting with 30 training sets.

```python
X_eval, y_eval = make_bottles(100_000, 1, rate=0.01)

def average_precisions(n_pos, n_neg, runs=30):
    out = []
    for seed in range(runs):
        y = np.repeat([1, 0], [n_pos, n_neg])
        X = readings(y, np.random.default_rng(100 + seed))
        p = LogisticRegression().fit(X, y).predict_proba(X_eval)[:, 1]
        out.append(average_precision_score(y_eval, p))
    return np.array(out)

for n_pos, n_neg in [(5, 495), (20, 1980), (80, 7920), (320, 31680), (20, 200), (20, 20000)]:
    ap = average_precisions(n_pos, n_neg)
    print(f"{n_pos:3d} positives, {n_neg:5d} negatives: mean {ap.mean():.3f}"
          f"  worst {ap.min():.3f}")
```

```text
  5 positives,   495 negatives: mean 0.406  worst 0.265
 20 positives,  1980 negatives: mean 0.434  worst 0.397
 80 positives,  7920 negatives: mean 0.439  worst 0.415
320 positives, 31680 negatives: mean 0.438  worst 0.426
 20 positives,   200 negatives: mean 0.424  worst 0.358
 20 positives, 20000 negatives: mean 0.438  worst 0.401
```

![Left panel: average precision of 30 models for each of 5, 20, 80 and 320 training positives, at a fixed 1 percent positive rate. The points for 5 positives scatter far downward and the others bunch near the top. Right panel: with 20 positives and 200, 1980 or 20000 negatives, the three groups sit at about the same height, the first a little more spread out.](assets/count-vs-ratio.png)
*What steadies the model is the number of positives; the ratio hardly matters here.*

At the same 1% rate, 5 positives sometimes give a poor model, and more positives remove the bad runs. Going from 10 negatives per positive to 1000 changes little. These numbers belong to this simple problem. A model with many features usually needs far more positives than one with two, but the habit carries over: count your positives before you look at the ratio.

**Check yourself:** (1) You have 2 million rows and 0.1% positives. How many positives is that? (2) A model has high average precision but low recall at its default threshold. What would you change first?

<details><summary>Answers</summary>

(1) 2,000, which is often plenty. (2) The threshold. The ranking is already good.

</details>

### 2. Metrics for rare positives

Accuracy is dominated by the common class, as [the water meters](../knn-and-model-evaluation/README.md#8-the-confusion-matrix-precision-and-recall) showed. Two metrics are new here. **Balanced accuracy** is the mean of the recall of each class, which for two classes is (TP/(TP+FN) + TN/(TN+FP))/2. **Precision at k** is the share of positives among the $k$ examples with the highest scores; use it when a team can only check $k$ cases.

Say 30 of 1000 bottles are cracked and a model flags 60, of which 21 are cracked. Recall is 21/30 = 0.70 and the recall of the sound class is 931/970 = 0.96, so balanced accuracy is 0.83. Accuracy is 952/1000 = 0.95, below the 0.97 of flagging nothing.

To read any score, you need to know what a guesser gets. Let the positive rate be $r$, and let the guesser flag each bottle at random with probability $q$.

| Metric | Guessing scores (on average) |
|---|---|
| accuracy | $r q + (1-r)(1-q)$ |
| precision, precision at k | $r$ |
| recall | $q$ |
| balanced accuracy | 0.5 |
| ROC AUC | 0.5 |
| average precision | about $r$ |

So a precision of 0.20 is worse than guessing when $r = 0.3$ and large when $r = 0.001$. ROC AUC and balanced accuracy have a fixed floor, which also means they do not tell you how many of your alarms will be false.

scikit-learn has `balanced_accuracy_score`. For precision at k, sort by score and average the labels of the top $k$: `y[np.argsort(-score)[:k]].mean()`. (Its `top_k_accuracy_score` measures something else.) The notebook checks the table by simulation.

**Check yourself:** (1) What accuracy does flagging nothing reach when $r = 0.002$, and what balanced accuracy? (2) You can inspect 50 bottles an hour. Which metric matches that?

<details><summary>Answers</summary>

(1) 0.998 and 0.5. (2) Precision at 50, computed on the bottles of one hour.

</details>

### 3. Splits with few positives

A test set holds only a share of your positives, and a score such as recall is computed from those alone. **Stratified** splitting keeps the class shares equal in every part (`stratify=y`, or `StratifiedKFold`). Without it, the number of positives in the test set is left to chance.

```python
from sklearn.model_selection import train_test_split

X_s, y_s = make_bottles(1000, 7)
print("positives in all:", y_s.sum())
for name, strat in [("plain     ", None), ("stratified", y_s)]:
    counts = [train_test_split(X_s, y_s, test_size=0.2, stratify=strat, random_state=s)[3].sum() for s in range(200)]
    print(name, "test positives between", min(counts), "and", max(counts))
```

```text
positives in all: 25
plain      test positives between 1 and 10
stratified test positives between 5 and 5
```

Stratifying controls how many positives land in the test set, but it cannot make that number large. Recall measured on $m$ positives has a [standard error](../../math/probability-and-statistics/hypothesis-testing-and-confidence-intervals/README.md#1-samples-statistics-and-standard-error) of about $\sqrt{r(1-r)/m}$, where here $r$ stands for the true recall. With $r = 0.6$ and $m = 5$ that is about 0.22. The total number of rows does not appear in the formula.

So with few positives, prefer cross-validation, where each positive is tested once. `RepeatedStratifiedKFold` repeats it with new shuffles, which averages out the luck of the split but adds no new cracks. With fewer positives than folds, some folds have none.

**Check yourself:** (1) About what is the standard error of a recall of 0.5 measured on 25 positives? (2) Does a test set ten times larger, at the same positive rate, help?

<details><summary>Answers</summary>

(1) $\sqrt{0.25/25} = 0.1$. (2) Yes, because it holds ten times as many positives. Adding only negatives would not.

</details>

### 4. Move the threshold

The cheapest remedy changes no training at all. Price the mistakes: say a cracked bottle that gets through costs 20 and a good bottle sent to hand inspection costs 1. Then pick the threshold with the lowest cost on **out-of-fold** probabilities, where each row is scored by a model that did not train on it, as in [the leak detector](../knn-and-model-evaluation/README.md#11-mini-project-finding-leaking-water-meters).

Since version 1.5, scikit-learn can do the tuning for you. `TunedThresholdClassifierCV` wraps a classifier. Its `fit` scores a grid of thresholds in each fold, averages the curves over the folds, keeps the best threshold and refits the model on all rows. Below it appears next to the same search by hand.

```python
from sklearn.metrics import make_scorer
from sklearn.model_selection import StratifiedKFold, TunedThresholdClassifierCV, cross_val_predict

def cost(y, flag):
    """Total cost: 20 for each missed crack, 1 for each false alarm."""
    return int(20 * ((y == 1) & (flag == 0)).sum() + ((y == 0) & (flag == 1)).sum())

X, y = make_bottles(4000, 0)
X_new, y_new = make_bottles(200_000, 999)           # fresh bottles, only for judging

def per_1000(flag):
    return round(cost(y_new, flag) / len(y_new) * 1000, 1)

oof = cross_val_predict(LogisticRegression(), X, y, cv=StratifiedKFold(5),
                        method="predict_proba")[:, 1]
t_hand = min(np.unique(oof), key=lambda t: cost(y, oof >= t))
plain = LogisticRegression().fit(X, y)
p_new = plain.predict_proba(X_new)[:, 1]            # probabilities on fresh bottles
print(y.sum(), "positives; best threshold by hand:", round(float(t_hand), 3))
for t in [0.5, t_hand, 1 / 21]:
    print(f"threshold {t:.3f}: cost per 1000 bottles {per_1000(p_new >= t)}")

scorer = make_scorer(cost, greater_is_better=False)
tuned = TunedThresholdClassifierCV(LogisticRegression(), scoring=scorer).fit(X, y)
default = TunedThresholdClassifierCV(LogisticRegression()).fit(X, y)
print(f"tuner with our costs chose {tuned.best_threshold_:.3f}, cost {per_1000(tuned.predict(X_new))}")
print(f"tuner with its default scoring chose {default.best_threshold_:.3f}")
```

```text
127 positives; best threshold by hand: 0.061
threshold 0.500: cost per 1000 bottles 326.0
threshold 0.061: cost per 1000 bottles 174.8
threshold 0.048: cost per 1000 bottles 170.7
tuner with our costs chose 0.060, cost 174.9
tuner with its default scoring chose 0.030
```

The default costs almost twice as much as any of the low thresholds. The value $1/21$ comes from theory: if $p$ is the true probability, flagging is cheaper exactly when $p$ exceeds $c_{FP}/(c_{FP}+c_{FN})$, where $c_{FP}$ and $c_{FN}$ are the prices of a false alarm and a miss ([exercise 9 of the evaluation topic](../knn-and-model-evaluation/exercises/problems.md)). Here the model's probabilities are good, so theory and tuning give nearly the same cost.

The grid has `thresholds=100` points spaced **evenly** between the smallest and largest score, a step of about 0.01 here. That is harmless near 0.06 and too coarse if the good value is near 0.005; pass a larger number or your own array. The default objective is balanced accuracy, which amounts to saying that a miss costs as much as (number of negatives)/(number of positives) false alarms, so set `scoring` to your own costs. The default folds are not shuffled, so pass `cv` if your rows are sorted.

**Check yourself:** (1) A miss costs 4 and a false alarm 1. What is the theoretical threshold? (2) Why must the threshold not be chosen on the test set?

<details><summary>Answers</summary>

(1) $1/5 = 0.2$. (2) The threshold is a learned choice. Picking it on test data makes the test score optimistic.

</details>

### 5. Class weights and random resampling

A **class weight** changes the training objective instead of the decision. Each example $i$ gets the weight $s_i$ of its class, and logistic regression minimizes a weighted average of the losses $\ell_i$ plus its penalty:

```math
J(w, b) = \frac{\sum_i s_i\,\ell_i}{\sum_i s_i} + \frac{\lVert w \rVert^2}{2\,C \sum_i s_i}
```

The second term keeps the weights small; `C` is scikit-learn's setting for it, and a smaller `C` means a stronger penalty. With `class_weight="balanced"`, the weight of class $c$ is $n / (K \cdot n_c)$, where $n$ counts all examples, $K$ the classes and $n_c$ the examples of class $c$. For 950 sound and 50 cracked bottles that gives 1000/1900 = 0.526 and 1000/100 = 10, so each class carries a total weight of 500.

```python
print("balanced weights:", (len(y) / (2 * np.bincount(y))).round(3))
weighted = LogisticRegression(class_weight="balanced").fit(X, y)
for name, m in [("plain", plain), ("balanced", weighted)]:
    pr = m.predict_proba(X_new)[:, 1]
    print(f"{name:8s} recall {recall_score(y_new, pr >= 0.5):.2f}"
          f"  precision {precision_score(y_new, pr >= 0.5):.2f}"
          f"  average precision {average_precision_score(y_new, pr):.3f}"
          f"  cost per 1000 {per_1000(pr >= 0.5)}")

times = np.where(y == 1, 30, 1)                     # write each cracked row 30 times
by_weight = LogisticRegression(class_weight={0: 1, 1: 30}).fit(X, y)
by_copies = LogisticRegression().fit(np.repeat(X, times, axis=0), np.repeat(y, times))
print("weight 30 or 30 copies, largest difference in w:",
      float(np.abs(by_weight.coef_ - by_copies.coef_).max().round(6)))
```

```text
balanced weights: [ 0.516 15.748]
plain    recall 0.46  precision 0.72  average precision 0.620  cost per 1000 326.0
balanced recall 0.87  precision 0.21  average precision 0.613  cost per 1000 173.2
weight 30 or 30 copies, largest difference in w: 0.0
```

Weighting moves the model's 0.5 boundary toward the sound bottles. Recall rises, precision falls, and average precision (the quality of the ranking) barely moves. In this problem, weights and a lower threshold reach about the same cost.

The last line shows that a weight of 30 and 30 copies of a row give the same fit, because the sums in $J$ are the same. The `balanced` weights have nearly this 1 to 30 ratio. Their overall size differs, which only changes how strong the penalty is in comparison.

Writing copies is **resampling**: it changes the rows, so it also works with models that accept no weights. **Random oversampling** adds randomly chosen copies of rare rows. **Random undersampling** keeps all rare rows and a random part of the common ones. The function below also has a `smote` branch, filled in by the next section.

```python
def resample(X, y, how, rng):
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if how == "over":
        idx = np.r_[neg, pos, rng.choice(pos, len(neg) - len(pos))]
        return X[idx], y[idx]
    if how == "under":
        idx = np.r_[pos, rng.choice(neg, len(pos), replace=False)]
        return X[idx], y[idx]
    if how == "smote":
        new = smote(X[pos], len(neg) - len(pos), 5, rng)
        return np.vstack([X, new]), np.r_[y, np.ones(len(new), int)]
    return X, y

for how in ["over", "under"]:
    X_r, y_r = resample(X, y, how, np.random.default_rng(0))
    cost_r = per_1000(LogisticRegression().fit(X_r, y_r).predict(X_new))
    print(f"{how:5s} rows {len(y_r):4d}  positives {y_r.sum():4d}  cost per 1000 at 0.5: {cost_r}")
```

```text
over  rows 7746  positives 3873  cost per 1000 at 0.5: 173.7
under rows  254  positives  127  cost per 1000 at 0.5: 174.0
```

Both get close to the weighted model. Oversampling creates no new cracks, and a flexible model can memorize the copies. Undersampling throws away most sound bottles here. That is a real loss with small data and a fair trade with millions of common rows, since training gets much faster.

**Check yourself:** (1) 990 negatives and 10 positives: what are the balanced weights, and how many rows are left after undersampling to equal shares? (2) Does weighting add information about cracked bottles?

<details><summary>Answers</summary>

(1) $1000/1980 \approx 0.505$ and $1000/20 = 50$; 20 rows. (2) No. It changes how much the existing examples count.

</details>

### 6. SMOTE: new rare points between old ones

**SMOTE** (synthetic minority oversampling technique, where the minority is the rarer class) makes new rare examples instead of copies. To make one, it:

1. picks a rare example $x_i$ at random;
2. picks one of its $k$ nearest rare neighbours, $x_j$ (usually $k = 5$);
3. draws a number $u$ between 0 and 1 and returns $`x_i + u\,(x_j - x_i)`$.

The new point lies on the straight line segment between the two. With $x_i = (2, 3)$, $x_j = (4, 7)$ and $u = 0.25$ it is $(2, 3) + 0.25 \cdot (2, 4) = (2.5, 4)$.

```python
def smote(X_rare, n_new, k, rng):
    d = ((X_rare[:, None, :] - X_rare[None, :, :]) ** 2).sum(axis=2)
    np.fill_diagonal(d, np.inf)                       # a point is not its own neighbour
    neighbours = np.argsort(d, axis=1)[:, :k]
    base = rng.integers(0, len(X_rare), n_new)
    other = neighbours[base, rng.integers(0, k, n_new)]
    u = rng.random((n_new, 1))                        # one u for all features of a point
    return X_rare[base] + u * (X_rare[other] - X_rare[base])

X_sm, y_sm = resample(X, y, "smote", np.random.default_rng(0))
m = LogisticRegression().fit(X_sm, y_sm)
print("rows", len(y_sm), " weights", m.coef_[0].round(2),
      " cost per 1000 at 0.5:", per_1000(m.predict(X_new)))
```

```text
rows 7746  weights [2.37 1.88]  cost per 1000 at 0.5: 172.3
```

![Two plots of sound bottles (grey dots), cracked bottles (blue circles) and synthetic points (orange crosses). On the left, the synthetic points lie on lines between cracked bottles, some running through sound ones. On the right, three mislabelled bottles (blue diamonds) sit among the sound ones, and further lines of synthetic points run from them across the sound region.](assets/smote.png)
*SMOTE trusts every rare point, including the wrong ones.*

- **Noise.** A mislabelled or freak rare point becomes the end of many segments, as in the right panel.
- **Overlap.** Where the classes mix, synthetic positives land among real negatives.
- **Gaps.** A point between two rare groups need not be rare, and with very few positives neighbours can belong to different groups.
- **Categories.** Halfway between the one-hot codes of two glass colours is no colour at all. imbalanced-learn has `SMOTENC` for mixed columns.
- **Many features and scale.** It relies on "nearest", which depends on [scaling](../knn-and-model-evaluation/README.md#2-distance-and-scaling) and says less [with many features](../knn-and-model-evaluation/README.md#3-k-ties-weights-and-cost).

**Check yourself:** (1) Can SMOTE create a point with a feature value larger than any rare example has? (2) What goes wrong if one feature is in grams and another in metres?

<details><summary>Answers</summary>

(1) No. Every new value lies between two existing ones. (2) The feature with larger numbers decides who the neighbours are, so scale first.

</details>

### 7. Resample inside the folds

Resampling before splitting is [data leakage](../knn-and-model-evaluation/README.md#6-data-leakage), because test rows must look like the data the model will meet. The first number below is produced by that mistake, the second by resampling only the training part of each fold. The third is measured on fresh bottles, as a reference.

```python
from sklearn.base import clone
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier

folds = StratifiedKFold(5, shuffle=True, random_state=0)
for model in [LogisticRegression(), KNeighborsClassifier(5)]:
    for how in ["over", "smote"]:
        rng = np.random.default_rng(0)
        X_r, y_r = resample(X, y, how, rng)                  # MISTAKE: before splitting
        wrong = cross_val_score(model, X_r, y_r, cv=folds,
                                scoring="average_precision").mean()
        right = []
        for tr, va in folds.split(X, y):
            X_f, y_f = resample(X[tr], y[tr], how, rng)      # training fold only
            p = clone(model).fit(X_f, y_f).predict_proba(X[va])[:, 1]
            right.append(average_precision_score(y[va], p))
        p = clone(model).fit(*resample(X, y, how, rng)).predict_proba(X_new)[:, 1]
        print(f"{type(model).__name__[:8]} {how:5s} wrong {wrong:.3f}"
              f"  inside folds {np.mean(right):.3f}  fresh {average_precision_score(y_new, p):.3f}")
```

```text
Logistic over  wrong 0.966  inside folds 0.682  fresh 0.612
Logistic smote wrong 0.970  inside folds 0.682  fresh 0.613
KNeighbo over  wrong 0.986  inside folds 0.495  fresh 0.373
KNeighbo smote wrong 0.971  inside folds 0.432  fresh 0.325
```

The wrong way is inflated for two reasons. Its test folds are half cracked, so it scores the model in a world where cracks are common, and average precision rises with the positive rate. It also puts copies, or near copies, of training rows into the test folds, which rewards a model such as KNN for memorizing. The honest estimate can still be some way from the fresh score, as it is here for KNN, because it rests on only 127 positives.

The library [imbalanced-learn](https://imbalanced-learn.org/stable/) (`pip install imbalanced-learn`) has `SMOTE` and many other samplers; nothing here depends on it. Its `SMOTE` follows the same rule as the function above and, on this table, gave almost the same weights and cost. Its `make_pipeline(SMOTE(), LogisticRegression())`, from `imblearn.pipeline`, resamples during `fit` and not during `predict`. scikit-learn's own pipeline cannot hold a sampler, because its transformers change `X` but never add rows to `y`.

**Check yourself:** (1) Why is the validation fold never resampled? (2) You undersample once, then cross-validate on the smaller table. Are copies a problem? Is anything?

<details><summary>Answers</summary>

(1) Its job is to imitate new data, which keeps the real positive rate. (2) There are no copies, but the test folds have the wrong positive rate, so precision and average precision are inflated.

</details>

### 8. Repairing the probabilities

Weights and resampling teach the model that cracks are commoner than they are. Its probabilities are then too high. The size of the error follows from the [odds form of Bayes' theorem](../../math/probability-and-statistics/bayesian-probability/README.md#3-odds-bayes-factors-and-repeated-updates): posterior odds are prior odds times the likelihood ratio of the readings $x$.

Random resampling within a class does not change what readings a cracked bottle produces, so the likelihood ratio stays. Only the prior odds change. Let $\beta$ be the factor by which the training odds of a positive were multiplied: the new ratio of positives to negatives divided by the old one. Writing $p_s$ for the probability from the resampled model and $p$ for the real one:

```math
\frac{p_s}{1-p_s} = \beta\,\frac{p}{1-p} \qquad\Longrightarrow\qquad p = \frac{p_s}{p_s + \beta\,(1-p_s)}
```

For balancing by any method, $\beta$ is (number of negatives)/(number of positives). For class weights it is the positive weight divided by the negative weight. In logistic regression the change is, in effect, $\ln \beta$ added to the intercept.

```python
from sklearn.metrics import log_loss

beta = (y == 0).sum() / (y == 1).sum()
p_s = weighted.predict_proba(X_new)[:, 1]
p_fixed = p_s / (p_s + beta * (1 - p_s))
print(f"beta {beta:.1f}, ln beta {np.log(beta):.2f}, intercept shift "
      f"{weighted.intercept_[0] - plain.intercept_[0]:.2f}")
print(f"real positive rate {y_new.mean():.4f}")
for name, probs in [("plain", p_new), ("balanced", p_s), ("corrected", p_fixed)]:
    print(f"{name:9s} mean probability {probs.mean():.4f}  log loss {log_loss(y_new, probs):.4f}")
```

```text
beta 30.5, ln beta 3.42, intercept shift 3.29
real positive rate 0.0295
plain     mean probability 0.0309  log loss 0.0651
balanced  mean probability 0.1607  log loss 0.2400
corrected mean probability 0.0306  log loss 0.0655
```

![Predicted probability against observed share of cracked bottles, on log scales. The plain and corrected models follow the diagonal, with some scatter at the smallest probabilities. The balanced model lies far below it, predicting probabilities much higher than what is observed.](assets/probabilities.png)
*Balanced weights overstate the chance of a crack; the correction puts it back.*

The correction is exact for a perfect model and approximate for a fitted one, since the penalty and the model's shape also matter. With SMOTE it is rougher, because synthetic points change what positives look like. If you need trustworthy probabilities and have no special reason to resample, training on the data as it is avoids the repair. [Calibration](../logistic-regression-and-naive-bayes/README.md#9-two-ways-to-model-and-whether-to-believe-them) is the general tool for checking them.

The formula also explains section 5. Flagging at $p_s \ge 0.5$ is the same as flagging at $p \ge 1/(1+\beta)$, a threshold near the positive rate.

**Check yourself:** (1) You undersample, keeping 1 negative in 20 and all positives. What is $\beta$? (2) That model says 0.5. What is the corrected probability?

<details><summary>Answers</summary>

(1) 20. (2) $0.5 / (0.5 + 20 \cdot 0.5) = 1/21 \approx 0.048$.

</details>

### 9. Mini-project: which remedy helps on the bottle line?

Now compare fairly. Each recipe gets the same treatment: out-of-fold probabilities with resampling inside the folds, a threshold chosen for cost on those, a refit on all training rows, and a judgement on the fresh bottles. Ten training sets of 4,000 bottles show how much luck there is.

```python
def best_threshold(y, p):
    order = np.argsort(-p)                                   # flag from the top down
    found = np.cumsum(y[order])
    alarms = np.cumsum(1 - y[order])
    return p[order][np.argmin(20 * (y.sum() - found) + alarms)]

def run(how, class_weight, seed):
    X_t, y_t = make_bottles(4000, seed)
    rng = np.random.default_rng(1000 + seed)
    oof = np.zeros(len(y_t))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=seed).split(X_t, y_t):
        m = LogisticRegression(class_weight=class_weight)
        oof[va] = m.fit(*resample(X_t[tr], y_t[tr], how, rng)).predict_proba(X_t[va])[:, 1]
    m = LogisticRegression(class_weight=class_weight).fit(*resample(X_t, y_t, how, rng))
    p = m.predict_proba(X_new)[:, 1]
    return per_1000(p >= 0.5), per_1000(p >= best_threshold(y_t, oof))

recipes = [("plain", "none", None), ("weights", "none", "balanced"), ("oversample", "over", None),
           ("undersample", "under", None), ("SMOTE", "smote", None)]
print(f"flag nothing {per_1000(y_new * 0)}, flag everything {per_1000(y_new * 0 + 1)}")
table = {}
for name, how, cw in recipes:
    table[name] = np.array([run(how, cw, seed) for seed in range(10)])
    at_half, tuned = table[name].T
    wins = (tuned < table["plain"][:, 1]).sum()         # seeds on which it beats plain
    print(f"{name:11s} at 0.5: {at_half.mean():5.1f}   tuned: {tuned.mean():5.1f}"
          f" (sd {tuned.std():3.1f})  wins {wins}")
```

```text
flag nothing 589.1, flag everything 970.5
plain       at 0.5: 353.5   tuned: 176.2 (sd 6.9)  wins 0
weights     at 0.5: 177.8   tuned: 174.1 (sd 3.7)  wins 4
oversample  at 0.5: 178.1   tuned: 173.9 (sd 3.8)  wins 6
undersample at 0.5: 178.7   tuned: 174.4 (sd 4.4)  wins 7
SMOTE       at 0.5: 176.4   tuned: 174.9 (sd 5.2)  wins 5
```

![Dot plot of cost per 1000 bottles for five recipes over ten training sets. With the threshold at 0.5, the plain model costs about twice as much as the others. With tuned thresholds, the five groups of dots overlap almost completely.](assets/comparison.png)
*Once each recipe has a sensible threshold, the differences are smaller than the spread between training sets.*

At 0.5, the plain model is far behind, and each of the four others repairs it. After tuning, the averages are within a few units of each other, which is less than the spread between training sets, and each recipe beats the tuned plain model on some sets and loses on others. Nothing here justifies naming a winner. The plain model with a tuned threshold is as good as any and keeps honest probabilities.

The four other recipes already balance the classes, so tuning moved their averages only a little from what 0.5 gave. These results hold for a logistic regression on two features. With another model or harder data the order can differ, so run the comparison on your own problem.

**Check yourself:** (1) Recipe A beats recipe B on one split by 3 units. Is A better? (2) Why is the fresh set not used to choose thresholds?

<details><summary>Answers</summary>

(1) You cannot tell. Differences of that size appear from the training sample alone. (2) It stands for the future; choosing on it would make the reported costs optimistic.

</details>

### 10. Very rare cases, and collecting more

With a handful of positives a classifier has little to learn from, and with none it cannot learn the class at all. **Anomaly detection** turns the problem round: describe what normal looks like from the common class, then flag whatever is far from it. The simplest score adds up each feature's squared distance from the normal mean, in standard deviations.

Below, the training data holds only a few cracks and no bubble, a different fault that lowers both readings.

```python
X_t, y_t = make_bottles(4000, 3, rate=0.001)
rng = np.random.default_rng(4)
bubbles = rng.normal(-3.0, 1.0, (500, 2))                  # a fault never seen in training
good = X_t[y_t == 0]

def anomaly(A):
    return (((A - good.mean(axis=0)) / good.std(axis=0)) ** 2).sum(axis=1)

clf = LogisticRegression().fit(X_t, y_t)
limits = np.quantile(clf.predict_proba(good)[:, 1], 0.97), np.quantile(anomaly(good), 0.97)   # 3% alarms
for name, A in [("cracks ", X_new[y_new == 1]), ("bubbles", bubbles)]:     # recall on each fault
    print(name, f"classifier finds {(clf.predict_proba(A)[:, 1] > limits[0]).mean():.2f}",
          f" anomaly score finds {(anomaly(A) > limits[1]).mean():.2f}")
```

```text
cracks  classifier finds 0.70  anomaly score finds 0.66
bubbles classifier finds 0.00  anomaly score finds 0.96
```

The classifier does a little better on the fault it was shown and finds none of the new one. The distance score knows nothing about faults and notices both, though it also flags odd but harmless bottles. scikit-learn offers stronger detectors, such as `IsolationForest` and `LocalOutlierFactor(novelty=True)`. They are judged with the same metrics, so keep every positive you have for evaluation.

Section 1 suggests the other remedy: get more positives. Record for longer, pool several production lines, or inspect by hand a random sample of bottles the model passed. Do not label only what the model flags, because you would never learn about its misses. If you collect extra positives on purpose, the data no longer has the real positive rate, and the correction of section 8 applies.

**Check yourself:** (1) Why might an anomaly score raise many false alarms? (2) You add 500 cracked bottles from an archive to the training data. What happens to the predicted probabilities?

<details><summary>Answers</summary>

(1) Unusual does not mean faulty. (2) They rise, because the training positive rate is now above the real one. Correct them with $\beta$.

</details>

## Common mistakes

- **Treating the ratio as the problem.** Count the positives, and check whether a different threshold already solves it.
- **Resampling the whole table.** Resample training folds only, and leave validation and test data as they are.
- **Comparing a remedy at 0.5 with a plain model at 0.5.** Give every recipe the same threshold tuning.
- **Using balanced weights and then reading probabilities.** Correct them, or do not weight.
- **Keeping the default scorer of the threshold tuner.** Balanced accuracy may not match your costs.
- **Quoting recall from a handful of positives** without saying how many there were.

## Why this matters for AI/ML

Fraud checks, fault prediction, safety monitoring and medical screening all look for something rare. The team needs a threshold set by what mistakes cost and how many alarms people can handle, and enough positives to trust the numbers. Neural networks use the same ideas in the form of weighted losses, sampling rare classes more often in each batch, and focal loss, which down-weights examples the model already gets right. The positive rate can also change after release, for example when a machine wears out, so teams monitor it and revisit the threshold ([MLOps](../../deep-learning/mlops/README.md)).

## Summary

Imbalance hurts through too few positives, through overlap combined with a default threshold, and through metrics that the common class dominates. Measure precision, recall or precision at k against what guessing would score, stratify your splits, and choose the threshold from costs. Class weights and oversampling do nearly the same thing, undersampling trades data for speed, and SMOTE interpolates between rare neighbours. Resample inside the folds. Weights and resampling shift probabilities by a factor $\beta$ in the odds, which you can undo. Next comes [Support Vector Machines](../support-vector-machines/README.md).

## Further reading

Free books, documentation and papers are listed in [resources.md](resources.md).

## Practice

- [Notebook](notebook.ipynb): the same ideas on beehives that are about to swarm.

  | Lesson section | Notebook section |
  |---|---|
  | 1 to 3. Problem, metrics, splits | 1. The data, 2. Count or ratio, 3. Metrics and guessing, 4. Noisy scores |
  | 4 and 5. Threshold, weights, resampling | 5. Move the threshold, 6. Weights and copies |
  | 6 and 7. SMOTE, folds | 7. SMOTE, 8. The leak |
  | 8 to 10. Probabilities, comparison, anomalies | 9. Correction, 10. Compare, 11. Anomaly score |

- [Exercises](exercises/problems.md) (with [solutions](exercises/solutions.md)): ten problems, easy to harder.
- [Assignment](assignment.md): decide which heat pumps get a service visit.

---

[← Previous: Data Visualization](../data-visualization/README.md) | [Next: Support Vector Machines →](../support-vector-machines/README.md)
