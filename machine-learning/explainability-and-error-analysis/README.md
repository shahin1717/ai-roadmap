# Explainability and Error Analysis

**Course:** [Machine Learning](../README.md) · **Hands-on:** [notebook.ipynb](notebook.ipynb) · **Practice:** [exercises](exercises/problems.md), [assignment](assignment.md)

A tool-hire cooperative lends drills, ladders, sanders and tile cutters. A model guesses which loans will come back late, and flagged members are asked for a deposit. It is right about 78% of the time, which says nothing about who gets the other 22%, why, or what the model is using. This topic gives you tools for those questions.

## Learning goals

By the end of this topic you can:

- sort a model's mistakes by cause and estimate what fixing each cause could gain;
- report a score per slice with counts and intervals, and compare error rates between groups;
- compute permutation importance and partial dependence, and recognise when they mislead;
- compute Shapley values by hand and in NumPy, build a local linear explanation, and say what neither can show.

## Prerequisites

- [The confusion matrix](../knn-and-model-evaluation/README.md#8-the-confusion-matrix-precision-and-recall), [ROC curves and AUC](../knn-and-model-evaluation/README.md#9-thresholds-roc-and-precision-recall-curves) and [data leakage](../knn-and-model-evaluation/README.md#6-data-leakage). Also [reading coefficients](../linear-regression/README.md#6-reading-the-coefficients), [odds ratios](../logistic-regression-and-naive-bayes/README.md#5-odds-ratios-and-thresholds) and [confidence intervals](../../math/probability-and-statistics/hypothesis-testing-and-confidence-intervals/README.md#6-confidence-intervals). The code needs Python 3.10 or newer with NumPy, pandas, scikit-learn and SciPy.

## Outline

Errors: [the model](#1-one-score-hides-a-lot), [reading mistakes](#2-read-the-mistakes-and-count-causes), [slices and fairness](#3-slices-and-fairness). Explanations: [which features](#4-which-features-does-the-model-use), [partial dependence](#5-partial-dependence-and-ice), [LIME](#6-lime-a-straight-line-nearby), [Shapley values](#7-shapley-values), [limits](#what-explanations-cannot-do). Then a [mini-project](#mini-project-debug-a-colleagues-model). This topic teaches error analysis and model explanation (see the [ownership map](../../docs/design-notes.md)).

| Left for later | Where |
|---|---|
| How a tree splits, and impurity | [Decision trees](../decision-trees/README.md) |
| Forests of trees | [Random forests and bagging](../random-forests-and-bagging/README.md) |
| Boosted trees | [Gradient boosting](../gradient-boosting/README.md) |

## Key intuition

| Word | Meaning |
|---|---|
| error analysis | studying the wrong predictions to decide what to fix |
| slice | the examples that share a property, such as all tile-cutter loans |
| global or local explanation | how the model behaves overall, or why it gave one output |
| feature importance | a number for how much the model relies on a feature |

All data on this page is invented, so nothing here is a fact about real borrowers. Run the code blocks in order in one Python session. The outputs come from scikit-learn 1.9, and other versions can differ in the last digits.

### 1. One score hides a lot

Two models with the same accuracy can fail on quite different people, and some mistakes cost more than others. Start by building the data and a model, and put [baselines](../what-is-machine-learning/README.md#7-baselines) beside it: flagging nobody, the desk's rule of thumb and a simple model. A loan is flagged when the predicted probability of being late is at least 0.5.

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def make_loans(n, seed, sunday_bug=True):
    rng = np.random.default_rng(seed)
    item = rng.choice(["drill", "ladder", "sander", "tile cutter"], n, p=[0.37, 0.25, 0.20, 0.18])
    trade, loan_days = (rng.random(n) < 0.5).astype(int), rng.integers(1, 15, n)
    hill = (rng.random(n) < 0.35).astype(int)
    distance = np.where(hill == 1, rng.uniform(3, 9, n), rng.uniform(0.2, 4, n)).round(1)
    travel = np.clip(4 * distance + rng.normal(0, 1.5, n), 1, None).round()
    past_late, months = rng.poisson(0.5, n), rng.integers(1, 61, n)
    tile = (item == "tile cutter").astype(int)
    tile_m2 = np.where(tile == 1, rng.integers(3, 41, n), 0)
    sunday = (rng.random(n) < 0.15).astype(int)

    # hidden rule for really being late, as log-odds
    pace = np.where(trade == 1, 0.3, -0.3) * (loan_days - 7.5)
    big_job = 5.0 * tile * (tile_m2 / loan_days > 2.5)
    z = -4.3 + pace + 1.0 * past_late + 0.4 * distance + big_job
    late = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)

    # the desk logs some Sunday drop-box returns on Monday, so they look late
    wrong = (sunday == 1) & (late == 0) & (rng.random(n) < 0.6) & sunday_bug
    reason = rng.choice(["forgot", "job ran over", "no lift to the shop", "ill", "no reason given"],
                        n, p=[0.3, 0.3, 0.15, 0.1, 0.15])
    reason = np.where((big_job > 0) & (rng.random(n) < 0.8), "job ran over", reason)
    note = np.where(wrong, "in drop box Monday morning", np.where(late == 1, reason, ""))
    calls = np.where((late == 1) | wrong, rng.poisson(1.6, n), rng.binomial(1, 0.03, n))

    return pd.DataFrame(dict(
        loan_days=loan_days, trade=trade, past_late=past_late, distance_km=distance, travel_min=travel,
        member_months=months, ladder=(item == "ladder").astype(int), sander=(item == "sander").astype(int),
        tile_cutter=tile, tile_m2=tile_m2, sunday_due=sunday, district=np.where(hill == 1, "hill", "river"),
        reminder_calls=calls, note=note, late=np.where(wrong, 1, late)))


FEATURES = ["loan_days", "trade", "past_late", "distance_km", "travel_min",
            "member_months", "ladder", "sander", "tile_cutter"]


def make_model():
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, random_state=0)


loans, val = make_loans(4000, seed=1), make_loans(2000, seed=2)
X, y = loans[FEATURES].to_numpy(float), loans["late"].to_numpy()
X_val, y_val = val[FEATURES].to_numpy(float), val["late"].to_numpy()
model = make_model().fit(X, y)

p = model.predict_proba(X_val)[:, 1]
flag = p >= 0.5
logistic = make_pipeline(StandardScaler(), LogisticRegression()).fit(X, y)
for name, guess in [("never late", np.zeros(len(val), bool)), ("late before", val["past_late"] > 0),
                    ("logistic", logistic.predict(X_val) == 1), ("boosted trees", flag)]:
    print(f"{name:14s} error rate {np.mean(guess != y_val):.3f}")
print(f"AUC: logistic {roc_auc_score(y_val, logistic.predict_proba(X_val)[:, 1]):.3f}, "
      f"boosted trees {roc_auc_score(y_val, p):.3f}")
```

```text
never late     error rate 0.300
late before    error rate 0.403
logistic       error rate 0.237
boosted trees  error rate 0.225
AUC: logistic 0.739, boosted trees 0.782
```

`trade` is 1 for a member who borrows for paid work. `HistGradientBoostingClassifier` is a **tree ensemble**: it adds up the answers of many small yes-or-no question trees ([gradient boosting](../gradient-boosting/README.md)). It has no short formula to read, so you need other tools to see inside it. The desk's rule is worse than flagging nobody, and the trees are a little ahead of logistic regression. When the class you care about is rare, report the [metrics for rare positives](../imbalanced-data/README.md#2-metrics-for-rare-positives) as well.

Also ask what a person could do. Give 100 of these rows, targets hidden, to two experienced volunteers. If they do much better than the model, there is signal the model misses. If they do no better and often disagree, the columns may not hold the answer.

**Check yourself:** (1) Your model has error 0.29 and "never late" has 0.30. What do you conclude? (2) The volunteers see the note column and the model does not. Is that a fair comparison?

<details><summary>Answers</summary>

(1) At this threshold it is barely better than doing nothing. Check AUC and the slices before using it. (2) No. The note is written after the return, so it is not available at booking time.
</details>

### 2. Read the mistakes and count causes

**Error analysis** comes before any new model: collect the wrong predictions, read them, tag a cause for each, and count the tags.

```python
wrong = flag != y_val
print(f"errors {wrong.sum()} of {len(val)} ({wrong.mean():.3f}), late share {y_val.mean():.3f}")
surest = np.argsort(-np.abs(y_val - p))[:5]
shown = ["loan_days", "tile_cutter", "distance_km", "sunday_due", "late", "note"]
print(val.iloc[surest][shown].assign(p=p[surest].round(2)).to_string(index=False))


def tag(row):
    if "drop box" in row["note"]:
        return "logged late by the desk"
    if row["tile_cutter"] == 1:
        return "tile job"
    if row["note"] in ("ill", "no lift to the shop"):
        return "outside our columns"
    return "other late return" if row["late"] == 1 else "other false alarm"


counts = val[wrong].apply(tag, axis=1).value_counts()
print(pd.DataFrame({"errors": counts, "share": (counts / wrong.sum()).round(2),
                    "error rate if all fixed": ((wrong.sum() - counts) / len(val)).round(3)}))
```

```text
errors 449 of 2000 (0.225), late share 0.300
 loan_days  tile_cutter  distance_km  sunday_due  late                       note    p
        14            0          0.9           1     1 in drop box Monday morning 0.05
         2            1          2.4           0     0                            0.95
         2            1          4.5           0     0                            0.94
         4            0          1.0           0     1               job ran over 0.07
         1            0          3.8           1     1 in drop box Monday morning 0.07
                         errors  share  error rate if all fixed
other late return           146   0.33                    0.152
logged late by the desk     109   0.24                    0.170
tile job                    100   0.22                    0.174
other false alarm            51   0.11                    0.199
outside our columns          43   0.10                    0.203
```

The first table lists the five most confident mistakes. Sorting this way is a quick way to find **label noise**, meaning wrong targets: the model is sure, the record disagrees, and sometimes the record is at fault. Two of the five are returns left in the drop box on Sunday and typed in on Monday. Other mistakes are **ambiguous**: two sensible people would not agree on the answer from the columns available. Real tagging is done by reading a random 50 to 100 errors, and `tag` stands in for that work.

The last column is a **ceiling**: it assumes every error with that tag disappears and nothing else breaks. It still ranks the work. The desk's logging and tile jobs look worthwhile, while "other late return" is a mixed group that needs more reading. Illness is in no column, so no model change will predict it.

**Check yourself:** (1) A cause covers 6% of errors and the error rate is 20%. What is the largest gain from fixing it? (2) Why tag a random sample as well as the most confident errors?

<details><summary>Answers</summary>

(1) $0.06 \times 0.20 = 0.012$, so 1.2 points. (2) The confident ones are a special group. Their causes need not be the common ones.
</details>

### 3. Slices and fairness

A **slice** is a subset defined by a property. Compute the metric for each, always with the count and an interval (`rate` gives a 95% [Wilson interval](../../math/probability-and-statistics/hypothesis-testing-and-confidence-intervals/README.md#how-precise-is-a-test-accuracy)). The block then scores 40 random groups of 150 loans, which have nothing in common. It ends with a search for **slices you did not think of**: a shallow [decision tree](../decision-trees/README.md) with the target "was the model wrong?", which picks up to two levels of yes-or-no questions that separate high-error rows from the rest.

```python
from scipy.stats import binomtest
from sklearn.tree import DecisionTreeClassifier, export_text


def rate(hits, mask):
    k, n = int((hits & mask).sum()), int(mask.sum())
    low, high = binomtest(k, n).proportion_ci(method="wilson")
    return f"{k / n:.3f} ({low:.3f} to {high:.3f}) n={n}"


hill, tile, home = val["district"] == "hill", val["tile_cutter"] == 1, val["trade"] == 0
for name, mask in [("all", val["late"] >= 0), ("river", ~hill), ("hill", hill), ("tile cutter", tile),
                   ("home use", home), ("trade use", ~home), ("due on Sunday", val["sunday_due"] == 1)]:
    print(f"{name:14s} error rate {rate(wrong, mask)}")

rng = np.random.default_rng(1)
rates = [wrong[rng.choice(len(val), 150, replace=False)].mean() for _ in range(40)]
print(f"random slices of 150: from {min(rates):.3f} to {max(rates):.3f}")

columns = FEATURES + ["sunday_due"]
finder = DecisionTreeClassifier(max_depth=2, min_samples_leaf=100, random_state=0).fit(val[columns], wrong)
print(export_text(finder, feature_names=columns, show_weights=True))
```

```text
all            error rate 0.225 (0.207 to 0.243) n=2000
river          error rate 0.198 (0.177 to 0.221) n=1288
hill           error rate 0.272 (0.241 to 0.306) n=712
tile cutter    error rate 0.294 (0.250 to 0.343) n=367
home use       error rate 0.223 (0.198 to 0.250) n=979
trade use      error rate 0.226 (0.202 to 0.253) n=1021
due on Sunday  error rate 0.503 (0.447 to 0.560) n=294
random slices of 150: from 0.160 to 0.307
|--- sunday_due <= 0.50
|   |--- distance_km <= 4.45
|   |   |--- weights: [1054.00, 178.00] class: False
|   |--- distance_km >  4.45
|   |   |--- weights: [351.00, 123.00] class: False
|--- sunday_due >  0.50
|   |--- loan_days <= 7.50
|   |   |--- weights: [78.00, 56.00] class: False
|   |--- loan_days >  7.50
|   |   |--- weights: [68.00, 92.00] class: True
```

Random groups reach 0.31 by luck alone, so treat a surprising small slice as a question and check it on new data ([many tests](../../math/probability-and-statistics/hypothesis-testing-and-confidence-intervals/README.md#9-many-tests-and-effects-that-matter)). Slice rates can also tell a different story from the total, as in [Simpson's paradox](../data-visualization/README.md#10-charts-that-mislead).

In the tree, each `weights` pair counts right and wrong predictions in a group. In the last one, Sunday loans longer than 7 days, 92 of 160 are wrong. The table above never crossed those two properties. The tree tries many splits, so confirm what it finds on other data.

Fairness is a question about slices too. A wrongly flagged member pays a deposit for no reason, so compare that **false alarm rate** (flagged, among those on time) across districts, then try models with and without the columns that reveal the district. Compare the share of [missing values](../data-cleaning/README.md#5-missing-values-hidden-ones-and-reasons) per group in the same way.

```python
for name, mask in [("river", ~hill), ("hill", hill)]:
    print(f"{name:6s} late share {y_val[mask].mean():.3f}   false alarms {rate(flag, mask & (y_val == 0))}")

near = [c for c in FEATURES if c not in ("distance_km", "travel_min")]
for name, cols in [("with district", FEATURES + ["hill"]), ("without distance too", near)]:
    train_x = loans.assign(hill=loans["district"] == "hill")[cols].to_numpy(float)
    flags = make_model().fit(train_x, y).predict_proba(val.assign(hill=hill)[cols].to_numpy(float))[:, 1] >= 0.5
    river_fa, hill_fa = (flags[m & (y_val == 0)].mean() for m in (~hill, hill))
    print(f"{name:21s} false alarms river {river_fa:.3f}, hill {hill_fa:.3f}, error {np.mean(flags != y_val):.3f}")
spy = make_pipeline(StandardScaler(), LogisticRegression()).fit(X, loans["district"])
print(f"district guessed from the model's own features: {spy.score(X_val, val['district']):.3f} correct")
```

```text
river  late share 0.242   false alarms 0.049 (0.037 to 0.065) n=976
hill   late share 0.404   false alarms 0.156 (0.124 to 0.193) n=424
with district         false alarms river 0.049, hill 0.156, error 0.225
without distance too  false alarms river 0.089, hill 0.080, error 0.243
district guessed from the model's own features: 0.908 correct
```

Hill members who return on time are flagged about three times as often, and their late share is higher too. The model never saw `district`, but it saw `distance_km`, and hill members live farther away. A feature that carries the information of a removed one is a **proxy**, so adding `district` changes nothing. Dropping the proxies closes the gap here and costs accuracy, because distance does go with lateness in this data.

There is no single definition of fair. You might ask for equal false alarm rates, equal miss rates, or flags that are equally often correct in both groups. When late shares differ and the model is imperfect, these cannot all hold at once. Choosing is a decision about harm, to be made with the people affected.

**Check yourself:** (1) A slice of 20 has 8 errors, against 22% overall. Is it a real weak spot? (2) Are equal error rates the same as equal false alarm rates?

<details><summary>Answers</summary>

(1) You cannot tell: the 95% interval runs from about 22% to 61%. (2) No. Two groups can share an error rate while one gets mostly false alarms and the other mostly misses.
</details>

### 4. Which features does the model use?

A **global** explanation describes the model over many examples ("it relies mostly on loan length"). A **local** one describes a single output ("this loan was flagged because it is short and far away"). Both explain **the model**, meaning the function it computes. Neither shows how **the world** works.

For logistic regression the weights are the explanation. With standardized features, $e^{w_j}$ is the factor by which the odds change when feature $j$ rises by one standard deviation and the others stay fixed. Without scaling the sizes are not comparable, and with [correlated features](../linear-regression/README.md#6-reading-the-coefficients) "the others stay fixed" describes loans that hardly exist.

Here distance and travel time are almost one quantity, so the model splits one effect between two weights of equal size, and refitting without travel time would roughly double the distance weight. The weights also miss something: the hidden rule makes longer loans riskier for trade users and safer for home users, and one weight for `loan_days` cannot say both.

**Permutation importance** works for any model. To ask how much a model relies on a feature, break the link: shuffle that column among the validation rows and see how far the score falls. The drop is in the units of the score, here AUC. Shuffling is random, so repeat it and report mean and spread.

```python
from sklearn.inspection import permutation_importance


def shuffle_drop(X, columns, repeats=10, seed=0):
    rng = np.random.default_rng(seed)
    drops = []
    for _ in range(repeats):
        Z = X.copy()
        Z[:, columns] = X[rng.permutation(len(X))][:, columns]      # same order for all `columns`
        drops.append(roc_auc_score(y_val, p) - roc_auc_score(y_val, model.predict_proba(Z)[:, 1]))
    return np.mean(drops), np.std(drops)


pair = [FEATURES.index("distance_km"), FEATURES.index("travel_min")]
library = permutation_importance(model, X_val, y_val, scoring="roc_auc", n_repeats=10, random_state=0)
for i in np.argsort(-library.importances_mean)[:6]:
    mine, spread = shuffle_drop(X_val, [i])
    print(f"{FEATURES[i]:12s} ours {mine:.3f} ± {spread:.3f}   scikit-learn {library.importances_mean[i]:.3f}")
print(f"distance and travel shuffled together: drop {shuffle_drop(X_val, pair)[0]:.3f}")
smaller = make_model().fit(np.delete(X, pair[1], axis=1), y)
print(f"AUC with travel_min {roc_auc_score(y_val, p):.3f}, "
      f"without {roc_auc_score(y_val, smaller.predict_proba(np.delete(X_val, pair[1], axis=1))[:, 1]):.3f}")
```

```text
tile_cutter  ours 0.112 ± 0.007   scikit-learn 0.106
loan_days    ours 0.083 ± 0.005   scikit-learn 0.083
trade        ours 0.057 ± 0.006   scikit-learn 0.056
past_late    ours 0.030 ± 0.003   scikit-learn 0.034
travel_min   ours 0.020 ± 0.002   scikit-learn 0.021
distance_km  ours 0.015 ± 0.002   scikit-learn 0.016
distance and travel shuffled together: drop 0.061
AUC with travel_min 0.782, without 0.782
```

The two methods agree up to shuffling noise. A value of about 0.1 for `tile_cutter` means the AUC falls by about 0.1 when that column is scrambled. Measure on **held-out** data: on training data you also measure what the model memorized.

The last lines show **the correlated-features trap**. Shuffled alone, distance and travel time look minor, because the model still reads the location from the other one. Shuffled together they matter much more. Yet retraining without `travel_min` loses nothing.

Impurity importance can mislead. Tree models in scikit-learn also offer `feature_importances_`, which adds up how much each feature helped split the **training** data. A feature with many distinct values offers many chances to split. A [random forest](../random-forests-and-bagging/README.md) (the average of many deeper trees) shows it after adding a meaningless receipt number:

```python
from sklearn.ensemble import RandomForestClassifier

with_receipt = np.column_stack([X, np.random.default_rng(5).integers(0, 10**6, len(X))])
val_receipt = np.column_stack([X_val, np.random.default_rng(6).integers(0, 10**6, len(X_val))])
forest = RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=2).fit(with_receipt, y)
honest = permutation_importance(forest, val_receipt, y_val, scoring="roc_auc", n_repeats=5, random_state=0)
for i in np.argsort(-forest.feature_importances_)[:4]:
    print(f"{(FEATURES + ['receipt_no'])[i]:14s} impurity {forest.feature_importances_[i]:.3f}"
          f"   permutation {honest.importances_mean[i]:+.3f}")
```

```text
receipt_no     impurity 0.186   permutation -0.002
distance_km    impurity 0.166   permutation +0.016
member_months  impurity 0.158   permutation +0.000
loan_days      impurity 0.140   permutation +0.055
```

**Check yourself:** (1) A logistic weight is 0.02 for distance in metres. Is distance unimportant? (2) Does a zero permutation importance prove a feature is unrelated to the target?

<details><summary>Answers</summary>

(1) You cannot tell without the scale: per kilometre it is 20. (2) No. The model may use a correlated feature instead, or may have missed the pattern.
</details>

### 5. Partial dependence and ICE

An importance value says nothing about direction. A **partial dependence** (PD) curve sets one feature to the value $v$ in every row and averages the predictions, for each $v$ in turn. **ICE** curves (individual conditional expectation) skip the average and keep one line per row.

```python
from sklearn.inspection import partial_dependence

days = np.arange(1, 15)
curves = np.empty((len(X_val), len(days)))
for k, v in enumerate(days):
    Z = X_val.copy()
    Z[:, FEATURES.index("loan_days")] = v
    curves[:, k] = model.predict_proba(Z)[:, 1]

result = partial_dependence(model, X_val, [0], kind="both", method="brute",
                            response_method="predict_proba", grid_resolution=50)
print("same as scikit-learn:", np.allclose(result["average"][0], curves.mean(0)),
      np.allclose(result["individual"][0], curves))
for name, part in [("everyone", curves), ("home use", curves[home]), ("trade use", curves[~home])]:
    print(f"{name:10s} days 1, 4, 7, 10, 14: {part.mean(0)[[0, 3, 6, 9, 13]].round(2)}")

moved = X_val.copy()
moved[:, pair[0]] = 8.0                                    # everyone now lives 8 km away
off = [np.mean(np.abs(rows[:, pair[1]] - 4 * rows[:, pair[0]]) > 5) for rows in (X_val, moved)]
print(f"travel time off by over 5 minutes: real rows {off[0]:.3f}, moved rows {off[1]:.3f}")
```

```text
same as scikit-learn: True True
everyone   days 1, 4, 7, 10, 14: [0.4  0.34 0.29 0.25 0.31]
home use   days 1, 4, 7, 10, 14: [0.57 0.44 0.29 0.21 0.18]
trade use  days 1, 4, 7, 10, 14: [0.24 0.26 0.29 0.28 0.43]
travel time off by over 5 minutes: real rows 0.001, moved rows 0.864
```

![Faint lines, one for each of 90 loans, with three thick averages. As loan length grows the home use average falls from about 0.57 to 0.18, the trade use average rises from about 0.24 to 0.43, and the average of everyone falls and then turns up, much flatter than the home curve.](assets/pdp-ice.png)

*The average hides two opposite behaviours.*

The overall curve says longer loans are mostly safer. For trade members the model says the opposite. Such an **interaction** (the effect of one feature depends on another) shows up as ICE lines of different shapes. `method="brute"` asks for the computation above; scikit-learn's shortcut for some tree models works on raw scores, not probabilities.

The last lines show a flaw: setting distance to 8 km while travel time stays at 5 minutes asks the model about a loan that cannot exist, and its guess there enters the average.

**Check yourself:** (1) Every ICE line is parallel to the PD curve. What does that say? (2) Why is a PD curve less trustworthy where data is sparse?

<details><summary>Answers</summary>

(1) The model uses that feature additively: no interaction with the others on this scale. (2) The model's output there is guesswork, and the average includes it.
</details>

### 6. LIME: a straight line nearby

A complex function can look roughly straight close to one point. **LIME** (local interpretable model-agnostic explanations) samples points around the example, asks the model for their predictions, and fits a linear model that gives nearer points more weight. Its weights are the local explanation. This is the idea in a few lines; the published `lime` package prepares features differently.

```python
from sklearn.linear_model import LinearRegression

cols = [FEATURES.index(c) for c in ["loan_days", "past_late", "distance_km", "travel_min", "member_months"]]


def local_weights(x, width, seed, samples=1000):
    rng = np.random.default_rng(seed)
    step = rng.normal(size=(samples, len(cols)))              # in standard deviations
    Z = np.tile(x, (samples, 1))
    Z[:, cols] += step * X[:, cols].std(axis=0)
    near = np.exp(-(step**2).sum(axis=1) / width**2)
    line = LinearRegression().fit(step, model.predict_proba(Z)[:, 1], sample_weight=near)
    return line.coef_, near.sum() ** 2 / (near**2).sum()      # weights, effective sample size


# one loan: 2 days, home use, no late returns, 6.6 km away, 1 month a member
i = int(np.flatnonzero((p > 0.6) & home & ~tile & (val["loan_days"] <= 3) & (val["distance_km"] > 5))[0])
x = X_val[i]
for width in [0.3, 5]:
    for seed in [0, 1]:
        w, effective = local_weights(x, width, seed)
        print(f"width {width:<3} seed {seed}  " + " ".join(f"{v:+.2f}" for v in w), f" rows that count {effective:.0f}")
```

```text
width 0.3 seed 0  -0.23 +0.11 +0.13 +0.03 +0.08  rows that count 7
width 0.3 seed 1  -0.37 +0.04 +0.08 +0.16 +0.15  rows that count 4
width 5   seed 0  -0.16 +0.05 +0.06 +0.05 -0.01  rows that count 987
width 5   seed 1  -0.16 +0.06 +0.06 +0.04 -0.00  rows that count 986
```

The five weights follow the order in `cols`. The **kernel width** sets how fast a sample's weight fades with distance, and "rows that count" estimates how many samples still matter. A wide kernel gives stable weights that describe a broad area. A narrow one rests on a handful of samples, so the weights jump with the random seed: the travel time weight goes from 0.03 to 0.16, and `member_months`, near zero at the wide setting, gets +0.08 and +0.15. Report the width, rerun with several seeds, and check that the line predicts the model well nearby.

**Check yourself:** (1) Why does `loan_days` have a negative weight here? (2) Sampling each feature independently, what goes wrong for distance and travel time?

<details><summary>Answers</summary>

(1) This is a home user: near this point, more days lower the predicted risk. (2) Many samples pair a long distance with a short travel time, which never happens.
</details>

### 7. Shapley values

**Shapley values** come from game theory: players earn something together and each should get a fair share. Here the players are features and the earnings are a prediction. Add the features one at a time, record how much each addition changes the output, and average over **every order**. That average is the feature's share $\phi_j$.

Suppose the predicted chance of lateness, in percent, is known for every set of facts about one loan: B (brief loan), H (home user), D (lives far away).

| Facts known | none | B | H | D | B, H | B, D | H, D | B, H, D |
|---|---|---|---|---|---|---|---|---|
| Prediction | 20 | 30 | 20 | 40 | 46 | 50 | 40 | 60 |

| Added by | B H D | B D H | H B D | H D B | D B H | D H B | Average $\phi$ |
|---|---|---|---|---|---|---|---|
| B | 10 | 10 | 26 | 20 | 10 | 20 | **16** |
| H | 16 | 10 | 0 | 0 | 10 | 0 | **6** |
| D | 14 | 20 | 14 | 20 | 20 | 20 | **18** |

In the order H B D, knowing H changes nothing (20 to 20), then B adds 26 (20 to 46), then D adds 14 (46 to 60). The averages add to $16 + 6 + 18 = 40 = 60 - 20$. This is **efficiency**: the shares add up to the full prediction minus the starting value. H does nothing alone, yet earns 6 because it matters together with B.

A real model needs a number for "only these facts are known". The usual choice: take rows from a **background** set, overwrite the known features with the example's values, and average the predictions. Call that $v(S)$. With $p$ features there are $2^p$ sets, here 512, and counting the orders in which exactly the set $S$ comes before feature $j$ gives, with $F$ the set of all features,

```math
\phi_j = \sum_{S \subseteq F \setminus \{j\}} \frac{|S|!\,(p - |S| - 1)!}{p!}\,\big(v(S \cup \{j\}) - v(S)\big).
```

```python
from math import factorial


def shapley(predict, x, background):
    p = len(x)
    known = ((np.arange(2**p)[:, None] >> np.arange(p)) & 1).astype(bool)   # one row per set
    rows = np.where(known[:, None, :], x, background[None, :, :])
    v = predict(rows.reshape(-1, p)).reshape(2**p, -1).mean(axis=1)
    size, phi = known.sum(axis=1), np.zeros(p)
    for j in range(p):
        without = np.flatnonzero(~known[:, j])
        weight = np.array([factorial(k) * factorial(p - k - 1) for k in size[without]]) / factorial(p)
        phi[j] = weight @ (v[without + 2**j] - v[without])      # adding j moves 2**j rows down
    return phi, v[0]


background = X[np.random.default_rng(0).choice(len(X), 100, replace=False)]
phi, base = shapley(lambda Z: model.predict_proba(Z)[:, 1], x, background)
for j in np.argsort(-np.abs(phi))[:5]:
    print(f"{FEATURES[j]:12s} {phi[j]:+.3f}")
print(f"average prediction {base:.3f} + all shares {phi.sum():.3f} = {base + phi.sum():.3f}")
```

```text
loan_days    +0.170
trade        +0.134
travel_min   +0.114
distance_km  +0.084
past_late    -0.072
average prediction 0.327 + all shares 0.392 = 0.719
```

The loan explained here is the one from section 6. Compared with a typical loan, the short loan, home use and distance raise this prediction, and a clean history lowers it. Averaging $`|\phi_j|`$ over many examples gives a global ranking.

For a **linear** model there is a shortcut on the log-odds scale, $`\phi_j = w_j (x_j - \bar x_j)`$, with $w_j$ in original units and $\bar x_j$ the background mean (exercise 8 checks it). The optional `shap` package (`pip install shap`) has faster methods: TreeSHAP handles tree models without visiting all $2^p$ sets, and other explainers sample sets for any model. With version 0.51, `shap.TreeExplainer(model, data=background, feature_perturbation="interventional")` agreed with our function on the log-odds scale to within $10^{-8}$.

Filling unknown features from the background, ignoring how features go together, is called **interventional**. The **conditional** alternative averages only over rows that resemble the known values. Take two identical copies of a feature, of which the model reads only one: the interventional method gives the unused copy zero, the conditional one splits the credit equally. The first describes the function, the second what the information is worth. `shap` also has a tree-based conditional estimate (`tree_path_dependent`), which gives different numbers, so say which you used.

**Check yourself:** (1) Two features always add the same amount to every set. What are their shares? (2) You change the background to trade loans only. What changes?

<details><summary>Answers</summary>

(1) Equal. (2) The comparison point, so the base value and the shares change. The model does not.
</details>

## What explanations cannot do

- **They are not causal.** A large share for distance does not mean that moving closer would make a member punctual.
- **They can be manipulated.** A model can be built to behave one way on real rows and another on the artificial rows that LIME and SHAP create, hiding what it uses.
- **They can be misread.** A share depends on the background, the output scale and the handling of correlated features.
- **A plausible story is no proof.** People can explain almost any ranking. Test the story: remove the feature, fix the data, or run an experiment.

A **counterfactual explanation** states the smallest change that would alter the decision. For the loan above, keeping everything else and lengthening it from 2 days to 5 moves the prediction from 0.72 to below the 0.5 line, while 3 and 4 days are not enough. That tells the member what would change the model's answer, not that a longer loan would make them punctual.

Write a short **model report** when you hand a model over: what it predicts and for whom; the data and its known faults; scores with intervals, overall and by slice; the main features and how you checked them; uses it is not meant for; who to tell when it is wrong.

## Mini-project: debug a colleague's model

A colleague adds `reminder_calls` and reports a far better model. An importance check shows why: that one feature carries it. Reminder calls happen **after** a loan is overdue, so at booking time the count is always 0, which is [leakage](../knn-and-model-evaluation/README.md#6-data-leakage). Remove it, then act on section 2: correct the training labels that the notes show to be wrong, and add the tile area per day, which the desk records at booking. Judge every version once on **fresh** loans, shaped as they look at booking time, after the desk has started recording drop-box times correctly.

```python
leaky_features = FEATURES + ["reminder_calls"]
leaky = make_model().fit(loans[leaky_features], y)
drops = permutation_importance(leaky, val[leaky_features], y_val, scoring="roc_auc", random_state=0)
top = {leaky_features[i]: round(float(drops.importances_mean[i]), 3) for i in np.argsort(-drops.importances_mean)[:3]}
print(f"validation AUC {roc_auc_score(y_val, leaky.predict_proba(val[leaky_features])[:, 1]):.3f}", top)

area = {"m2_per_day": lambda t: t["tile_m2"] / t["loan_days"]}
fresh = make_loans(5000, seed=3, sunday_bug=False).assign(reminder_calls=0, **area)
clean = loans.assign(late=np.where(loans["note"].str.contains("drop box"), 0, y))
mistakes = {}
for name, data, features in [("with reminder_calls", loans, leaky_features), ("first model", loans, FEATURES),
                             ("+ clean labels", clean, FEATURES), ("+ tile area", loans, FEATURES + ["m2_per_day"]),
                             ("both fixes", clean, FEATURES + ["m2_per_day"])]:
    fitted = make_model().fit(data.assign(**area)[features], data["late"])
    prob = fitted.predict_proba(fresh[features])[:, 1]
    mistakes[name] = (prob >= 0.5) != fresh["late"].to_numpy()
    print(f"{name:20s} error {mistakes[name].mean():.3f}  AUC {roc_auc_score(fresh['late'], prob):.3f}"
          f"  tile error {mistakes[name][fresh['tile_cutter'] == 1].mean():.3f}")

gain = mistakes["first model"].astype(float) - mistakes["both fixes"]
boot = [gain[rng.integers(0, len(gain), len(gain))].mean() for _ in range(2000)]
print(f"both fixes remove {gain.mean():.3f} errors per loan, 95% interval "
      f"{np.quantile(boot, 0.025):.3f} to {np.quantile(boot, 0.975):.3f}")
```

```text
validation AUC 0.938 {'reminder_calls': 0.283, 'tile_cutter': 0.02, 'travel_min': 0.012}
with reminder_calls  error 0.206  AUC 0.843  tile error 0.438
first model          error 0.170  AUC 0.859  tile error 0.318
+ clean labels       error 0.165  AUC 0.862  tile error 0.308
+ tile area          error 0.135  AUC 0.890  tile error 0.134
both fixes           error 0.130  AUC 0.892  tile error 0.132
both fixes remove 0.040 errors per loan, 95% interval 0.032 to 0.048
```

On loans as they look at booking time the leaky model never sees a call, and it does worse than the same model without the column. The first model scores better here than on validation data, mostly because the fresh labels have no logging mistakes. The tile area gives most of the gain, mainly on tile loans. Cleaning the labels adds less, and the notes used for it must not become a model input. The interval comes from the [paired bootstrap](../../math/probability-and-statistics/hypothesis-testing-and-confidence-intervals/README.md#10-testing-by-simulation). Before release you would repeat the district comparison of section 3.

## Common mistakes

- **Reporting slices without counts.** A 40% error rate on 10 rows says little.
- **Reading importance as cause**, or computing it on training data.
- **Deleting a sensitive column and calling the model fair.**

## Why this matters for AI/ML

A surprising feature at the top of an importance ranking is a cheap alarm for leakage, and image and text models can learn similar shortcuts, such as a watermark that appears on one class. Error analysis turns "make the model better" into a ranked list: collect more of a slice, fix a logging step, add a column, or accept that some cases cannot be predicted. The same loop applies to large language models, where the errors are read as text.

## Summary

Read the wrong predictions and count their causes before changing the model. Score slices with counts and intervals, and compare error rates across groups, knowing that proxies keep the information a dropped column held. Permutation importance, partial dependence, local linear fits and Shapley values each answer a different question about the model, each with assumptions about how features can change independently. None of them shows cause.

## Further reading

Free books, papers and documentation are listed in [resources.md](resources.md).

## Practice

- [Notebook](notebook.ipynb): the same tools on an invented window-cleaning business, where the target is a number.

  | Lesson section | Notebook section |
  |---|---|
  | 1 to 3. Baselines, errors, slices | 1. Model and baseline, 2. Large misses, 3. Slices |
  | 4 to 7. Importance, curves, local fits, Shapley | 4. Permutation importance, 5. PD and ICE, 6. A local linear fit, 7. Shapley values |

- [Exercises](exercises/problems.md) with [solutions](exercises/solutions.md), ten problems, and the [assignment](assignment.md): audit a tailoring workshop's model, find three planted problems and pass a checker.

---

[← Previous: Support Vector Machines](../support-vector-machines/README.md) | [Next: Decision Trees →](../decision-trees/README.md)
