# Random Forests and Bagging

**Course:** [Machine Learning](../README.md) · **Hands-on:** [notebook.ipynb](notebook.ipynb) · **Practice:** [exercises](exercises/problems.md), [assignment](assignment.md)

A chocolate maker wants to know which bars will turn streaky (the trade calls it bloom) before they are wrapped. A decision tree trained on past bars gives an answer, but train it on a slightly different pile of bars and it can give another. A random forest grows hundreds of different trees and averages them. You can derive why that helps with a few lines of probability.

## Learning goals

By the end of this topic you can:

- compute when a majority of voters beats one voter, and say why correlation limits the gain;
- derive the variance of an average of correlated predictions and say what more trees can and cannot do;
- build bagged trees from scratch and estimate their error from the rows each tree never saw;
- explain why random feature subsets help, tune a forest, and recognize what it cannot do;
- compare ensembles with simpler models fairly.

## Prerequisites

- [Decision Trees](../decision-trees/README.md). In short: a tree asks nested yes-or-no questions about the features, it is grown greedily (best question now, never revisited), and a deep tree has low bias and high variance.
- [Bias and variance](../knn-and-model-evaluation/README.md#7-bias-and-variance), [cross-validation](../knn-and-model-evaluation/README.md#5-cross-validation), [variance and correlation](../../math/probability-and-statistics/expectation-variance-and-covariance/README.md#6-covariance-and-correlation) and the [bootstrap](../../math/probability-and-statistics/hypothesis-testing-and-confidence-intervals/README.md#10-testing-by-simulation).

## Outline

[Voters and variance](#1-many-noisy-guesses-averaged), [bagging](#2-bagging-bootstrap-and-average), [out-of-bag error](#3-out-of-bag-error), [random features](#4-random-forests-random-features-at-every-split), [tuning](#5-what-to-tune), [using a forest](#6-using-a-forest), [other ensembles](#7-bagging-voting-and-stacking), then a [mini-project](#mini-project-five-models-three-tasks).

> **Concept ownership.** This topic teaches bagging, out-of-bag error, random feature subsets and variance reduction by averaging (see the [ownership map](../../docs/design-notes.md)).

| Left for later | Where |
|---|---|
| How one tree chooses splits, and pruning | [Decision trees](../decision-trees/README.md) |
| Boosting: trees built one after another to fix errors | [Gradient boosting](../gradient-boosting/README.md) |
| Permutation importance, partial dependence, SHAP | [Explainability and error analysis](../explainability-and-error-analysis/README.md) |
| Remedies for rare classes | [Imbalanced data](../imbalanced-data/README.md) |

## Key intuition

| Word | Meaning |
|---|---|
| bootstrap sample | $n$ rows drawn from the $n$ training rows with replacement |
| bagging | train one model per bootstrap sample, then average (short for bootstrap aggregating) |
| out-of-bag (OOB) rows | the rows a tree's bootstrap sample did not draw |
| random forest | bagged trees that see a random subset of features at each split |

An **ensemble** is several models whose predictions are combined. We write $n$ for the number of examples, $p$ for the number of features and $B$ for the number of trees. All data on this page is invented. Run the code blocks in order in one Python session.

### 1. Many noisy guesses, averaged

Five people taste a bar and each guesses whether it was tempered well. Suppose each is right with probability 0.7, **independently** of the others. The majority is right when at least 3 of the 5 are, and the number of correct voters is [binomial](../../math/probability-and-statistics/probability-distributions/README.md#2-bernoulli-categorical-and-binomial):

```math
\binom{5}{3}0.7^3\,0.3^2 + \binom{5}{4}0.7^4\,0.3 + 0.7^5 = 0.309 + 0.360 + 0.168 = 0.837.
```

So the five together are right more often than any one of them. Real voters are rarely independent, so also suppose that on half of the questions everyone copies one leader:

```python
from math import comb

import numpy as np


def majority(voters, p):
    return sum(comb(voters, k) * p**k * (1 - p)**(voters - k) for k in range(voters // 2 + 1, voters + 1))


for voters in [5, 25, 101]:
    copied = 0.5 * 0.7 + 0.5 * majority(voters, 0.7)
    print(f"{voters:3d} voters: p=0.7 {majority(voters, 0.7):.3f}   p=0.4 {majority(voters, 0.4):.3f}"
          f"   p=0.7, half copied {copied:.3f}")
```

```text
  5 voters: p=0.7 0.837   p=0.4 0.317   p=0.7, half copied 0.768
 25 voters: p=0.7 0.983   p=0.4 0.154   p=0.7, half copied 0.841
101 voters: p=0.7 1.000   p=0.4 0.021   p=0.7, half copied 0.850
```

The vote sharpens whatever the voters lean towards, so each has to be better than a coin. With copying, the accuracy stops near $0.5 \times 0.7 + 0.5 = 0.85$, however many vote. Models trained on the same data behave like this: they learn from the same rows and lean on the same strong features, so they tend to make the same mistakes.

For numeric predictions, the matching question is how much an average still varies. Let $P_1, \dots, P_B$ be the predictions of $B$ trees at one point, random over new training sets and new random choices while building. Give each the variance $\sigma^2$ and each pair the correlation $\rho$, so their covariance is $\rho\sigma^2$. You met the result under [averaging models](../../math/probability-and-statistics/expectation-variance-and-covariance/README.md#averaging-models); here it is in steps.

The variance of a sum adds $B$ variances and the $B(B-1)$ covariances of ordered pairs. The average divides the sum by $B$, so its variance divides by $B^2$:

```math
\mathrm{Var}(\bar P) = \frac{B\sigma^2 + B(B-1)\,\rho\sigma^2}{B^2} = \frac{\sigma^2}{B} + \frac{B-1}{B}\,\rho\sigma^2.
```

Write $\frac{B-1}{B}$ as $1 - \frac1B$ and collect terms:

```math
\mathrm{Var}(\bar P) = \rho\,\sigma^2 + \frac{(1-\rho)\,\sigma^2}{B}.
```

The second part shrinks to zero as $B$ grows. The first part stays. With $\rho = 0$ this is the [$\sigma^2/B$ of a sample mean](../../math/probability-and-statistics/expectation-variance-and-covariance/README.md#9-the-sample-mean-lln-and-clt). A simulation with $\sigma^2 = 4$ and $\rho = 0.3$ agrees. Each prediction is a part shared by all plus a part of its own:

```python
rng = np.random.default_rng(0)
sigma2, rho = 4.0, 0.3
for B in [1, 25, 100]:
    shared = rng.normal(0, np.sqrt(rho * sigma2), (50_000, 1))
    own = rng.normal(0, np.sqrt((1 - rho) * sigma2), (50_000, B))
    print(f"B {B:3d}: simulated {(shared + own).mean(axis=1).var():.3f}  formula {rho * sigma2 + (1 - rho) * sigma2 / B:.3f}")
```

```text
B   1: simulated 4.004  formula 4.000
B  25: simulated 1.327  formula 1.312
B 100: simulated 1.229  formula 1.228
```

![Variance of an average against the number of predictions on a log scale, for correlations 0.5, 0.1 and 0. The first two curves flatten onto dashed floors at 0.5 and 0.1, and the third keeps falling towards zero.](assets/variance-floor.png)

*Each curve flattens at its correlation.*

So going from 1 to 25 trees helps a lot, while going from 100 to 1000 removes less than $\sigma^2/100$. To get below the floor you must make the trees less correlated (section 4). Averaging leaves the expected prediction unchanged, so it reduces variance and leaves bias alone.

**Check yourself:** (1) Would 1000 copies of one model beat that model in a vote? (2) With $\sigma^2 = 10$ and $\rho = 0.2$, what is the variance for $B = 10$ and for very large $B$?

<details><summary>Answers</summary>

(1) No. They always agree, so the vote equals the single model. (2) $2 + 8/10 = 2.8$, and $2$.
</details>

### 2. Bagging: bootstrap and average

Averaging needs models that differ, but there is only one training set. **Bagging** draws a [bootstrap sample](../../math/probability-and-statistics/hypothesis-testing-and-confidence-intervals/README.md#10-testing-by-simulation) of $n$ rows with replacement, grows a tree on it, repeats this $B$ times and averages.

In one sample some rows appear twice or more and others not at all. One draw misses a given row with probability $1 - 1/n$, and the $n$ draws are independent, so the row is left out with probability $(1 - 1/n)^n$. With 5 rows that is $0.8^5 = 0.328$, with 100 rows $0.99^{100} = 0.366$, and as $n$ grows it approaches $e^{-1} \approx 0.368$. So a bootstrap sample holds about **63%** of the distinct rows.

To combine classifiers you can count votes or average probabilities, and the two can disagree. If three trees give the probability of bloom as 0.9, 0.4 and 0.4, the votes are yes, no, no, while the mean is 0.57, a yes. scikit-learn averages probabilities. Now bag trees by hand. The generator holds the rule that decides bloom, which the models have to find.

```python
import pandas as pd
from sklearn.tree import DecisionTreeClassifier


def make_bars(n, seed):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(dict(
        cool_c=rng.uniform(25, 31, n).round(1), stir_min=rng.uniform(2, 15, n).round(1),
        humidity=rng.uniform(30, 75, n).round(), mould_c=rng.uniform(17, 29, n).round(1),
        room_c=rng.uniform(16, 28, n).round(1), melt_c=rng.uniform(44, 52, n).round(1),
        cocoa_pct=rng.integers(55, 86, n), tray=rng.integers(1, 25, n)))
    score = (-3.2 + 2.6 * (X["cool_c"] > 29) + 2.2 * (X["stir_min"] < 5) + 0.06 * (X["humidity"] - 50)
             + 2.4 * ((X["room_c"] > 23) & (X["mould_c"] < 22)) + 0.3 * np.abs(X["mould_c"] - 23))
    p = 1 / (1 + np.exp(-1.6 * score))               # the true chance of bloom
    y = (rng.random(n) < p).astype(int)
    return X, y.to_numpy(), p.to_numpy()


X, y, _ = make_bars(1000, seed=1)
X_test, y_test, p_test = make_bars(4000, seed=2)


def bagged_probabilities(n_trees, **settings):
    """Train each tree on its own bootstrap sample; return an array of trees by test rows."""
    rng = np.random.default_rng(0)
    probs = []
    for i in range(n_trees):
        rows = rng.integers(0, len(X), len(X))       # n rows, with replacement
        tree = DecisionTreeClassifier(random_state=i, **settings).fit(X.iloc[rows], y[rows])
        probs.append(tree.predict_proba(X_test)[:, 1])
    return np.array(probs)


single = DecisionTreeClassifier(random_state=0).fit(X, y)
print(f"share of bars that bloom {y.mean():.2f}, one tree: test accuracy {single.score(X_test, y_test):.3f}")
for leaf in [1, 20]:
    probs = bagged_probabilities(100, min_samples_leaf=leaf)
    vote, average = (probs > 0.5).mean(axis=0) > 0.5, probs.mean(axis=0) > 0.5
    print(f"100 trees, leaf {leaf:2d}: vote {np.mean(vote == y_test):.3f}, mean probability "
          f"{np.mean(average == y_test):.3f}, they differ on {np.sum(vote != average)} bars")
```

```text
share of bars that bloom 0.40, one tree: test accuracy 0.773
100 trees, leaf  1: vote 0.830, mean probability 0.830, they differ on 0 bars
100 trees, leaf 20: vote 0.838, mean probability 0.834, they differ on 59 bars
```

The bag beats the single tree by about six points. A fully grown tree has pure leaves, so its probabilities are 0 or 1 and the two rules coincide. With larger leaves they differ. `BaggingClassifier` in scikit-learn does this job for any model (its default is only 10 trees).

**What bagging does to bias and variance.** On invented data we know the noise-free answer, so we can measure both. Draw 60 training sets, fit one tree and 50 bagged trees to each, and look at the predictions at 300 fixed points. (`RandomForestRegressor` with `max_features=1.0` is plain bagging of trees.)

```python
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor


def truth(Z):
    """Noise-free target: one strong feature, five modest ones, two that do nothing."""
    return 14 * (Z[:, 0] > 0.5) + 6 * Z[:, 1:6].sum(axis=1)


def training_set(rng, n=300):
    Z = rng.random((n, 8))
    return Z, truth(Z) + rng.normal(0, 4, n)


Z_query = np.random.default_rng(99).random((300, 8))     # fixed points where we predict


def fit_on_many(make_model):
    """Fit one model on each of 60 separate training sets."""
    rng = np.random.default_rng(0)
    return [make_model(s).fit(*training_set(rng)) for s in range(60)]


def bias_and_variance(preds):
    bias2 = np.mean((preds.mean(axis=0) - truth(Z_query)) ** 2)
    return bias2, preds.var(axis=0).mean()


trees = fit_on_many(lambda s: DecisionTreeRegressor(random_state=s))
bags = fit_on_many(lambda s: RandomForestRegressor(50, max_features=1.0, random_state=s))
for name, models in [("one tree", trees), ("bagged", bags)]:
    bias2, var = bias_and_variance(np.array([m.predict(Z_query) for m in models]))
    print(f"{name:8s}  bias^2 {bias2:5.2f}  variance {var:5.2f}  sum {bias2 + var:5.2f}")
```

```text
one tree  bias^2  1.49  variance 23.22  sum 24.71
bagged    bias^2  1.64  variance  3.21  sum  4.85
```

Variance falls about seven times and bias barely moves. The expected squared error on new data is this sum plus the noise variance (16 here), so it drops from about 41 to 21.

**Check yourself:** (1) How many distinct rows do you expect in a bootstrap sample of 5000? (2) Which gains more from bagging, a fully grown tree or a tree with two leaves?

<details><summary>Answers</summary>

(1) About $0.632 \times 5000 = 3160$. (2) The fully grown one, which has high variance to remove. A two-leaf tree mostly has bias.
</details>

### 3. Out-of-bag error

Each tree skipped about 37% of the rows, so those rows are new to it. To score a training row, average only the trees that did not draw it. These **out-of-bag** predictions give an error estimate without a validation set. Here are four trees on five rows, numbered 0 to 4:

| Row | True label | Trees that never drew it | Their predictions | OOB prediction | Right? |
|---|---|---|---|---|---|
| 0 | 1 | B, D | 1, 1 | 1 | yes |
| 1 | 0 | A | 0 | 0 | yes |
| 2 | 1 | C | 0 | 0 | no |
| 3 | 0 | B | 0 | 0 | yes |
| 4 | 1 | A | 1 | 1 | yes |

The OOB accuracy is $4/5 = 0.8$. Most rows have a single voter here, which is why a real forest needs many trees. Set `oob_score=True` to get the figure; `estimators_samples_` (scikit-learn 1.4 or newer) lets you rebuild it:

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

forest = RandomForestClassifier(n_estimators=200, oob_score=True, random_state=0).fit(X, y)

total, count = np.zeros(len(X)), np.zeros(len(X))
for tree, rows in zip(forest.estimators_, forest.estimators_samples_):
    out = np.setdiff1d(np.arange(len(X)), rows)          # rows this tree never saw
    total[out] += tree.predict_proba(X.to_numpy()[out])[:, 1]
    count[out] += 1

by_tree = [t.predict_proba(X_test.to_numpy()) for t in forest.estimators_]
print("forest = average of its trees:", np.allclose(np.mean(by_tree, axis=0), forest.predict_proba(X_test)))
print(f"OOB accuracy: by hand {np.mean((total / count > 0.5) == y):.3f}, oob_score_ {forest.oob_score_:.3f}")
print(f"5-fold cross-validation  {cross_val_score(forest, X, y, cv=5).mean():.3f}")
print(f"4000 new bars            {forest.score(X_test, y_test):.3f}")
```

```text
forest = average of its trees: True
OOB accuracy: by hand 0.827, oob_score_ 0.827
5-fold cross-validation  0.832
4000 new bars            0.828
```

OOB and [cross-validation](../knn-and-model-evaluation/README.md#5-cross-validation) agree with the new bars, and OOB needs one fit where 5-fold needs five. With very few trees it breaks down: with 5 trees, about $0.632^5 = 0.10$ of the rows are in every sample. They get an all-zero prediction, which counts as class 0, and scikit-learn warns.

OOB also misleads when rows are not independent. Suppose bars come in **batches** that share their room and humidity readings and an effect nobody records:

```python
from sklearn.model_selection import GroupKFold


def make_batches(n_batches, seed, per_batch=10):
    rng = np.random.default_rng(seed)
    batch = np.repeat(np.arange(n_batches), per_batch)
    humidity, room_c = (rng.uniform(lo, hi, n_batches)[batch] for lo, hi in [(30, 75), (16, 28)])   # per batch
    luck = rng.normal(0, 1.5, n_batches)[batch]               # unrecorded, e.g. the beans
    stir = rng.uniform(2, 15, len(batch))                     # differs bar by bar
    score = 0.08 * (humidity - 52) + 0.25 * (room_c - 22) - 0.2 * (stir - 8) + 1.6 * luck
    y = (rng.random(len(batch)) < 1 / (1 + np.exp(-score))).astype(int)
    return np.column_stack([humidity, room_c, stir]), y, batch


Xg, yg, batch = make_batches(100, seed=3)
Xg_new, yg_new, _ = make_batches(1000, seed=4)
grouped = RandomForestClassifier(n_estimators=200, oob_score=True, random_state=0).fit(Xg, yg)
by_batch = cross_val_score(grouped, Xg, yg, cv=GroupKFold(5), groups=batch).mean()

print(f"OOB accuracy              {grouped.oob_score_:.3f}")
print(f"whole batches held out    {by_batch:.3f}")
print(f"1000 new batches          {grouped.score(Xg_new, yg_new):.3f}")
```

```text
OOB accuracy              0.717
whole batches held out    0.584
1000 new batches          0.609
```

A row left out of a sample usually has batch-mates inside it, and their humidity and room readings identify the batch. OOB measures "another bar from a batch I know", while the maker needs "a bar from a new batch". Hold out whole groups. Two other traps: with rows ordered in time, OOB lets trees learn from the future (use a time-ordered split), and picking the best of many settings by OOB makes the winning score [optimistic](../regularization-and-hyperparameter-tuning/README.md#10-how-good-is-the-tuned-model-really). OOB needs `bootstrap=True`. For regressors `oob_score_` is $R^2$.

**Check yourself:** (1) In the table, what is the OOB accuracy if tree C answers 1 for row 2? (2) You have 20 measurements from each of 50 patients. How do you estimate the error on new patients?

<details><summary>Answers</summary>

(1) 5/5. (2) Cross-validate with `GroupKFold`, using the patient as the group. OOB would be too optimistic.
</details>

### 4. Random forests: random features at every split

Bagged trees still resemble each other: if one feature is much stronger than the rest, nearly every tree asks about it first. A **random forest** adds one change. At **each split** it draws a fresh random subset of $m$ features and picks the best split among those only. With $p = 8$ and $m = 4$, the strong feature is missing from a given split half of the time, so trees explore other routes. Because the draw is per split, any one tree can still use every feature.

`max_features` sets $m$: `"sqrt"` means $\sqrt{p}$ rounded down, a float such as `0.5` is a share of $p$, an integer is a count, and `None` means all. Note that `1.0` is all features while `1` is one. The defaults differ by task: `"sqrt"` in `RandomForestClassifier` and `ExtraTreesClassifier`, but `1.0` (all features) in the two regressors, so a default `RandomForestRegressor` is plain bagging.

Do fewer features lower $\rho$? Turn the formula of section 1 around: the variances of the forest and of one tree give $\rho$.

```python
print("max_features  tree var    rho  forest var  bias^2  sum")
for mf in [1.0, 0.5, "sqrt", 1]:
    forests = fit_on_many(lambda s: RandomForestRegressor(50, max_features=mf, random_state=s))
    preds = np.array([[t.predict(Z_query) for t in f.estimators_] for f in forests])  # sets x trees x points
    tree_var = preds.var(axis=(0, 1)).mean()                                          # sigma^2
    bias2, forest_var = bias_and_variance(preds.mean(axis=1))
    rho = (forest_var / tree_var - 1 / 50) / (1 - 1 / 50)
    print(f"{mf!s:12s}  {tree_var:8.1f}  {rho:.3f}  {forest_var:10.2f}  {bias2:6.2f}  {forest_var + bias2:5.2f}")
```

```text
max_features  tree var    rho  forest var  bias^2  sum
1.0               25.2  0.109        3.21    1.64   4.85
0.5               29.3  0.065        2.46    2.15   4.61
sqrt              42.4  0.032        2.19    4.42   6.60
1                 57.2  0.022        2.36   10.94  13.31
```

Fewer features make each tree worse (more variance) and less like the others (lower $\rho$). The forest gains while the second effect wins, and pays in bias, because a split often has to use a weak feature. Here half the features is slightly better than bagging, and `"sqrt"` (2 of 8) is worse. The best value depends on the data, so tune it.

**Check yourself:** (1) Why draw features at each split instead of once per tree? (2) With $p = 100$, how many features does a classifier forest consider per split by default?

<details><summary>Answers</summary>

(1) A tree never shown a strong feature would be poor everywhere. Drawn per split, it can still use it lower down. (2) 10.
</details>

### 5. What to tune

Three settings matter most: `n_estimators` (default 100), `max_features` (try `"sqrt"`, `0.3`, `0.5`, `1.0`) and `min_samples_leaf` (default 1, larger for noisy targets). `n_estimators` is a budget choice. More trees do not by themselves cause overfitting: the forest settles towards a limit and the test error levels off, with small wiggles. That limit can still fit noise if each tree does. To see it, mislabel 15% of the training bars:

```python
flip = np.random.default_rng(5).random(len(y)) < 0.15    # an inspector mislabels some bars
y_noisy = np.where(flip, 1 - y, y)

print("leaf  trees  train (noisy labels)   test   nodes")
for leaf in [1, 20]:
    model = RandomForestClassifier(min_samples_leaf=leaf, warm_start=True, random_state=0)
    for n_trees in [1, 100, 400]:
        model.set_params(n_estimators=n_trees).fit(X, y_noisy)    # adds trees to the old ones
        nodes = sum(t.tree_.node_count for t in model.estimators_)
        print(f"{leaf:4d}  {n_trees:5d}  {model.score(X, y_noisy):20.3f}  {model.score(X_test, y_test):.3f}  {nodes:6d}")
```

```text
leaf  trees  train (noisy labels)   test   nodes
   1      1                 0.861  0.648     379
   1    100                 1.000  0.794   38170
   1    400                 1.000  0.799  153578
  20      1                 0.704  0.710      49
  20    100                 0.796  0.817    4736
  20    400                 0.797  0.825   18926
```

![Test accuracy against the number of trees on a log scale. Both curves rise steeply, then flatten. The curve for leaf size 20 stays above the curve for leaf size 1, with a gap of about three points at 400 trees.](assets/more-trees.png)

*More trees help and then stop helping.*

With leaves of one bar the forest reproduces every wrong label and ends near 0.80; with `min_samples_leaf=20` it ends near 0.825, with far fewer nodes, so it is also smaller and faster. Pick a number of trees where the curve is flat (a few hundred is common), then tune `max_features` and the leaf size with a [search](../regularization-and-hyperparameter-tuning/README.md#9-grid-search-and-random-search), or with OOB when rows are independent.

**Extremely randomized trees** (`ExtraTreesClassifier`, `ExtraTreesRegressor`) push randomness further. A forest searches for the best threshold on each candidate feature; extra trees draw one random threshold per candidate and keep the best of those. By default they also skip the bootstrap (`bootstrap=False`, so no OOB unless you turn it on). The trees become less alike at the price of a little more bias. Try them as one more candidate.

**Check yourself:** (1) Accuracy is 0.831 with 500 trees and 0.829 with 1000. Has the forest started to overfit? (2) Which setting would you raise first for very noisy labels?

<details><summary>Answers</summary>

(1) No, a change that small comes from which trees happened to be drawn. (2) `min_samples_leaf`.
</details>

### 6. Using a forest

**No extrapolation.** In regression each leaf predicts the mean target of its training rows, and the forest averages leaf values. Every prediction is an average of training targets, so it can never leave their range. Take the minutes a bar needs to set, recorded at room temperatures from 16 to 24 degrees. The true time is 15, 22.5, 30 and 39 minutes at 18, 23, 28 and 34 degrees:

```python
from sklearn.linear_model import LinearRegression

rng = np.random.default_rng(7)
room = rng.uniform(16, 24, 200).reshape(-1, 1)                        # degrees Celsius
minutes = 12 + 1.5 * (room[:, 0] - 16) + rng.normal(0, 1, 200)       # time to set

forest_reg = RandomForestRegressor(200, min_samples_leaf=5, random_state=0).fit(room, minutes)
line = LinearRegression().fit(room, minutes)
new = np.array([[18.0], [23.0], [28.0], [34.0]])
print("forest:", forest_reg.predict(new).round(1))
print("line:  ", line.predict(new).round(1))
print("largest training target:", minutes.max().round(1))
```

```text
forest: [15.4 22.6 23.3 23.3]
line:   [14.9 22.4 29.9 39. ]
largest training target: 25.0
```

![Training points rise in a straight band between 16 and 24 degrees. The forest follows them in small steps and is flat outside that range, while the straight line keeps rising.](assets/extrapolation.png)

*Outside the shaded range the forest repeats its edge value. The line is right here only because the true relation stays straight.*

**Probabilities.** `predict_proba` averages the trees' probabilities. Averaging tends to pull the result away from 0 and 1, because a few dissenting trees are enough to do that. A forest can rank cases well and still say 0.8 where the true chance is about 0.9. If you need the numbers, check a [calibration curve](../logistic-regression-and-naive-bayes/README.md#9-two-ways-to-model-and-whether-to-believe-them) on held-out data and correct with `CalibratedClassifierCV`. The notebook measures it.

**Missing values, categories, rare classes.** Forests in current scikit-learn accept `NaN` in numeric features (random forests since version 1.4, extra trees since 1.6). A random forest learns at each split which side the gaps go to; extra trees pick that side at random. Text categories still have to be [encoded](../data-cleaning/README.md#8-encoding-categories). For rare classes, `class_weight="balanced"` or `"balanced_subsample"` gives them more weight ([class weights](../imbalanced-data/README.md#5-class-weights-and-random-resampling)).

**Feature importance.** `feature_importances_` adds up how much each feature's splits reduced impurity on the **training** data, which favours features with many distinct values. **Permutation importance** shuffles one column of held-out data and records how much the score drops. Add a column of pure noise:

```python
from sklearn.inspection import permutation_importance

A = X.assign(noise=np.random.default_rng(11).random(len(X)))
B = X_test.assign(noise=np.random.default_rng(12).random(len(X_test)))
deep = RandomForestClassifier(200, random_state=0).fit(A, y)
perm = permutation_importance(deep, B, y_test, n_repeats=5, random_state=0).importances_mean
for name in ["cool_c", "tray", "noise"]:
    j = list(A.columns).index(name)
    print(f"{name:6s}  impurity {deep.feature_importances_[j]:.3f}  permutation {perm[j]:.3f}")
```

```text
cool_c  impurity 0.261  permutation 0.175
tray    impurity 0.052  permutation -0.001
noise   impurity 0.064  permutation 0.001
```

`tray` and `noise` play no part in the rule, yet by impurity the random numbers, all different, score above the 24 tray positions. Permutation importance puts both near zero. More is in [explainability and error analysis](../explainability-and-error-analysis/README.md).

**Cost and choice.** Trees are independent, so `n_jobs` trains and predicts in parallel. Memory and prediction time grow with the number of nodes. A forest is a sensible first model for table data: no scaling, few settings that matter, fair results with the defaults. Prefer a linear model when effects are close to straight lines, when you must extrapolate, or when the model has to be small and readable. A tuned [gradient boosting](../gradient-boosting/README.md) model is often somewhat more accurate than a forest and takes more care to set up.

**Check yourself:** (1) Training targets lie between 10 and 50. Can a regression forest predict 55? (2) Which importance would you look at before you stop collecting a sensor?

<details><summary>Answers</summary>

(1) No. It only averages training targets. (2) Permutation importance on held-out data, then retrain without the sensor to confirm, since correlated features can hide each other.
</details>

### 7. Bagging, voting and stacking

Bagging is not tied to trees. It helps models with high variance and does little for stable ones such as logistic regression. You can also combine **different** kinds of model. **Voting** averages their predictions (`voting="soft"` averages probabilities, `"hard"` counts votes). **Stacking** trains a second model to combine them. That combiner must learn from **out-of-fold** predictions, made for rows each member did not train on: on its own training rows a forest looks almost perfect, and the combiner would trust it blindly.

```python
from sklearn.ensemble import StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

linear = make_pipeline(StandardScaler(), LogisticRegression())
knn = make_pipeline(StandardScaler(), KNeighborsClassifier(15))
members = [("forest", RandomForestClassifier(200, random_state=0)), ("knn", knn), ("linear", linear)]

Z_train = np.column_stack([cross_val_predict(m, X, y, cv=5, method="predict_proba")[:, 1]
                           for _, m in members])                  # out-of-fold, by hand
judge = LogisticRegression().fit(Z_train, y)
stack = StackingClassifier(members, final_estimator=LogisticRegression(), cv=5).fit(X, y)    # same idea
vote = VotingClassifier(members, voting="soft").fit(X, y)
print("combiner weights:", judge.coef_[0].round(2))
print(f"stacking {stack.score(X_test, y_test):.3f}, soft voting {vote.score(X_test, y_test):.3f},"
      f" knn {knn.fit(X, y).score(X_test, y_test):.3f}, logistic {linear.fit(X, y).score(X_test, y_test):.3f}")
```

```text
combiner weights: [5.57 0.86 0.66]
stacking 0.830, soft voting 0.809, knn 0.766, logistic 0.759
```

Stacking gives the forest most of the weight and ends about level with the forest of section 3. Equal-weight voting drags it down with two weaker members. Combining pays off when members are about equally good and make different mistakes.

**Check yourself:** (1) Why does bagging barely change logistic regression? (2) What goes wrong if the combiner is trained on in-sample predictions?

<details><summary>Answers</summary>

(1) It has low variance: different bootstrap samples give almost the same weights. (2) It learns to trust whichever member memorizes best, which says nothing about new rows.
</details>

## Mini-project: five models, three tasks

A fair comparison gives every model the same data and the same tuning procedure, uses test data once, and repeats to show the spread. The tasks are the chocolate bars, one where every feature pushes the odds in a straight line, and one with 30 columns of which five matter, four of them only in pairs. Each is drawn five times. The block takes about a minute on two cores.

```python
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import GridSearchCV


def make_straight(n, seed):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, 10))
    return Z, (rng.random(n) < 1 / (1 + np.exp(-Z @ np.linspace(1.2, 0.2, 10)))).astype(int)


def make_crowded(n, seed):
    rng = np.random.default_rng(seed)
    Z = rng.random((n, 30))
    pairs = (Z[:, 0] - 0.5) * (Z[:, 1] - 0.5) + (Z[:, 2] - 0.5) * (Z[:, 3] - 0.5)
    return Z, (rng.random(n) < 1 / (1 + np.exp(-28 * pairs - 6 * (Z[:, 4] - 0.5)))).astype(int)


leaf = {"min_samples_leaf": [1, 10]}
both = leaf | {"max_features": ["sqrt", 0.5]}
candidates = {
    "logistic": (linear, {"logisticregression__C": [0.1, 1, 10]}),
    "tree": (DecisionTreeClassifier(random_state=0), {"min_samples_leaf": [1, 5, 10, 25, 50]}),
    "bagging": (RandomForestClassifier(100, max_features=None, random_state=0), leaf),
    "forest": (RandomForestClassifier(100, random_state=0), both),
    "extra trees": (ExtraTreesClassifier(100, random_state=0), both),
}
tasks = {"chocolate": lambda n, s: make_bars(n, s)[:2], "straight": make_straight, "crowded": make_crowded}

rows = []
for task, make in tasks.items():
    for seed in range(5):
        X_tr, y_tr = make(600, 100 + seed)
        X_te, y_te = make(3000, 200 + seed)
        for name, (model, grid) in candidates.items():
            search = GridSearchCV(model, grid, cv=3, n_jobs=2).fit(X_tr, y_tr)
            rows.append((task, name, search.score(X_te, y_te)))

results = pd.DataFrame(rows, columns=["task", "model", "accuracy"])
grouped_scores = results.groupby(["model", "task"], sort=False)["accuracy"]
print(grouped_scores.agg(lambda a: f"{a.mean():.3f} +/- {a.std():.3f}").unstack("task").to_string())
```

```text
task               chocolate         straight          crowded
model                                                         
logistic     0.749 +/- 0.011  0.803 +/- 0.006  0.633 +/- 0.011
tree         0.797 +/- 0.013  0.682 +/- 0.010  0.608 +/- 0.033
bagging      0.821 +/- 0.010  0.754 +/- 0.008  0.667 +/- 0.018
forest       0.821 +/- 0.006  0.763 +/- 0.005  0.670 +/- 0.008
extra trees  0.807 +/- 0.006  0.773 +/- 0.011  0.677 +/- 0.017
```

On the straight task logistic regression is well ahead, because its shape matches the truth, and trees have to imitate slopes with steps. On the chocolate bars, with thresholds and interactions, the three tree ensembles are far ahead of it. Every ensemble beats the single tree on every task. Bagging, forest and extra trees are within a few standard deviations of each other and their order changes from task to task, so none of them is the best in general.

## Common mistakes

- **Adding trees to fix underfitting.** More trees lower variance only. Change the features, `max_features` or the leaf size.
- **Trusting OOB on grouped or time-ordered rows.** Hold out groups, or later times.
- **Extrapolating with a forest.** Its predictions stay inside the range of the training targets.
- **Reading `feature_importances_` as truth.** It comes from training data and favours many-valued columns.
- **Treating `predict_proba` as calibrated.** Check it first.

## Why this matters for AI/ML

Much of the data in business and research comes as rows and columns of mixed kinds. Forests and boosted trees are strong there, and a forest is a quick way to learn how much signal a table holds before you invest in anything larger.

The formula $\rho\sigma^2 + (1-\rho)\sigma^2/B$ applies to any ensemble. Averaging several neural networks trained from different starting weights also lowers variance, and the gain is again limited by how alike their errors are. [Dropout](../../deep-learning/regularization/README.md) is often described as a cheap approximation to such an average.

## Summary

Averaging reduces variance down to a floor set by correlation, $\rho\sigma^2$. Bagging makes different trees from bootstrap samples, each holding about 63% of the distinct rows, and the other rows give the out-of-bag estimate. Random forests lower the correlation further by offering each split a random subset of features. Use enough trees, tune `max_features` and the leaf size, hold out groups or later times when rows are linked, and remember that a forest cannot extrapolate.

## Further reading

Free books and documentation pages are listed in [resources.md](resources.md).

## Practice

- [Notebook](notebook.ipynb): repeat the ideas on invented fish-farm data and change them.

  | Lesson section | Notebook section |
  |---|---|
  | 1 and 2. Voters, variance, bagging | 1. Voters and averages, 2. Bootstrap and bagging, 3. Bias and variance |
  | 3. Out-of-bag error | 4. Out-of-bag and grouped rows |
  | 4 and 5. Random features and tuning | 5. Random features, 6. Trees and leaf size |
  | 6. Using a forest | 7. Extrapolation, 8. Probabilities and importance |

- [Exercises](exercises/problems.md) (with [solutions](exercises/solutions.md)): ten problems, easy to harder.
- [Assignment](assignment.md): predict the length of lift service visits, and say honestly how wrong you will be on lifts you have never seen.

---

[← Previous: Decision Trees](../decision-trees/README.md) | [Next: Gradient Boosting →](../gradient-boosting/README.md)
