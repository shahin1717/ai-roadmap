# Decision Trees

**Course:** [Machine Learning](../README.md) · **Hands-on:** [notebook.ipynb](notebook.ipynb) · **Practice:** [exercises](exercises/problems.md), [assignment](assignment.md)

A sailing school decides each morning whether the afternoon lesson will run. An instructor might ask: is the wind above 18 knots? If not, is the water cold? A **decision tree** is a model made of such yes-or-no questions, and it learns from past records which questions to ask and in what order. A small one can be read aloud and followed with a finger.

## Learning goals

By the end of this topic you can:

- read a tree and compute what it predicts: a class, a probability or a number;
- compute Gini impurity, entropy and the gain of a split, and say why the error rate is a poor guide for growing;
- write a small tree from scratch that matches scikit-learn, and know where the two can differ;
- control overfitting with stopping rules and cost-complexity pruning;
- say what trees handle well, where they fail, and how to read one without overclaiming.

## Prerequisites

- [KNN and Model Evaluation](../knn-and-model-evaluation/README.md): [data splits](../knn-and-model-evaluation/README.md#4-training-validation-and-test-sets), [cross-validation](../knn-and-model-evaluation/README.md#5-cross-validation), [bias and variance](../knn-and-model-evaluation/README.md#7-bias-and-variance), [accuracy and recall](../knn-and-model-evaluation/README.md#8-the-confusion-matrix-precision-and-recall).
- [Validation curves](../regularization-and-hyperparameter-tuning/README.md#7-hyperparameters-and-the-validation-curve), [decision boundaries](../logistic-regression-and-naive-bayes/README.md#2-the-decision-boundary-and-the-weight-vector) and [squared error](../linear-regression/README.md#1-one-feature-a-line-and-its-cost).
- Logarithms, NumPy and scikit-learn's `fit` and `predict`. Python 3.10 or newer with NumPy, pandas, scikit-learn and Matplotlib.

## Outline

[Questions](#1-a-tree-is-a-set-of-nested-questions), [impurity and gain](#2-impurity-and-gain-choosing-a-question), [thresholds](#3-finding-the-best-threshold), [growing](#4-growing-the-whole-tree), [regression](#5-regression-trees), [overfitting and pruning](#6-overfitting-stop-early-or-prune), [strengths](#7-what-trees-handle-well), [weaknesses](#8-where-trees-struggle), then a [mini-project](#mini-project-a-readable-triage-rule) that also covers reading a tree and what it costs.

> [!NOTE]
> **Concept ownership.** This topic teaches splits, impurity (including entropy), growing and pruning. Related ideas are recapped and linked (see the [ownership map](../../docs/design-notes.md)).

| Left for later | Where |
|---|---|
| Averaging many trees to steady them | [Random forests and bagging](../random-forests-and-bagging/README.md) |
| Adding small trees one after another | [Gradient boosting](../gradient-boosting/README.md) |
| Permutation importance and SHAP | [Explainability and error analysis](../explainability-and-error-analysis/README.md) |

## Key intuition

| Word | Meaning |
|---|---|
| node, root | a point in the tree holding some training examples; the root holds all of them |
| split | a question such as `wind <= 18` that sends a node's examples to two child nodes |
| leaf | a node with no question; it gives the prediction |
| depth | the number of questions on the way to a node; a tree's depth is its longest path |
| impurity | a number for how mixed the targets in a node are |

All data here is invented. Run the code blocks in order in one Python session.

### 1. A tree is a set of nested questions

This tree summarizes 120 past sessions. Each box at the bottom counts how many of its sessions ran and how many were cancelled.

```mermaid
flowchart TD
  A{"wind <= 18 knots?"} -->|yes| B{"water <= 11 C?"}
  A -->|no| C["leaf: 3 ran, 28 cancelled"]
  B -->|yes| D["leaf: 9 ran, 16 cancelled"]
  B -->|no| E["leaf: 60 ran, 4 cancelled"]
```

To predict, start at the root and follow the answers until you reach a leaf. With 14 knots of wind and water at 9 C, the answers are yes, then yes, so you land in the leaf with 9 and 16. A leaf predicts from the training examples that reached it:

- a **class**: the most common one, here "cancelled" (on a tie, scikit-learn takes the class listed first in `classes_`);
- a **probability**: the share of each class, here $16/25 = 0.64$ for cancelled;
- a **number**, when the target is numeric: the average target in the leaf (section 5).

Every example reaches exactly one leaf. With two features, each split cuts the map of possible inputs with a straight line parallel to an axis, and each final rectangle gets one prediction.

**Check yourself:** (1) What does the tree predict for 25 knots and warm water, and with what probability? (2) Into how many regions does it cut the (wind, water) map?

<details><summary>Answers</summary>

(1) Cancelled, with probability $28/31 = 0.90$. The water temperature is never asked. (2) Three, one per leaf.
</details>

### 2. Impurity and gain: choosing a question

A good question produces children that are less mixed than their parent, so we need to measure "mixed". Let $p_k$ be the share of class $k$ in a node.

```math
\text{Gini} = 1 - \sum_k p_k^2, \qquad \text{entropy } H = -\sum_k p_k \log_2 p_k \quad (\text{with } 0 \log_2 0 = 0).
```

**Gini impurity** is the chance that two examples drawn at random from the node, putting the first one back, have different classes.

**Entropy** is an average surprise. An outcome with probability $p$ has surprise $-\log_2 p$ **bits**: a fair coin's heads is 1 bit, a one-in-four event is 2 bits. Weighting each class's surprise by its share gives $H$. It equals the [cross-entropy loss](../../math/probability-and-statistics/estimation-and-mle/README.md#cross-entropy-is-a-negative-log-likelihood) of a model that predicts the node's own shares, with base 2 instead of $e$.

For 30 sessions that ran and 10 cancelled, the shares are $0.75$ and $0.25$:

```math
\text{Gini} = 1 - 0.75^2 - 0.25^2 = 0.375, \qquad H = -0.75 \log_2 0.75 - 0.25 \log_2 0.25 = 0.311 + 0.5 = 0.811.
```

Counts of (40, 0), (36, 4), (30, 10) and (20, 20) give Gini 0, 0.180, 0.375 and 0.5, and entropy 0, 0.469, 0.811 and 1. A split sends $n$ examples into a left child with $n_L$ and a right child with $n_R$. Its **gain** is the drop in impurity $I$, with each child weighted by its size:

```math
\text{gain} = I(\text{parent}) - \frac{n_L}{n} I(\text{left}) - \frac{n_R}{n} I(\text{right}).
```

With entropy as $I$, the gain is called **information gain**. The weights stop a child with two examples from counting as much as one with two hundred.

Why not use the share of mistakes as $I$, since mistakes are what we care about? Take 40 sessions, 30 run and 10 cancelled, and ask "was it dry?". Dry days: 18 ran, 0 cancelled. Wet days: 12 ran, 10 cancelled.

| impurity | parent (30, 10) | weighted children, $\tfrac{18}{40} I(18,0) + \tfrac{22}{40} I(12,10)$ | gain |
|---|---|---|---|
| error rate | 0.250 | 0.250 | 0 |
| Gini | 0.375 | 0.273 | 0.102 |
| entropy | 0.811 | 0.547 | 0.265 |

The error rate sees no gain: before the split you get 10 sessions wrong by saying "ran", and after it you still say "ran" in both children and get the same 10 wrong. Yet the question found 18 sessions with no cancellations at all, a good place to build from.

![Left: entropy, Gini and error rate against the share of one class; the first two are curves and the error rate is a triangle. Right: between shares 0 and 0.45 the line joining the two children lies below the Gini curve but on top of the straight error-rate line.](assets/impurity.png)

*The children's weighted average (square) lies on the straight line between them. A curve sits above that line, so the parent (star) is higher; a straight stretch gives no gain.*

Gini and entropy curve downward, so any split that changes the class shares has a positive gain with them. They usually pick similar splits. scikit-learn's default is `criterion="gini"`; `"entropy"` (or `"log_loss"`, the same thing) uses entropy.

**Check yourself:** (1) What are the Gini and entropy of counts 12 and 4? (2) A split peels off one cancelled session out of 40 into a pure child. Why is the gain small?

<details><summary>Answers</summary>

(1) The shares are again 0.75 and 0.25, so 0.375 and 0.811. (2) That child gets weight $1/40$, and the other child is almost as mixed as the parent.
</details>

### 3. Finding the best threshold

For a numeric feature, only the order of the values matters. Every threshold between two neighbouring sorted values splits the training rows the same way, so one candidate per gap is enough, and scikit-learn puts it at the **midpoint**. Six sessions sorted by wind, with 1 meaning cancelled (the parent has Gini $0.5$):

| wind | 8 | 11 | 14 | 17 | 21 | 26 |
|---|---|---|---|---|---|---|
| cancelled | 0 | 0 | 1 | 0 | 1 | 1 |

| threshold | left (ran, cancelled) | right | weighted Gini | gain |
|---|---|---|---|---|
| 9.5 | 1, 0 | 2, 3 | 0.400 | 0.100 |
| 12.5 | 2, 0 | 1, 3 | 0.250 | 0.250 |
| 15.5 | 2, 1 | 1, 2 | 0.444 | 0.056 |
| 19 | 3, 1 | 0, 2 | 0.250 | 0.250 |
| 23.5 | 3, 2 | 0, 1 | 0.400 | 0.100 |

Two thresholds tie, and we keep the lower one, as scikit-learn does within one feature. Recounting both sides for every threshold is wasteful. One **cumulative sum** over the sorted labels gives all the left counts at once, and the right counts are the total minus the left. Each feature then needs one sort and one sweep.

```python
import numpy as np


def gini(counts):
    p = counts / np.sum(counts, axis=-1, keepdims=True)
    return 1 - np.sum(p**2, axis=-1)


def best_split(X, y, n_classes, min_leaf=1):
    """Return (feature, threshold) with the largest Gini gain, or None if no split is possible."""
    n = len(y)
    best_gain, best = -1.0, None
    for j in range(X.shape[1]):
        order = np.argsort(X[:, j])
        values = X[order, j]
        counts = np.cumsum(np.eye(n_classes)[y[order]], axis=0)        # class counts of the first 1, 2, ... rows
        left, right = counts[:-1], counts[-1] - counts[:-1]
        n_left = np.arange(1, n)
        gain = gini(counts[-1]) - (n_left * gini(left) + (n - n_left) * gini(right)) / n
        allowed = (values[1:] > values[:-1] + 1e-7) & (n_left >= min_leaf) & (n - n_left >= min_leaf)
        if not allowed.any():
            continue
        gain = np.where(allowed, gain.round(12), -1.0)                 # rounding keeps exact ties tied
        i = gain.argmax()                                              # the first of the best
        if gain[i] > best_gain:
            best_gain, best = gain[i], (j, float(values[i] / 2 + values[i + 1] / 2))
    return best


wind6 = np.array([[8.0], [11], [14], [17], [21], [26]])
print(best_split(wind6, np.array([0, 0, 1, 0, 1, 1]), 2))
```

```text
(0, 12.5)
```

**Check yourself:** (1) A feature takes the values 3, 5, 5, 9. How many thresholds are there to try? (2) You record wind in km/h instead of knots. Does the best split group the rows differently?

<details><summary>Answers</summary>

(1) Two, at 4 and 7. Equal values cannot be separated. (2) No. The order is the same; only the threshold is written in other units.
</details>

### 4. Growing the whole tree

Apply `best_split` to the root, then to each child, and so on. A function that calls itself like this is **recursive**. It stops, making a leaf, when the node is pure, the depth limit is reached or no allowed threshold exists. The result is a nest of dictionaries, each question holding its two smaller trees.

```python
def grow(X, y, n_classes, max_depth=None, min_leaf=1, depth=0):
    node = {"counts": np.bincount(y, minlength=n_classes)}
    if node["counts"].max() == len(y) or depth == max_depth:
        return node
    split = best_split(X, y, n_classes, min_leaf)
    if split is None:
        return node
    j, t = split
    low = X[:, j] <= t
    node.update(feature=j, threshold=t,
                left=grow(X[low], y[low], n_classes, max_depth, min_leaf, depth + 1),
                right=grow(X[~low], y[~low], n_classes, max_depth, min_leaf, depth + 1))
    return node


def predict_one(node, row):
    while "feature" in node:
        node = node["left"] if row[node["feature"]] <= node["threshold"] else node["right"]
    return node["counts"].argmax()
```

To copy scikit-learn exactly, you need its rules:

- A row goes left when its value is less than or equal to the threshold.
- It converts `X` to 32-bit floats first, and treats values at most 0.0000001 apart as equal.
- It splits an impure node even when the best gain is 0 (the default `min_impurity_decrease=0.0` allows it).
- It visits the features in a random order at every node and keeps the first best split it finds. When two features tie, `random_state` decides. Our code always takes the first column.

Now 600 sailing sessions, of which 400 train the model:

```python
from sklearn.tree import DecisionTreeClassifier


def make_sessions(n=600, seed=7):
    rng = np.random.default_rng(seed)
    wind = rng.uniform(2, 30, n).round(1)          # knots
    water = rng.uniform(6, 20, n).round(1)         # degrees Celsius
    rain = rng.uniform(0, 8, n).round(1)           # mm
    cancelled = (wind > 19) | ((wind > 12) & (water < 11))
    surprise = rng.random(n) < 0.08                # 8% go against the rule
    return np.column_stack([wind, water, rain]), (cancelled ^ surprise).astype(int)


X, y = make_sessions()
X_train, y_train, X_test, y_test = X[:400], y[:400], X[400:], y[400:]
A_train, A_test = X_train.astype(np.float32).astype(float), X_test.astype(np.float32).astype(float)   # what sklearn sees

for kwargs, ours in [({"min_samples_leaf": 5}, {"min_leaf": 5}), ({}, {})]:
    tree = grow(A_train, y_train, 2, **ours)
    mine = np.array([predict_one(tree, row) for row in A_test])
    differ = [int((DecisionTreeClassifier(random_state=s, **kwargs).fit(X_train, y_train).predict(X_test) != mine).sum())
              for s in range(8)]
    print(f"{str(kwargs):23s} test rows that differ, random_state 0 to 7: {differ}")
```

```text
{'min_samples_leaf': 5} test rows that differ, random_state 0 to 7: [0, 0, 0, 0, 0, 0, 0, 0]
{}                      test rows that differ, random_state 0 to 7: [0, 3, 1, 3, 3, 1, 3, 3]
```

With at least five rows per leaf, no tie changes a prediction here, and all 200 agree. A fully grown tree has many tiny nodes, where several questions separate the same two or three rows equally well. Those candidates agree on the training rows and disagree about some new ones. Even scikit-learn then depends on `random_state`, so fix it.

The method is also **greedy**: it takes the best question for the node in front of it and never goes back, because searching all possible trees is intractable for large data. So it can miss questions that only pay off in pairs. Water gets choppy when wind and tide run in opposite directions. Picture 20 sessions, 5 for each combination of wind eastward or westward and tide eastward or westward: the 10 with opposite directions are all choppy, the other 10 all smooth.

The root is half choppy. Splitting on wind gives two children that are each half choppy: gain 0. Tide gives gain 0 too. Yet after either split, the other one separates the classes perfectly. With measured speeds instead of east and west, the first question lands wherever noise favours it. The notebook does this with 400 random pairs: a problem that two levels of questions solve takes the greedy tree four.

**Check yourself:** (1) A node has 8 rows and `min_samples_leaf=5`. What happens? (2) What would the 20-session table give with the rule "split only if the gain is at least 0.01"?

<details><summary>Answers</summary>

(1) It stays a leaf, since two children would need at least 10 rows. (2) A single leaf, because both first splits gain nothing.
</details>

### 5. Regression trees

For a numeric target, a leaf predicts the **mean** of its targets, and impurity is the mean squared error around that mean. Everything else stays the same. Six runs in a training dinghy:

| wind (knots) | 4 | 6 | 8 | 10 | 12 | 14 |
|---|---|---|---|---|---|---|
| boat speed (knots) | 2.0 | 2.6 | 3.0 | 4.6 | 4.9 | 5.1 |

Unsplit, the prediction is the mean, 3.7, with mean squared error 1.467. The split `wind <= 9` predicts 2.53 on the left and 4.87 on the right, and the weighted error falls to 0.106, the best of the five thresholds. The figure shows trees fitted to 120 runs.

![Boat speed against wind. A depth-2 tree is four flat steps, a fully grown tree is a jagged step line through every point, and both stay flat beyond 20 knots while the straight line keeps climbing.](assets/regression.png)

*A tree predicts in flat steps. Past the last threshold it repeats the edge leaf forever.*

The depth-2 tree gives the same speed at 14, 20 and 30 knots. It cannot **extrapolate**: every prediction is an average of training targets, so none can leave their range. A [straight line](../linear-regression/README.md#1-one-feature-a-line-and-its-cost) does extrapolate; here it keeps climbing although the boat's speed levels off.

**Check yourself:** (1) Can this tree predict a speed above the fastest training run? (2) A leaf holds targets 2, 4 and 9. What are its prediction and impurity?

<details><summary>Answers</summary>

(1) No. (2) The mean, 5, and $(9 + 1 + 16)/3 = 8.67$.
</details>

### 6. Overfitting: stop early or prune

Keep splitting and every leaf becomes pure. The training error reaches zero, unless two rows have identical features and different targets, and the tree has then memorized the 8% of surprises too.

```python
from sklearn.model_selection import StratifiedKFold, cross_val_score

folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
for kwargs in [{"max_depth": 1}, {"max_depth": 4}, {"max_depth": 8}, {},
               {"min_samples_leaf": 25}, {"min_impurity_decrease": 0.01}]:
    model = DecisionTreeClassifier(random_state=0, **kwargs)
    cv_error = 1 - cross_val_score(model, X_train, y_train, cv=folds).mean()
    model.fit(X_train, y_train)
    print(f"{str(kwargs or 'no limit'):32s} leaves {model.get_n_leaves():2d}   "
          f"train error {1 - model.score(X_train, y_train):.3f}   CV error {cv_error:.3f}")
```

```text
{'max_depth': 1}                 leaves  2   train error 0.123   CV error 0.135
{'max_depth': 4}                 leaves 15   train error 0.047   CV error 0.088
{'max_depth': 8}                 leaves 35   train error 0.005   CV error 0.130
no limit                         leaves 40   train error 0.000   CV error 0.137
{'min_samples_leaf': 25}         leaves 12   train error 0.057   CV error 0.078
{'min_impurity_decrease': 0.01}  leaves  4   train error 0.057   CV error 0.078
```

![Training error falls to zero as max_depth grows. Cross-validation error is lowest at depth 4 and rises after it.](assets/depth.png)

*The usual [validation curve](../regularization-and-hyperparameter-tuning/README.md#7-hyperparameters-and-the-validation-curve): too shallow underfits (high bias), too deep overfits (high variance).*

| Stopping rule | What it does |
|---|---|
| `max_depth` | no node deeper than this is split |
| `min_samples_leaf` | a split must leave at least this many rows on both sides |
| `min_impurity_decrease` | a split needs this much gain, after multiplying by the node's share of all rows |
| `max_leaf_nodes` | grow the most useful splits first and stop at this many leaves |

These are hyperparameters, so choose them by cross-validation, never on the test set. A rule that stops early can also stop too early, as section 4 showed.

The other remedy is **pruning**: grow the full tree, then cut back the branches that do little. Let $R(T)$ be the impurity of a tree's leaves, each weighted by its share of the training rows. **Cost-complexity pruning** charges a price $\alpha$ per leaf:

```math
R_\alpha(T) = R(T) + \alpha \cdot (\text{number of leaves}).
```

For each question node, compare keeping the branch below it with replacing the branch by one leaf. The two cost the same when

```math
\alpha_{\text{eff}} = \frac{R(\text{node as a leaf}) - R(\text{branch})}{\text{leaves in the branch} - 1}.
```

The node with the smallest value is the **weakest link** and is cut first. Take a full tree on 20 sessions, with (ran, cancelled) counts. The root (12, 8) asks `wind <= 18`. Its calm child (11, 1) asks `rain <= 5` and has leaves (11, 0) and (0, 1). Its windy child (1, 7) asks `rain <= 1.5` and has leaves (0, 6) and (1, 1).

The windy node as a leaf has $R = (8/20) \times 0.219 = 0.0875$, and its two leaves give $(2/20) \times 0.5 = 0.05$, so $\alpha_{\text{eff}} = 0.0375$. The calm node has $R = (12/20) \times 0.153 = 0.0917$ and a pure branch, so $0.0917$. The root has $(0.48 - 0.05)/3 = 0.143$. The windy branch goes first. After each cut the values are recomputed: the calm branch goes next at 0.0917, and the root's own question last, at 0.301. `cost_complexity_pruning_path` returns this list, and `ccp_alpha` cuts every weakest link up to the value you give.

To choose `ccp_alpha`, take the path's values from the training set, try one value between each neighbouring pair, and keep the winner by cross-validation:

```python
from sklearn.model_selection import GridSearchCV

path = DecisionTreeClassifier(random_state=0).cost_complexity_pruning_path(X_train, y_train)
alphas = np.unique(path.ccp_alphas[:-1].clip(0))       # drop the last value, which leaves only the root
search = GridSearchCV(DecisionTreeClassifier(random_state=0),
                      {"ccp_alpha": np.sqrt(alphas[:-1] * alphas[1:])}, cv=folds)
search.fit(X_train, y_train)
print(f"ccp_alpha {search.best_params_['ccp_alpha']:.4f}, leaves {search.best_estimator_.get_n_leaves()}, "
      f"CV error {1 - search.best_score_:.3f}, test error {1 - search.score(X_test, y_test):.3f}")
```

```text
ccp_alpha 0.0157, leaves 4, CV error 0.078, test error 0.110
```

A full tree of 40 leaves shrinks to 4. The CV error belongs to the winner of several tries, so it is [a little optimistic](../regularization-and-hyperparameter-tuning/README.md#10-how-good-is-the-tuned-model-really); the test error is the honest number.

**Check yourself:** (1) Why is a 0% training error no achievement here? (2) How does pruning differ from `max_depth`?

<details><summary>Answers</summary>

(1) Any data without contradicting duplicates allows it, including pure noise. (2) `max_depth` cuts every path at the same length. Pruning removes whichever branches earn least, so the tree can stay deep where that pays.
</details>

### 7. What trees handle well

**No scaling.** A split only asks which side of a threshold a value falls on, so units do not matter, unlike for [KNN or penalized linear models](../feature-engineering-and-scaling/README.md#6-scaling-three-ways-and-who-needs-it). A strictly increasing change of a feature, such as a logarithm, keeps the order and so allows the same groups of training rows. The caveat is the midpoints: they are taken on whichever scale you use, so a **new** value that falls between two training values can end up on the other side.

**Interactions and mixed inputs.** A question inside a branch applies only there, so "cold water matters only in moderate wind" needs no extra feature. Measurements, counts, 0/1 flags and ordered grades can sit side by side.

**Missing values.** Since scikit-learn 1.3, `DecisionTreeClassifier` and `DecisionTreeRegressor` accept `NaN` with the default `splitter="best"`. Each threshold is tried with the missing rows sent left and sent right. If a feature had no gaps in training, a missing value at prediction time follows the child that received more training rows. Still ask [why values are missing](../data-cleaning/README.md#5-missing-values-hidden-ones-and-reasons).

**Rare classes.** `class_weight="balanced"` makes rows of a rare class count for more in impurities and leaf shares, so `predict_proba` no longer gives plain frequencies ([imbalanced data](../imbalanced-data/README.md)).

**Categories need encoding.** scikit-learn's decision trees (checked in version 1.9) have no special handling for categories. Take a building with blocks A to H, where every repair report from A, C, E and G is about the boiler and no other report is:

| encoding | what one split can do | full tree |
|---|---|---|
| [one-hot](../data-cleaning/README.md#8-encoding-categories) | separate **one** block from all the others | 4 splits in a chain, 5 leaves |
| numbers in alphabetical order | cut the list A to H into early and late | 7 splits, 8 leaves |
| share of boiler reports per block | cut low shares from high ones | 1 split, 2 leaves |

For two classes, ordering categories by the share of the positive class and cutting that order once gives the best possible split into two groups. It uses the target, so in real work compute it from training rows only, with cross-fitting, which [`TargetEncoder`](../data-cleaning/README.md#8-encoding-categories) does.

**Check yourself:** (1) Does standardizing the features change much in a tree's cross-validation score? (2) With one-hot columns, how many splits isolate two named categories out of fifty?

<details><summary>Answers</summary>

(1) No. At most ties and midpoint rounding change. (2) Two, one for each. The other 48 stay together.
</details>

### 8. Where trees struggle

**Diagonal boundaries.** A tree only cuts parallel to the axes, so it draws a slanted line as a staircase (left panel below). [Logistic regression](../logistic-regression-and-naive-bayes/README.md#2-the-decision-boundary-and-the-weight-vector) draws it with three numbers.

**Instability.** A change in one early split alters everything below it. Draw 400 training rows **with replacement** (some twice, some never, a [bootstrap](../../math/probability-and-statistics/hypothesis-testing-and-confidence-intervals/README.md#10-testing-by-simulation) resample), refit, and repeat 100 times:

```python
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(0)
resamples = [rng.integers(0, 400, 400) for _ in range(100)]
for name, model in [("tree", DecisionTreeClassifier(random_state=0)),
                    ("logistic regression", make_pipeline(StandardScaler(), LogisticRegression()))]:
    votes = np.mean([model.fit(X_train[r], y_train[r]).predict(X_test) for r in resamples], axis=0)
    flips = np.mean((votes > 0.1) & (votes < 0.9))
    print(f"{name:20s} answer changes in more than 10 of 100 refits for {flips:.1%} of test rows")
```

```text
tree                 answer changes in more than 10 of 100 refits for 23.5% of test rows
logistic regression  answer changes in more than 10 of 100 refits for 7.0% of test rows
```

![Left: a depth-4 tree approximates a diagonal boundary with rectangles. Middle and right: full trees fitted to two resamples of the sailing data draw visibly different patches and thin strips.](assets/boundaries.png)

*A staircase on the left, and two different maps from resamples of the same data. [Random forests](../random-forests-and-bagging/README.md) average many such trees.*

**Extreme probabilities.** A pure leaf says 0 or 1, even if it holds one row, and [log loss](../logistic-regression-and-naive-bayes/README.md#3-log-loss-and-gradient-descent) punishes a confident wrong answer very hard:

```python
from sklearn.metrics import log_loss

for kwargs in [{}, {"min_samples_leaf": 25}, {"min_impurity_decrease": 0.01}]:
    p = DecisionTreeClassifier(random_state=0, **kwargs).fit(X_train, y_train).predict_proba(X_test)[:, 1]
    print(f"{str(kwargs or 'no limit'):32s} says 0 or 1: {np.mean((p == 0) | (p == 1)):4.0%}  log loss {log_loss(y_test, p):.2f}")
print("log loss when always saying the training share:", round(log_loss(y_test, np.full(200, y_train.mean())), 2))
```

```text
no limit                         says 0 or 1: 100%  log loss 5.95
{'min_samples_leaf': 25}         says 0 or 1:  44%  log loss 1.33
{'min_impurity_decrease': 0.01}  says 0 or 1:   0%  log loss 0.36
log loss when always saying the training share: 0.69
```

The full tree does worse on log loss than knowing nothing but the overall share.

**Importance scores.** `feature_importances_` adds up the gain from every split on a feature and rescales the totals to sum to 1. It is measured on the training data, and a feature with many distinct values offers many thresholds, so many chances to fit noise. Add a random booking number and a coin flip:

```python
rng = np.random.default_rng(2)
Z = np.column_stack([X_train, rng.integers(0, 10_000, 400), rng.integers(0, 2, 400)])
scores = DecisionTreeClassifier(random_state=0).fit(Z, y_train).feature_importances_
print(dict(zip(["wind", "water", "rain", "booking_no", "coin"], scores.round(3).tolist())))
```

```text
{'wind': 0.776, 'water': 0.104, 'rain': 0.039, 'booking_no': 0.081, 'coin': 0.0}
```

The invented rule uses wind and water only. Yet the booking number scores almost as high as the water temperature, while the coin, just as meaningless but with only two values, scores zero. [Explainability and error analysis](../explainability-and-error-analysis/README.md) covers importance measured on held-out data.

**Check yourself:** (1) Which new feature would let one split draw a diagonal boundary? (2) A leaf with 3 rows, all cancelled, says probability 1. Why doubt it?

<details><summary>Answers</summary>

(1) The difference of the two features. (2) Three rows cannot show that the other outcome never happens.
</details>

## Mini-project: a readable triage rule

A housing association receives repair reports and wants to know which need a visit **today**. Staff must be able to follow the rule on paper. Here are 1500 past reports, about one in five urgent:

```python
import pandas as pd
from sklearn.metrics import recall_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import export_text


def make_reports(n=1500, seed=21):
    rng = np.random.default_rng(seed)
    leak = (rng.random(n) < 0.3).astype(int)
    no_heat = (rng.random(n) < 0.25).astype(int)
    outdoor = rng.uniform(-6, 20, n).round(1)
    age = rng.integers(19, 95, n)
    hours = rng.exponential(20, n).round()
    floor = rng.integers(0, 7, n)
    z = (-3.6 + 2.0 * leak + 1.2 * no_heat + 0.15 * no_heat * np.clip(10 - outdoor, 0, None)
         + 0.05 * (age - 55) + 0.045 * hours)
    urgent = (rng.random(n) < 1 / (1 + np.exp(-1.6 * z))).astype(int)
    return pd.DataFrame(dict(leak=leak, no_heat=no_heat, outdoor_c=outdoor, oldest_age=age,
                             hours_waiting=hours, floor=floor)), urgent
```

For a fair comparison, every model gets the same splits and its own tuning by cross-validation on the training part, over several seeds so that one lucky split cannot decide. The tree may use at most 8 leaves, a readability limit we chose.

```python
def searches():
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    return {
        "tree": GridSearchCV(DecisionTreeClassifier(min_samples_leaf=20, random_state=0),
                             {"max_leaf_nodes": [4, 6, 8]}, cv=cv),
        "logistic": GridSearchCV(make_pipeline(StandardScaler(), LogisticRegression()),
                                 {"logisticregression__C": [0.01, 0.1, 1, 10]}, cv=cv),
        "knn": GridSearchCV(make_pipeline(StandardScaler(), KNeighborsClassifier()),
                            {"kneighborsclassifier__n_neighbors": [5, 15, 31, 61]}, cv=cv),
    }


reports, urgent = make_reports()
scores = {name: [] for name in searches()}
for seed in range(10):
    R_train, R_test, u_train, u_test = train_test_split(reports, urgent, test_size=500, stratify=urgent, random_state=seed)
    for name, search in searches().items():
        predicted = search.fit(R_train, u_train).predict(R_test)
        scores[name].append([np.mean(predicted == u_test), recall_score(u_test, predicted)])
        if seed == 0 and name == "tree":
            first_tree = search.best_estimator_

print(f"never urgent: accuracy {1 - urgent.mean():.3f}")
for name, rows in scores.items():
    (acc, rec), (acc_sd, rec_sd) = np.mean(rows, axis=0), np.std(rows, axis=0)
    print(f"{name:9s} accuracy {acc:.3f} (sd {acc_sd:.3f})   recall of urgent {rec:.3f} (sd {rec_sd:.3f})")
gap = np.array(scores["logistic"])[:, 0] - np.array(scores["tree"])[:, 0]
print(f"logistic beats the tree on {np.sum(gap > 0)} of 10 splits, by {gap.min():.3f} to {gap.max():.3f}")
print(export_text(first_tree, feature_names=list(reports.columns)), end="")
```

```text
never urgent: accuracy 0.778
tree      accuracy 0.845 (sd 0.013)   recall of urgent 0.602 (sd 0.070)
logistic  accuracy 0.880 (sd 0.008)   recall of urgent 0.651 (sd 0.042)
knn       accuracy 0.869 (sd 0.007)   recall of urgent 0.597 (sd 0.053)
logistic beats the tree on 10 of 10 splits, by 0.022 to 0.058
|--- leak <= 0.50
|   |--- hours_waiting <= 60.50
|   |   |--- no_heat <= 0.50
|   |   |   |--- class: 0
|   |   |--- no_heat >  0.50
|   |   |   |--- class: 0
|   |--- hours_waiting >  60.50
|   |   |--- class: 1
|--- leak >  0.50
|   |--- oldest_age <= 68.00
|   |   |--- no_heat <= 0.50
|   |   |   |--- class: 0
|   |   |--- no_heat >  0.50
|   |   |   |--- class: 1
|   |--- oldest_age >  68.00
|   |   |--- class: 1
```

The rules from the first split read: with no leak, urgent only if the report has waited over 60.5 hours; with a leak, urgent if the oldest resident is over 68 or the heating is off too. The `no_heat` question under `hours_waiting <= 60.50` answers "not urgent" on both sides, so it changes only the leaf probabilities. The tree never asks about the outdoor temperature, although the invented rule uses it.

Logistic regression wins on every split, by about 3.5 points of accuracy, or about 18 more correct reports per 500. Much of the invented truth is a sum of smooth effects (age, waiting time), which a weighted sum fits well and a few steps fit coarsely.

`export_text` printed the rules above; `plot_tree` draws them (see the notebook). A repair coordinator can check them and object to a line, which is a reason to want a tree. Read them as a description of the reports the tree saw. A split is no proof of cause: acting on a feature need not change the outcome. A slightly different sample can also produce different questions.

As for cost, one split needs each feature sorted and swept once, and all nodes on one level together hold at most $n$ rows. Training therefore costs about $p \cdot n \log n$ per level, for $p$ features. A prediction takes at most one comparison per level, however many rows you trained on, while [KNN](../knn-and-model-evaluation/README.md#3-k-ties-weights-and-cost) searches the stored data every time.

Which should the association use? The tree is a reasonable choice if staff must apply it without a computer, explain each decision to a resident, or spot a rule that is plainly wrong. Logistic regression is the better choice if software makes the call and the extra correct answers matter. Either way, both miss more than a third of urgent reports, a bigger problem than the gap between them. A lower probability threshold or `class_weight="balanced"` would catch more at the price of extra visits, and that trade is the association's to set.

## Common mistakes

- **Leaving the tree fully grown** and quoting its training accuracy.
- **Reading a leaf share as a reliable probability** when the leaf holds a handful of rows.
- **Expecting a regression tree to follow a trend** beyond the training range.
- **Ranking features by `feature_importances_`** as if it were measured on new data.
- **Numbering categories arbitrarily** and expecting the tree not to mind.

## Why this matters for AI/ML

A single tree is rarely the most accurate model. Hundreds of them combined, in [random forests](../random-forests-and-bagging/README.md) and [gradient boosting](../gradient-boosting/README.md), are among the standard first choices for tables of mixed columns, and both rest on the split search you wrote above. A single shallow tree has its own place where a person must be able to follow and challenge a decision. It needs the same testing as any other model, including a look at whom it gets wrong.

## Summary

- A tree asks nested questions; a leaf predicts from the training rows that reached it.
- Splits reduce size-weighted impurity: Gini or entropy for classes, squared error for numbers. Growth is greedy.
- Full trees memorize. Limit or prune them, and choose how much by cross-validation.
- Trees need no scaling and capture interactions, but they make steps, cannot extrapolate, and change a lot when the data change.

## Further reading

See [resources.md](resources.md).

## Practice

| Notebook part | Lesson sections |
|---|---|
| Impurity, the best split and a tree from scratch | 2 to 4 |
| Regression trees | 5 |
| Depth, stopping and pruning | 6 |
| Strengths, weaknesses and reading a tree | 7, 8 and the mini-project |

Open the [notebook](notebook.ipynb), work through the [exercises](exercises/problems.md) ([solutions](exercises/solutions.md)), then do the [assignment](assignment.md).

---

[← Previous: Explainability and Error Analysis](../explainability-and-error-analysis/README.md) | [Next: Random Forests and Bagging →](../random-forests-and-bagging/README.md)
