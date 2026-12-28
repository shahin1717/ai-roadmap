# Gradient Boosting

**Course:** [Machine Learning](../README.md) · **Hands-on:** [notebook.ipynb](notebook.ipynb) · **Practice:** [exercises](exercises/problems.md), [assignment](assignment.md)

A phone repair shop wants to tell each customer how long the repair will take. The average of past jobs is a first guess, and it is wrong for almost every phone. You can look at how wrong it was, fit a tiny model to those misses, add a part of its answer to the guess, and repeat a few hundred times. That is **gradient boosting**, a standard strong method for data that comes as a table.

## Learning goals

By the end of this topic you can:

- run a few rounds of boosting by hand and explain how it differs from a random forest;
- write gradient boosting for regression and for two classes around a regression tree, and match scikit-learn;
- choose the learning rate, the number of trees and the tree size with validation data and early stopping;
- compute the split gain and leaf weight from gradients and second derivatives;
- use histogram boosting with categories, missing values, monotonic constraints, quantiles and rare classes;
- compare boosting fairly with a linear model and a random forest, and say when not to use it.

## Prerequisites

- [Regression trees](../decision-trees/README.md#5-regression-trees) and [bagging](../random-forests-and-bagging/README.md#2-bagging-bootstrap-and-average).
- [Gradient descent](../../math/calculus-and-optimization/gradient-descent-and-its-variants/README.md#1-gradient-descent-walk-downhill) and [Newton's method for minimising](../../math/calculus-and-optimization/newton-and-quasi-newton-methods/README.md#2-newtons-method-for-minimising).
- [Residuals and squared error](../linear-regression/README.md#1-one-feature-a-line-and-its-cost), [log-odds and log loss](../logistic-regression-and-naive-bayes/README.md#3-log-loss-and-gradient-descent), [validation curves](../regularization-and-hyperparameter-tuning/README.md#7-hyperparameters-and-the-validation-curve) and [categories](../data-cleaning/README.md#8-encoding-categories).
- Python 3.10 or newer with NumPy, pandas, scikit-learn 1.6 or newer and Matplotlib.

## Outline

The idea: [small steps](#1-fixing-mistakes-in-small-steps), [forests compared](#2-boosting-and-forests-reduce-different-errors), [AdaBoost](#3-adaboost-reweight-the-rows). Gradient boosting: [the general view](#4-gradient-descent-on-the-predictions), [from scratch](#5-from-scratch-regression-then-two-classes), [rate, trees and tree size](#6-rate-number-of-trees-early-stopping-and-tree-size). Modern libraries: [second order](#7-second-order-boosting-gain-and-leaf-weight), [histograms and libraries](#8-histogram-boosting-and-the-big-libraries). In practice: [rare classes](#9-rare-classes), [constraints and intervals](#10-constraints-intervals-and-the-edge-of-the-data). Then a [mini-project](#mini-project-a-fair-comparison) and [a tuning order](#a-tuning-order-and-when-to-use-boosting).

> [!NOTE]
> **Concept ownership.** This topic teaches boosting. Trees, bagging, gradient descent and log loss are recapped and linked (see the [ownership map](../../docs/design-notes.md)).

| Left for later | Where |
|---|---|
| How trees choose splits, pruning | [Decision Trees](../decision-trees/README.md) |
| Bootstrap, out-of-bag error | [Random Forests and Bagging](../random-forests-and-bagging/README.md#3-out-of-bag-error) |
| SHAP and permutation importance | [Explainability and Error Analysis](../explainability-and-error-analysis/README.md) |
| Models for images and text | [Neural Network Basics](../../deep-learning/neural-network-basics/README.md) |

## Key intuition

| Term | Meaning |
|---|---|
| ensemble | a model made of many smaller models, here trees |
| regression tree, stump | yes/no questions, one number per leaf; a stump asks one question |
| residual | target minus prediction |
| boosting round | one more tree added to the ensemble |
| learning rate $\eta$ | the share of each new tree's answer that is kept |

Two reminders. A [regression tree](../decision-trees/README.md#5-regression-trees) splits the rows by questions such as "parts at most 1.5?", choosing questions that lower the squared error, and predicts the mean target of each leaf. [Bagging](../random-forests-and-bagging/README.md#2-bagging-bootstrap-and-average) fits many trees to random resamples of the rows and averages them. All data on this page is invented. Run the code blocks from top to bottom in one Python session. The outputs come from scikit-learn 1.9; other versions can differ slightly.

### 1. Fixing mistakes in small steps

Take six repairs, with the number of damaged parts, whether the phone is foldable, and the minutes of work. We want to predict minutes. Boosting with squared error goes like this:

1. Start every prediction at the mean target, here 45.
2. Compute the residuals.
3. Fit a stump to the **residuals**, not to the minutes.
4. Add half of the stump's answer to the predictions. The half is the learning rate, $\eta = 0.5$.
5. Go back to step 2.

In the table, $r_m$ is the residual and $F_m$ the prediction after $m$ rounds.

| Row | Parts | Foldable | Minutes $y$ | $r_0 = y - 45$ | $F_1$ | $r_1$ | $F_2$ | $r_2$ | $F_3$ |
|---|---|---|---|---|---|---|---|---|---|
| A | 1 | 0 | 10 | -35 | 30 | -20 | 25 | -15 | 20 |
| B | 1 | 1 | 20 | -25 | 30 | -10 | 25 | -5 | 30 |
| C | 2 | 0 | 25 | -20 | 52.5 | -27.5 | 47.5 | -22.5 | 42.5 |
| D | 2 | 1 | 70 | 25 | 52.5 | 17.5 | 47.5 | 22.5 | 52.5 |
| E | 3 | 0 | 70 | 25 | 52.5 | 17.5 | 62.5 | 7.5 | 57.5 |
| F | 3 | 1 | 75 | 30 | 52.5 | 22.5 | 62.5 | 12.5 | 67.5 |

- **Round 1.** The best question for $r_0$ is "parts at most 1.5?". The two rows that say yes have mean residual $-30$, the other four $+15$. Half of that is $-15$ and $+7.5$, so $F_1$ is 30 or 52.5.
- **Round 2.** The best question for $r_1$ is "parts at most 2.5?", with leaf means $-10$ and $+20$. Add $-5$ or $+10$.
- **Round 3.** Now "foldable?" helps most, with leaf means $-10$ (no) and $+10$ (yes). Add $-5$ or $+5$.

The mean squared error falls from 733 to 396, 246 and 171. No single stump can express "two parts and foldable is slow", but their sum starts to separate C from D. The notebook repeats these rounds with `DecisionTreeRegressor`.

**Check yourself:** (1) What does this three-stump model predict for a foldable phone with 3 parts? (2) With $\eta = 1$, what would $F_1$ be for row A?

<details><summary>Answers</summary>

(1) The same as row F: $45 + 7.5 + 10 + 5 = 67.5$ minutes. (2) $45 - 30 = 15$.
</details>

### 2. Boosting and forests reduce different errors

A forest and a boosted model are both sums of trees, built in opposite ways.

| | Random forest | Boosting |
|---|---|---|
| Trees are fitted | independently, can run in parallel | one after another |
| Each tree sees | a resample of the rows, the real target | what the earlier trees missed |
| Trees are usually | deep | shallow |
| Combined by | averaging | adding, each shrunk by $\eta$ |
| Mainly reduces | variance | bias |

*On the six repairs.* One stump fitted to the minutes with a full step predicts 15 or 60 and has a mean squared error of 283. Averaging many stumps that all see the minutes, as bagging does, stays close to such a two-level answer. A second stump fitted to the **residuals** asks about "foldable?" and brings the error to 183.

"Mainly" matters in the last row of the table. [Bias](../knn-and-model-evaluation/README.md#7-bias-and-variance) is how far the average model is from the truth, and variance is how much the model changes between training samples. The average of many deep trees keeps about the bias of one and has less variance. Boosting starts from a model with high bias and works it down. It can lower variance too, but every extra round lets the ensemble follow its training sample more closely, so variance grows again. The notebook measures both over 30 training samples.

**Check yourself:** (1) Why can the trees of a forest be fitted in parallel but not those of boosting? (2) Your deep trees overfit. Does boosting them harder help?

<details><summary>Answers</summary>

(1) A boosted tree needs the residuals left by all the trees before it. (2) Unlikely. They already have low bias, so there is little for later rounds to fix except noise. Use shallower trees, or average.
</details>

### 3. AdaBoost: reweight the rows

The first popular boosting method, AdaBoost, was built for two classes, written $y = -1$ and $y = +1$. Instead of residuals it keeps a weight $w_i$ on each row. Start with $w_i = 1/n$, and in each round:

1. fit a stump $h$ to the weighted rows;
2. compute its weighted error $\varepsilon$, the total weight of the rows it gets wrong;
3. give it the say $\alpha = \tfrac12 \ln\frac{1-\varepsilon}{\varepsilon}$;
4. multiply each weight by $e^{-\alpha y_i h(x_i)}$, then rescale so the weights add to 1. The final class is the sign of the sum of all $\alpha h(x)$.

*By hand.* Five rows have $x = 1, \dots, 5$ and $y = (+1, +1, -1, -1, +1)$. The best stump says $+1$ for $x \le 2.5$ and $-1$ above, so only the last row is wrong and $\varepsilon = 0.2$. Then $\alpha = \tfrac12 \ln 4 = 0.693$ and $e^{\alpha} = 2$. The wrong row gets $0.2 \times 2 = 0.4$ and each right row $0.2 / 2 = 0.1$. These add to $0.8$, so the new weights are $0.5$ for the wrong row and $0.125$ for each of the others. The next stump must care as much about that row as about the other four together.

Why this $\alpha$? AdaBoost is stagewise minimization of the **exponential loss** $e^{-yF(x)}$, where $F$ is the running sum. The current weights are proportional to each row's loss, so adding $\alpha h$ changes the total to $(1-\varepsilon)e^{-\alpha} + \varepsilon e^{\alpha}$, which is smallest at the $\alpha$ of step 3. `AdaBoostClassifier` uses the multi-class version, SAMME, which for two classes reports $\ln 4$ here, twice our value, and ends with the same weights and classes. Because this loss grows very fast for confident mistakes, a few mislabelled rows can take over an AdaBoost model.

**Check yourself:** (1) What say does a stump with $\varepsilon = 0.5$ get? (2) In the hand example, what is the total weight of wrong rows **after** the update, for the same stump?

<details><summary>Answers</summary>

(1) Zero: it is no better than a coin. (2) Exactly 0.5. The update makes the last stump useless on the new weights, so the next one must be different.
</details>

### 4. Gradient descent on the predictions

Residuals are a special case of a wider idea. Choose any differentiable loss $L(y, F)$, where $F$ is the model's raw output. Think of the $n$ training predictions $F(x_i)$ as $n$ numbers you may change. [Gradient descent](../../math/calculus-and-optimization/gradient-descent-and-its-variants/README.md#1-gradient-descent-walk-downhill) moves each against its derivative, in the direction

```math
r_i = -\,\frac{\partial L(y_i, F)}{\partial F} \quad \text{at } F = F_{m-1}(x_i).
```

These $r_i$ are the **pseudo-residuals**. A step on the training rows alone says nothing about new phones, so we fit a tree to $r_i$: it carries the step over to any row with similar features. Gradient boosting is then:

1. **Start** from the constant $F_0$ with the lowest total loss.
2. **Compute** the pseudo-residuals $r_i$.
3. **Fit** a small **regression** tree to $(x_i, r_i)$, also for classification, since $r_i$ is a number.
4. **Set each leaf value** to the number $v$ that lowers $\sum L(y_i, F_{m-1}(x_i) + v)$ most over the rows in that leaf.
5. **Add** the tree: $`F_m(x) = F_{m-1}(x) + \eta\, v_{\text{leaf}(x)}`$. Return to step 2.

| Loss | $L(y, F)$ | Pseudo-residual | Start $F_0$ | Leaf value |
|---|---|---|---|---|
| squared error | $\tfrac12 (y - F)^2$ | $y - F$ | mean of $y$ | mean of $r$ |
| absolute error | $`\lvert y - F \rvert`$ | sign of $y - F$ | median of $y$ | median of $y - F$ |
| log loss, $p = 1/(1+e^{-F})$ | $-y\ln p - (1-y)\ln(1-p)$ | $y - p$ | log-odds of the positive share | Newton step (section 5) |

**Check yourself:** (1) With absolute error, how much does one row with a huge target pull the next tree? (2) What is $F_0$ for log loss when 10% of rows are positive?

<details><summary>Answers</summary>

(1) No more than any other row: its pseudo-residual is only $+1$. That is why this loss resists outliers. (2) $\ln(0.1/0.9) = -2.20$.
</details>

### 5. From scratch: regression, then two classes

The generator below makes repair records for the rest of the page. Setting `noise=0` gives the true average time, which helps in experiments.

```python
import numpy as np
import pandas as pd
from scipy.special import expit                      # the sigmoid
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import log_loss, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor


def make_repairs(n=1200, seed=0, noise=1.0):
    rng = np.random.default_rng(seed)
    parts = rng.integers(1, 6, n)                      # damaged parts
    age = rng.uniform(0, 7, n).round(1)                # phone age, years
    skill = rng.uniform(0, 10, n).round(1)             # technician's experience, years
    family = rng.choice(["basic", "flagship", "foldable"], n, p=[0.5, 0.35, 0.15])
    battery = rng.uniform(65, 100, n).round()          # battery health, percent
    dead = rng.random(n) < 0.08                        # does not switch on
    per_part = np.select([family == "foldable", family == "flagship"], [22, 13], 9)
    minutes = (30 + per_part * parts + 12 * (age > 4) - 3 * np.minimum(skill, 5)
               + 20 * ((battery < 75) & ~dead) + 25 * dead
               + noise * rng.normal(0, 2 + 2 * parts, n))
    logit = -3.9 + 0.35 * parts + 1.8 * ((family == "foldable") & (age > 3)) + 1.2 * ((skill < 2) & (parts >= 3)) + dead
    returned = (rng.random(n) < expit(logit)).astype(int)
    battery = np.where(dead, np.nan, battery)          # a dead phone cannot report it
    return pd.DataFrame(dict(parts=parts, age=age, skill=skill, family=family,
                             battery=battery, minutes=minutes.round(1), returned=returned))


def numeric(frame):
    """Five number columns: these trees get no text and no gaps."""
    code = frame["family"].map({"basic": 0, "flagship": 1, "foldable": 2})
    return np.column_stack([frame["parts"], frame["age"], frame["skill"], code,
                            frame["battery"].fillna(0)])   # 0 marks a dead phone
```

The five steps fit in one function. It takes the three things that change with the loss: the start, the pseudo-residual and the leaf rule.

```python
def boost(X, y, X_new, start, residual, leaf_value, rounds=100, rate=0.1, depth=3):
    """Gradient boosting; returns the raw outputs F for the rows of X_new."""
    shared = np.random.RandomState(0)          # one generator for all trees
    F, F_new = np.full(len(y), start), np.full(len(X_new), start)
    for _ in range(rounds):
        r = residual(y, F)
        tree = DecisionTreeRegressor(max_depth=depth, random_state=shared).fit(X, r)
        leaf = tree.apply(X)                   # which leaf each row lands in
        values = np.zeros(tree.tree_.node_count)
        for j in np.unique(leaf):
            values[j] = leaf_value(r[leaf == j], y[leaf == j])
        F += rate * values[leaf]
        F_new += rate * values[tree.apply(X_new)]
    return F_new


train, rest = train_test_split(make_repairs(), train_size=600, random_state=0)
val, test = train_test_split(rest, test_size=300, random_state=0)
X, y = numeric(train), train["minutes"].to_numpy()
X_val, y_val = numeric(val), val["minutes"].to_numpy()

mine = boost(X, y, X_val, y.mean(), lambda y, F: y - F, lambda r, y: r.mean())
theirs = GradientBoostingRegressor(random_state=0).fit(X, y).predict(X_val)
print(f"largest difference from scikit-learn: {np.abs(mine - theirs).max():.1e}")
print(f"validation RMSE {root_mean_squared_error(y_val, mine):.2f}, "
      f"mean baseline {root_mean_squared_error(y_val, np.full(len(y_val), y.mean())):.2f}")
```

```text
largest difference from scikit-learn: 4.3e-14
validation RMSE 9.70, mean baseline 26.85
```

The match is exact, up to rounding, with the defaults of `GradientBoostingRegressor`: 100 trees, $\eta = 0.1$, depth 3. The shared generator matters: in a small node two features can split the rows identically, the tree picks one at random, and new rows may then go different ways. scikit-learn 1.9 also deprecated its `criterion` parameter; leave it unset. Older versions default to `friedman_mse`, which ranks splits the same way as squared error.

**Two classes.** Here $F$ is the [log-odds](../logistic-regression-and-naive-bayes/README.md#5-odds-ratios-and-thresholds), $p = 1/(1 + e^{-F})$ the probability and $y - p$ the pseudo-residual. The best leaf value has no formula, so we take one [Newton step](../../math/calculus-and-optimization/newton-and-quasi-newton-methods/README.md#2-newtons-method-for-minimising) from $v = 0$: minus the first derivative of the leaf's loss over its second derivative, which is $p(1-p)$ per row.

```math
v = \frac{\sum (y_i - p_i)}{\sum p_i (1 - p_i)} \quad \text{over the rows in the leaf.}
```

*By hand.* A leaf holds three rows with $y = 1, 1, 0$, all at $p = 0.2$. The top is $0.8 + 0.8 - 0.2 = 1.4$ and the bottom $3 \times 0.16 = 0.48$, so $v = 2.92$. A full step would move the log-odds from $-1.39$ to $1.53$, a probability of 0.82. The best constant for this leaf is its share of positives, 0.67. One Newton step is an approximation, here an overshoot, and the learning rate softens it.

The target is now whether a repair comes back within 30 days. Because $r = y - p$, the leaf rule recovers $p$ as $y - r$.

```python
def newton_leaf(r, y):
    p = y - r
    return r.sum() / (p * (1 - p)).sum()


back, back_val = train["returned"].to_numpy(), val["returned"].to_numpy()
share = back.mean()
F_val = boost(X, back, X_val, np.log(share / (1 - share)), lambda y, F: y - expit(F), newton_leaf)
clf = GradientBoostingClassifier(random_state=0).fit(X, back)
print(f"largest difference in log-odds: {np.abs(F_val - clf.decision_function(X_val)).max():.1e}")
print(f"validation log loss: model {log_loss(back_val, expit(F_val)):.3f}, "
      f"same probability {share:.3f} for all {log_loss(back_val, np.full(len(back_val), share)):.3f}")
```

```text
largest difference in log-odds: 1.8e-15
validation log loss: model 0.513, same probability 0.095 for all 0.423
```

It matches, and the result is bad: these 100 trees score **worse** than giving every phone the same probability. Returns are rare and mostly chance, so the default settings memorize the training rows. The next section fixes this.

**Check yourself:** (1) A leaf holds only positives with $p = 0.99$. What is $v$? (2) Why divide by $\sum p(1-p)$, when the tree already predicts the mean of $y - p$?

<details><summary>Answers</summary>

(1) $0.01 / 0.0099 = 1.01$ in log-odds, whatever the number of rows. (2) The mean of $y - p$ is a change in probability, while $F$ is in log-odds. The second derivative converts between them.
</details>

### 6. Rate, number of trees, early stopping and tree size

The learning rate and the number of trees work as a pair: smaller steps need more of them. `staged_predict` gives the predictions after every round, so one fit yields a whole [validation curve](../regularization-and-hyperparameter-tuning/README.md#7-hyperparameters-and-the-validation-curve).

```python
curves = {}
for rate in [1.0, 0.1, 0.02]:
    gb = GradientBoostingRegressor(learning_rate=rate, n_estimators=2000, random_state=0).fit(X, y)
    curves[rate] = np.array([root_mean_squared_error(y_val, p) for p in gb.staged_predict(X_val)])
    best = curves[rate].argmin()
    print(f"rate {rate:4}: best at {best + 1:3d} trees ({curves[rate][best]:5.2f}),"
          f" at 2000 trees {curves[rate][-1]:5.2f},"
          f" training RMSE {root_mean_squared_error(y, gb.predict(X)):.2f}")

stopped = GradientBoostingClassifier(n_estimators=1000, learning_rate=0.05, max_depth=1,
                                     validation_fraction=0.2, n_iter_no_change=20,
                                     random_state=0).fit(X, back)
print(f"stopped after {stopped.n_estimators_} trees, validation log loss "
      f"{log_loss(back_val, stopped.predict_proba(X_val)):.3f}")
```

```text
rate  1.0: best at   9 trees (10.49), at 2000 trees 13.57, training RMSE 0.00
rate  0.1: best at  87 trees ( 9.63), at 2000 trees 11.39, training RMSE 1.24
rate 0.02: best at 364 trees ( 9.73), at 2000 trees 10.25, training RMSE 4.53
stopped after 133 trees, validation log loss 0.415
```

![Validation error against number of trees on a logarithmic axis. The rate 1.0 curve bottoms out after a few trees and then climbs. Rate 0.1 reaches a lower minimum near 90 trees and rises slowly. Rate 0.02 reaches a similar minimum much later. The forest curve falls and stays flat.](assets/validation-curves.png)
*Boosting has a best number of trees and gets worse past it. A forest levels off.*

Rate 1.0 is too coarse. Rates 0.1 and 0.02 reach nearly the same minimum, the slower one with about four times the trees and a flatter bottom. The forest in the figure reaches about 10.9 with 100 trees and stays there with 1,000: more trees only average more, so a forest does not overfit by that route, while boosting does.

**Early stopping** picks the number for you: it holds some rows aside (`validation_fraction`) and stops when their loss has not improved for `n_iter_no_change` rounds. With stumps and a smaller rate, the returns model now beats the constant 0.423.

> [!WARNING]
> The rows that early stopping holds aside are drawn at random. If your rows are ordered in time, or several belong to one customer or machine, that split [leaks](../knn-and-model-evaluation/README.md#6-data-leakage): its error looks far better than the future will be, and it tends to keep more trees. Make the validation set yourself (the latest rows, or whole groups) and choose the number of trees from `staged_predict`. From scikit-learn 1.7, the histogram models of section 8 also accept `fit(X, y, X_val=..., y_val=...)`.

**Tree size.** A stump uses one feature, so a sum of stumps is a sum of one-feature effects. It cannot say "each part takes longer **on a foldable**". A tree of depth $d$ can combine up to $d$ features along a path, which is how boosting learns [interactions](../linear-regression/README.md#8-categories-and-interactions) without being told.

In the six repairs of section 1, after three rounds, "foldable" adds 10 minutes whether 1, 2 or 3 parts are damaged, while the data differ by 10, 45 and 5. More stumps change the size of that one number, never make it depend on the parts. Depth 2 can. Deeper trees allow higher-order interactions and also more room to chase noise, so try a few small depths on validation data. The notebook does.

**Sampling.** Each round can also see only part of the data. `subsample=0.5` fits every tree to a random half of the rows, drawn without replacement, and `max_features` limits the columns tried at each split. This is **stochastic** gradient boosting: the trees become less alike and each round gets cheaper. It often lowers the error a little, so tune it after rate, trees and tree size.

**Check yourself:** (1) You halve the learning rate. What should happen to the number of trees? (2) Which depth gives a model you can read one feature at a time?

<details><summary>Answers</summary>

(1) Roughly double it. (2) Depth 1.
</details>

### 7. Second-order boosting: gain and leaf weight

XGBoost, LightGBM and scikit-learn's histogram models use the second derivative to choose splits as well as leaf values. For each row, at the current prediction, let $g_i = \partial L / \partial F$ and $h_i = \partial^2 L / \partial F^2$. For log loss, $g_i = p_i - y_i$ and $h_i = p_i(1 - p_i)$. For squared error, $g_i = F_i - y_i$ and $h_i = 1$.

1. Approximate the loss after adding $v$ by its [second-order Taylor series](../../math/calculus-and-optimization/derivatives-and-taylor-series/README.md): $L + g_i v + \tfrac12 h_i v^2$.
2. Sum over a leaf, with $G = \sum g_i$ and $H = \sum h_i$, and add a penalty $\tfrac12 \lambda v^2$ on large values. The part that depends on $v$ is $G v + \tfrac12 (H + \lambda) v^2$.
3. This parabola is lowest at $`v^* = -G / (H + \lambda)`$, where it equals $`-\tfrac12 G^2 / (H + \lambda)`$.
4. A split turns one leaf into a left and a right one. Its **gain** is the loss it removes, minus a price $\gamma$ for the extra leaf:

```math
\text{gain} = \frac12 \left( \frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda} \right) - \gamma.
```

The best split has the largest gain, and a split with no positive gain is not made. Here $\lambda$ shrinks leaf values, most in leaves with little $H$, and $\gamma$ prunes weak splits.

*By hand.* Six rows, sorted by a feature, have $y = 0, 0, 1, 1, 0, 1$. Every row starts at $p = 0.5$, so $g = 0.5, 0.5, -0.5, -0.5, 0.5, -0.5$ and $h = 0.25$. Take $\lambda = 1$. Split after the second row: $G_L = 1$, $H_L = 0.5$, $G_R = -1$, $H_R = 1$, and the parent has $G = 0$. The gain is $\tfrac12 (1/1.5 + 1/2) = 0.583$, with leaf values $-1/1.5 = -0.667$ and $1/2 = 0.5$. Trying the other four split points gives gains of at most 0.156, so this split wins. `HistGradientBoostingClassifier` with `l2_regularization=1` picks the same split and values (checked in the notebook). With squared error and $\lambda = 0$, $v^*$ is the mean residual and the gain is half the drop in squared error, so sections 5 and 7 agree there.

**Check yourself:** (1) What are the two leaf values for that split with $\lambda = 0$? (2) With $\gamma = 0.6$, is the split made?

<details><summary>Answers</summary>

(1) $-1/0.5 = -2$ and $1/1 = 1$. (2) No: $0.583 - 0.6 < 0$.
</details>

### 8. Histogram boosting and the big libraries

To split a node, an ordinary tree sorts each feature and tries every gap between values. **Histogram boosting** first replaces each value by a bin number, once, using up to 255 bins that hold similar numbers of rows. For each node it adds $g$ and $h$ into one total per bin, a single pass over the rows, and then tries only the bin edges. A feature with 100,000 distinct values then has 254 candidates instead of 99,999, and one child's histogram is simply the parent's minus the other's. On tens of thousands of rows this is many times faster (the notebook times it).

scikit-learn's `HistGradientBoostingRegressor` and `HistGradientBoostingClassifier` have their own defaults:

| Parameter | Default | Note |
|---|---|---|
| `max_iter`, `learning_rate` | 100, 0.1 | `max_iter` is the number of rounds |
| `max_leaf_nodes`, `max_depth` | 31, none | grows the leaf with the largest gain first |
| `min_samples_leaf`, `l2_regularization` | 20, 0 | lower the first for very small data; the second is $\lambda$ of section 7 |
| `early_stopping` | `"auto"` | on above 10,000 rows, or when `X_val` is passed; holds out 0.1 |
| `categorical_features` | `"from_dtype"` | default since 1.6 (option added in 1.4) |

So the same code behaves differently at 9,000 and 11,000 rows. There is no `subsample` parameter; `max_features` samples columns. A pandas column of dtype `category` (at most 255 categories) is split into two groups of categories, and `NaN` needs no filling: each split learns which side missing values go.

```python
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor


def table(frame):
    columns = frame[["parts", "age", "skill", "family", "battery"]]
    return columns.assign(family=pd.Categorical(frame["family"], ["basic", "flagship", "foldable"]))


hist = HistGradientBoostingRegressor(max_leaf_nodes=4, random_state=0).fit(table(train), train["minutes"])
three = pd.DataFrame(dict(parts=2, age=2.0, skill=5.0, family="foldable", battery=[90, 70, np.nan]))
print("categorical columns:", list(table(train).columns[hist.is_categorical_]))
print("battery 90, 70, missing:", hist.predict(table(three)).round(1))
print(f"validation RMSE {root_mean_squared_error(val['minutes'], hist.predict(table(val))):.2f}")
```

```text
categorical columns: ['family']
battery 90, 70, missing: [59.3 80.5 81.4]
validation RMSE 8.96
```

A dead phone, seen as a missing battery reading, gets the longest estimate. Missingness carried information, and the model used it [without imputation](../data-cleaning/README.md#6-filling-the-gaps). A category not seen in training is treated as missing, and a gap that first appears at prediction time goes to the side with more training rows.

| Library | Trees it grows by default | Known for |
|---|---|---|
| XGBoost | level by level (`max_depth=6`) | the regularized gain of section 7 ($\lambda = 1$, $\gamma = 0$ by default); `eta` is 0.3 by default |
| LightGBM | leaf by leaf (`num_leaves=31`) | histograms, bundling columns that are rarely nonzero together, optional sampling that keeps large-gradient rows |
| CatBoost | symmetric: one question for a whole level | ordered target statistics for categories, optional ordered boosting |

**Level-wise** growth splits every node at one depth before going deeper. **Leaf-wise** growth splits whichever leaf has the largest gain, which lowers training loss faster per leaf and can grow deep, narrow branches on small data. A **target statistic** replaces a category by the average target of its rows. Done naively, a row's own target leaks into its feature. CatBoost encodes each row, in a shuffled order, from the rows **before** it plus a prior value.

Both XGBoost and LightGBM follow the scikit-learn `fit` and `predict` interface. The last section of the notebook has an optional snippet; nothing else needs these packages.

**Check yourself:** (1) You have 5,000 rows and want early stopping. What do you write? (2) A category appears once. What does a naive target statistic reveal?

<details><summary>Answers</summary>

(1) `early_stopping=True`, since `"auto"` leaves it off at that size. (2) That row's target exactly.
</details>

### 9. Rare classes

[Imbalanced Data](../imbalanced-data/README.md#5-class-weights-and-random-resampling) covers class weights and thresholds. Boosting takes them too: `class_weight` in the histogram classifier, `sample_weight` in `fit` for any of these models, and `scale_pos_weight` in XGBoost and LightGBM, which multiplies the positives' $g$ and $h$, often by (negatives / positives). Here about 11% of repairs come back. A missed return costs 8 and a needless extra check costs 1.

```python
many, tune, fresh = make_repairs(4000, seed=1), make_repairs(4000, seed=2), make_repairs(20_000, seed=3)


def cost(y, flag):                                   # per 1000 repairs
    return 1000 * np.mean(8 * ((y == 1) & ~flag) + ((y == 0) & flag))


for weight in [None, "balanced"]:
    model = HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=4, max_iter=1000,
                                           early_stopping=True, class_weight=weight, random_state=0)
    model.fit(table(many), many["returned"])
    p_tune, p = model.predict_proba(table(tune))[:, 1], model.predict_proba(table(fresh))[:, 1]
    t = min(np.unique(p_tune), key=lambda t: cost(tune["returned"], p_tune >= t))
    print(f"weight {str(weight):8s} mean p {p.mean():.3f}, log loss {log_loss(fresh['returned'], p):.3f}, "
          f"cost at 0.5: {cost(fresh['returned'], p >= 0.5):.0f}, at {t:.2f}: {cost(fresh['returned'], p >= t):.0f}")
```

```text
weight None     mean p 0.110, log loss 0.300, cost at 0.5: 826, at 0.10: 550
weight balanced mean p 0.430, log loss 0.581, cost at 0.5: 555, at 0.50: 554
```

The pattern is the one from logistic regression. Weights move the 0.5 cut to a cheaper place and inflate the probabilities. A plain model with a threshold chosen on separate rows does about as well and keeps its probabilities usable; the [odds correction](../imbalanced-data/README.md#8-repairing-the-probabilities) repairs a weighted one approximately. In trees and tree ensembles, weights also change which splits are chosen; a [random forest](../random-forests-and-bagging/README.md#6-using-a-forest) takes `class_weight` too. With only a few dozen positives, keep trees small and `min_samples_leaf` large, or a leaf will describe two or three lucky rows.

**Check yourself:** (1) There are 950 negatives and 50 positives. What `scale_pos_weight` balances them? (2) Why is `tune` separate from `fresh`?

<details><summary>Answers</summary>

(1) 19. (2) The threshold is chosen on `tune`; judging it on the same rows would be optimistic.
</details>

### 10. Constraints, intervals and the edge of the data

**Monotonic constraints.** Older phones should not get shorter estimates, yet noise can make a fitted model dip. `monotonic_cst={"age": 1, "parts": 1}` forbids predictions that decrease as these features grow ($-1$ forbids increases). The notebook shows the dips disappear.

**Intervals.** "Between 40 and 70 minutes" is more useful than "55". The **quantile loss** makes the model estimate a quantile instead of the mean: it charges $\tau$ per minute of underestimate and $1 - \tau$ per minute of overestimate. Two models, $\tau = 0.1$ and $0.9$, bracket an 80% interval. Always check the **coverage**, the share of new cases that fall inside.

```python
full, calib, later = make_repairs(3000, seed=5), make_repairs(1000, seed=7), make_repairs(5000, seed=6)
ends = [HistGradientBoostingRegressor(loss="quantile", quantile=tau, max_leaf_nodes=8, max_iter=300,
                                      learning_rate=0.05, random_state=0).fit(table(full), full["minutes"])
        for tau in [0.1, 0.9]]


def coverage(frame, widen=0.0):
    low, high = (m.predict(table(frame)) for m in ends)
    return np.mean((frame["minutes"] >= low - widen) & (frame["minutes"] <= high + widen))


low, high = (m.predict(table(calib)) for m in ends)
widen = np.quantile(np.maximum(low - calib["minutes"], calib["minutes"] - high), 0.8)
print(f"coverage: training rows {coverage(full):.2f}, new rows {coverage(later):.2f}")
print(f"after widening both ends by {widen:.1f} minutes: {coverage(later, widen):.2f}")
```

```text
coverage: training rows 0.80, new rows 0.76
after widening both ends by 1.2 minutes: 0.82
```

![Predicted 80 percent intervals for a flagship phone with 1 to 5 damaged parts, drawn as shaded boxes with dashed lines just outside them for the widened interval, over dots for 40 new repairs of each kind. The boxes get taller as parts increase and most dots fall inside.](assets/intervals.png)
*The band widens where repair times scatter more.*

The raw interval covers less than 80% on new rows. The fix measures, on rows kept aside, how far targets fall outside the interval, and widens it by the 80th percentile of that distance. This is **conformalized quantile regression**. It gives the right coverage on average over cases drawn like the calibration rows, not for every kind of phone.

**No extrapolation.** A tree predicts a constant beyond its outermost split, so a boosted model cannot continue a trend. The training repairs have at most 5 parts, and `hist` from section 8 gives a phone with 8 or 10 damaged parts the same estimate as one with 5. The rule behind the data keeps adding 13 minutes per part for a flagship. Flag such inputs instead of quoting them.

**Check yourself:** (1) Which quantile does absolute error estimate? (2) Does a monotonic constraint make a model causal?

<details><summary>Answers</summary>

(1) The median, $\tau = 0.5$. (2) No. It restricts the shape of the predictions and says nothing about what would happen if you changed a feature.
</details>

## Mini-project: a fair comparison

Which should the shop use: a linear model, a random forest or histogram boosting? "Fair" means the same folds for all, settings tuned **inside** each training fold for all, and a report of spread and time. We add two other invented data sets, so that the answer does not rest on one.

```python
import time

from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def data_sets():
    f = make_repairs(800, seed=8)
    dummies = [f["family"] == "foldable", f["battery"].isna()]      # helps the linear model
    yield "repairs", np.column_stack([numeric(f), *dummies]), f["minutes"].to_numpy()
    rng = np.random.default_rng(9)
    X = rng.normal(size=(120, 8))
    yield "small, linear", X, X @ np.array([3, -2, 1.5, 1, 0.5, 0, 0, 0]) + rng.normal(0, 2, 120)
    X = rng.uniform(-2, 2, size=(800, 20))          # 16 of the 20 columns are useless
    signal = 3 * np.sin(2 * X[:, 0]) + 2 * X[:, 1] * X[:, 2] + 2 * (X[:, 3] > 0.5)
    yield "curved, noisy", X, signal + rng.normal(0, 2, 800)


def searches():
    ridge = make_pipeline(StandardScaler(), Ridge())
    forest = RandomForestRegressor(random_state=0)
    boosted = HistGradientBoostingRegressor(early_stopping=False, random_state=0)
    grids = [("ridge", ridge, {"ridge__alpha": [0.1, 1, 10, 100]}),
             ("random forest", forest, {"min_samples_leaf": [1, 5], "max_features": [0.33, 1.0]}),
             ("hist boosting", boosted, {"learning_rate": [0.03, 0.1], "max_leaf_nodes": [4, 15]})]
    return {name: GridSearchCV(model, grid, cv=3, scoring="neg_mean_squared_error")
            for name, model, grid in grids}


for name, X_all, y_all in data_sets():
    folds = list(KFold(5, shuffle=True, random_state=0).split(X_all))
    constant = [root_mean_squared_error(y_all[te], np.full(len(te), y_all[tr].mean())) for tr, te in folds]
    print(f"{name} ({len(y_all)} rows), predicting the mean: {np.mean(constant):.2f}")
    for label, search in searches().items():
        start = time.perf_counter()
        scores = [root_mean_squared_error(y_all[te], search.fit(X_all[tr], y_all[tr]).predict(X_all[te]))
                  for tr, te in folds]
        print(f"  {label:14s} RMSE {np.mean(scores):5.2f}  sd {np.std(scores):4.2f}"
              f"  {time.perf_counter() - start:5.1f} s")
```

```text
repairs (800 rows), predicting the mean: 26.86
  ridge          RMSE 11.85  sd 0.51    0.2 s
  random forest  RMSE  9.73  sd 0.43    7.1 s
  hist boosting  RMSE  8.63  sd 0.21    3.7 s
small, linear (120 rows), predicting the mean: 4.52
  ridge          RMSE  2.38  sd 0.29    0.1 s
  random forest  RMSE  3.00  sd 1.01    4.2 s
  hist boosting  RMSE  3.11  sd 0.82    2.1 s
curved, noisy (800 rows), predicting the mean: 4.01
  ridge          RMSE  3.97  sd 0.18    0.2 s
  random forest  RMSE  3.33  sd 0.27   12.7 s
  hist boosting  RMSE  2.83  sd 0.22    4.9 s
```

Boosting is clearly ahead on the repairs and on the curved data, by more than the spread between folds. On the small linear set, ridge wins and the two tree models are both worse and much less stable. Ridge is also far faster everywhere. The grids are small, so treat differences of a few hundredths as ties, and do not read the times as general: they depend on the machine, the settings and the data size. For the shop: use histogram boosting for time estimates, refit it on all the data with the chosen settings, constrain `parts` and `age` to be monotonic, report an interval, and flag jobs outside the training range.

## A tuning order, and when to use boosting

1. Make an honest split (by time or group if needed) and score a simple baseline.
2. Set the learning rate to 0.1 and let early stopping choose the number of trees.
3. Tune tree size: `max_leaf_nodes` or `max_depth`, and `min_samples_leaf`, with [random search](../regularization-and-hyperparameter-tuning/README.md#9-grid-search-and-random-search).
4. Try `l2_regularization`, `max_features` or `subsample`. For a last gain, lower the learning rate to 0.02 to 0.05 and allow more rounds.

| Boosting is a good first choice when | Think of something else when |
|---|---|
| the data is a table with thousands of rows or more | there are very few rows: try linear models and forests too |
| effects have steps, curves or interactions | a trend must continue beyond the data |
| columns mix numbers, categories and gaps | the relationship is close to linear and you want readable weights |
| you have time to tune a few settings | the input is images, audio or raw text: use [neural networks](../../deep-learning/neural-network-basics/README.md) |

These are tendencies. A forest with default settings is often close and needs less care, and only a comparison on your data settles it.

## Common mistakes

- **Choosing the number of trees on training error,** or from a random split of time-ordered or grouped rows.
- **Changing the learning rate or the library and keeping the other settings.** Defaults for tree shape, $\lambda$ and stopping differ.
- **Reading weighted-model outputs as probabilities,** or expecting a trend to continue outside the data.

## Why this matters for AI/ML

Much real data is tabular: transactions, sensor logs, customer records. Boosted trees are a standard strong model for risk scoring, demand forecasting and ranking on such data. They need no feature scaling, handle gaps and categories, and train quickly on a laptop, which makes them a demanding baseline for any deep model on tables. The gradients, second derivatives and Newton steps are the [optimization](../../math/calculus-and-optimization/newton-and-quasi-newton-methods/README.md) you already know, applied to predictions.

## Summary

Boosting builds a model as a start value plus many small trees, each fitted to the negative gradient of the loss at the current predictions. It mainly reduces bias, while a forest reduces variance. The learning rate, number of trees and tree size control overfitting, and early stopping picks the number of trees. Modern libraries use $G$ and $H$ with penalties to score splits, and histograms to do it fast. Check probabilities and intervals on fresh data, and compare with simpler models before you believe boosting is needed.

## Further reading

Free books, documentation and papers are listed in [resources.md](resources.md).

## Practice

- [Notebook](notebook.ipynb): the same ideas on the daily sales of an invented food truck.

  | Lesson section | Notebook section |
  |---|---|
  | 1, 4 and 5. Steps, gradients, regression | 1. The data, 2. Boosting by hand, 3. Other losses |
  | 2 and 6. Forests, rate, trees, depth | 4. Bias and variance, 5. Rate and rounds, 6. Splits in time, 7. Tree size |
  | 3, 5 and 7. AdaBoost, classes, second order | 8. Sold out, 9. Gain |
  | 8 to 10. Histograms, rare classes, intervals | 10. Categories and gaps, 11. Rare days, 12. Intervals |

- [Exercises](exercises/problems.md) (with [solutions](exercises/solutions.md)): ten problems, easy to harder.
- [Assignment](assignment.md): predict which table bookings will not show up.

---

[← Previous: Random Forests and Bagging](../random-forests-and-bagging/README.md) | [Next: Dimensionality Reduction →](../dimensionality-reduction/README.md)
