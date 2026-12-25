# KNN and Model Evaluation

**Course:** [Machine Learning](../README.md) · **Hands-on:** [notebook.ipynb](notebook.ipynb) · **Practice:** [exercises](exercises/problems.md), [assignment](assignment.md)

To decide whether an avocado is ripe, you could compare it with the most similar ones you have already cut open. That is the k-nearest neighbours method (KNN), and with $k = 1$ it gets every avocado it has already seen right, which tells you nothing about the next one. This topic builds KNN and then uses it to learn how any model is measured: with data held back from training, and with a score that matches what its mistakes cost.

## Learning goals

By the end of this topic you can:

- run KNN for classification and regression by hand, in NumPy and in scikit-learn;
- choose a distance, scale the features, and say what $k$ does;
- use training, validation and test sets and cross-validation, and report a score with its limits;
- find data leakage and prevent it;
- explain bias and variance of a prediction and see both in a simulation;
- choose among accuracy, precision, recall, F1, ROC AUC, MAE and RMSE, and compare with a baseline.

## Prerequisites

- [NumPy arrays](../../getting-started/python-basics/README.md#7-numpy-fast-arithmetic-on-arrays), and `fit`, `predict` and `score` from [Data Science Stack](../data-science-stack/README.md).
- [Length and the dot product](../../math/linear-algebra/vectors-and-matrices/README.md#2-length-and-the-dot-product).
- [Standard error](../../math/probability-and-statistics/hypothesis-testing-and-confidence-intervals/README.md#1-samples-statistics-and-standard-error), [bias and variance of an estimator](../../math/probability-and-statistics/estimation-and-mle/README.md#2-bias-variance-and-mean-squared-error) and [base rates](../../math/probability-and-statistics/bayesian-probability/README.md#2-base-rates-and-false-alarms).

## Outline

The model: [neighbours](#1-predict-from-the-nearest-neighbours), [distance and scaling](#2-distance-and-scaling), [choosing k](#3-k-ties-weights-and-cost). Honest measurement: [held-out data](#4-training-validation-and-test-sets), [cross-validation](#5-cross-validation), [leakage](#6-data-leakage), [bias and variance](#7-bias-and-variance). Scores: [the confusion matrix](#8-the-confusion-matrix-precision-and-recall), [thresholds and curves](#9-thresholds-roc-and-precision-recall-curves), [costs and baselines](#10-regression-metrics-costs-and-baselines). Then a [mini-project](#11-mini-project-finding-leaking-water-meters).

> [!NOTE]
> **Concept ownership.** This topic teaches nearest neighbours, data splits, cross-validation, data leakage, the bias-variance trade-off and evaluation metrics for the whole roadmap. Later topics recap them and link back (see the [ownership map](../../docs/design-notes.md)).

| Left for later | Where |
|---|---|
| Grid and random search, learning curves, nested cross-validation | [Regularization and Hyperparameter Tuning](../regularization-and-hyperparameter-tuning/README.md) |
| Resampling and class weights for rare classes | [Imbalanced Data](../imbalanced-data/README.md) |
| Scaling methods in depth | [Feature Engineering and Scaling](../feature-engineering-and-scaling/README.md) |
| Why distances behave oddly with many features | [Dimensionality Reduction](../dimensionality-reduction/README.md) |

## Key intuition

The code blocks build on each other, so run them from top to bottom in one session. All data here are invented.

| Term | Meaning |
|---|---|
| hyperparameter | a setting you choose before fitting, such as $k$ |
| generalization | how well a model does on new examples |
| fold | one of the equal parts that cross-validation cuts the data into |
| baseline | a very simple rule that a model has to beat |

### 1. Predict from the nearest neighbours

You have $n$ labelled examples, each with $p$ features and a target $y$. To predict for a new point, KNN finds the $k$ training examples closest to it. For **classification** the neighbours vote and the most common class wins. For **regression** the prediction $\hat y$ is the average of their targets. Fitting only stores the data.

Six avocados have a skin darkness from 0 to 10 and a weight in grams. The new one has darkness 8 and weight 200. Its straight-line distance to the second avocado, at $(3, 205)$, is $\sqrt{5^2 + 5^2} \approx 7.1$.

```python
import numpy as np
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

X = np.array([[2, 182], [3, 205], [2, 214], [7, 170], [8, 240], [9, 228]], float)
y = np.array(["unripe"] * 3 + ["ripe"] * 3)
days = np.array([6, 5, 7, 2, 0, 1], float)        # days until too soft
x_new = np.array([8.0, 200.0])

dist = np.sqrt(((X - x_new) ** 2).sum(axis=1))    # one distance per row of X
nearest = np.argsort(dist)[:3]                    # positions of the 3 smallest
print(dist.round(1))
print(y[nearest], days[nearest].mean())

clf = KNeighborsClassifier(n_neighbors=3).fit(X, y)
reg = KNeighborsRegressor(n_neighbors=3).fit(X, days)
print(clf.predict([x_new]), reg.predict([x_new]))
```

```text
[19.   7.1 15.2 30.  40.  28. ]
['unripe' 'unripe' 'unripe'] 6.0
['unripe'] [6.]
```

NumPy and scikit-learn agree: unripe, 6 days left. Yet the avocado is dark, like all the ripe ones. The next section explains what went wrong.

**Check yourself:** (1) With $k = 6$, what does the regression model predict for any avocado? (2) What does KNN learn during `fit`?

<details><summary>Answers</summary>

(1) The mean of all six targets, $21/6 = 3.5$ days. (2) No parameters. It keeps the training data, possibly arranged in a search structure.

</details>

### 2. Distance and scaling

"Closest" depends on how you measure. For two examples $a$ and $b$ with $p$ features:

```math
d_{\text{Euclidean}} = \sqrt{\sum_{j=1}^{p}(a_j - b_j)^2}, \qquad d_{\text{Manhattan}} = \sum_{j=1}^{p}\lvert a_j - b_j\rvert, \qquad d_{\text{cosine}} = 1 - \frac{a \cdot b}{\lVert a \rVert\,\lVert b \rVert}.
```

Euclidean distance is the length of $a - b$. Manhattan distance adds the gaps feature by feature, like walking a street grid. Cosine distance looks only at direction. From $(1, 1)$, the point $(10, 10)$ is far in Euclidean terms (12.7) but has cosine distance 0, while $(2, 0)$ is near (1.4) with cosine distance 0.29. Cosine suits word counts, where a long and a short text on one subject should match. In scikit-learn, set `metric="euclidean"` (the default behaves this way), `"manhattan"` or `"cosine"`.

Euclidean and Manhattan distance add up raw differences, so a feature measured in large numbers takes over. Weights differ by tens of grams and darkness by a few points, so weight decided the neighbours above. **Standardizing** replaces each value by (value minus column mean) divided by column standard deviation, which `StandardScaler` does.

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler().fit(X)         # learns each column's mean and spread
Z, z_new = scaler.transform(X), scaler.transform([x_new])[0]
dist = np.sqrt(((Z - z_new) ** 2).sum(axis=1))
nearest = np.argsort(dist)[:3]
print(dist.round(2))
print(y[nearest], days[nearest].mean())
```

```text
[2.19 1.73 2.14 1.28 1.64 1.2 ]
['ripe' 'ripe' 'ripe'] 1.0
```

The three neighbours are now all ripe. Scaling is a choice about how much each feature counts, and it gives them a comparable say. A useless feature gets that say too, so drop features you have no reason to use.

**Check yourself:** (1) Compute both the Euclidean and Manhattan distance between $(1, 2)$ and $(4, 6)$. (2) You record weight in kilograms instead of grams. Can the unscaled neighbours change?

<details><summary>Answers</summary>

(1) $5$ and $7$. (2) Yes. Weight differences shrink a thousandfold, so darkness would then dominate.

</details>

### 3. k, ties, weights and cost

A small $k$ follows every detail of the training data, including mislabelled or unusual points. A large $k$ averages over a wide area and can blur real structure. At $k = n$ with equal votes, every prediction is the most common class or the overall mean. You pick $k$ by measuring on data held back from training (sections 4 and 5).

![Three plots of the same ripe and unripe points over darkness and weight. With k = 1 the shaded regions are broken into many islands, with k = 15 there is one fairly smooth border, and with k = 135 the border is nearly a straight line.](assets/knn-boundaries.png)
*The regions each model predicts: small k draws islands around single points.*

With `weights="distance"`, each neighbour's vote counts $1/d$, so near ones matter more. A training point at distance 0 takes all the weight (several such points share it).

```python
x1 = np.array([[1.0], [-3.0], [4.0]])
labels = np.array(["ripe", "unripe", "unripe"])
for w in ["uniform", "distance"]:
    m = KNeighborsClassifier(n_neighbors=3, weights=w).fit(x1, labels)
    print(w, m.predict([[0.0]]), m.predict_proba([[0.0]]).round(2))
tie = KNeighborsClassifier(n_neighbors=2).fit(x1[:2], labels[:2])
print("tie:", tie.predict([[0.0]]), "classes:", tie.classes_)
```

```text
uniform ['unripe'] [[0.33 0.67]]
distance ['ripe'] [[0.63 0.37]]
tie: ['ripe'] classes: ['ripe' 'unripe']
```

The distances are 1, 3 and 4. Equal votes give unripe two to one; weighted, ripe has 1 against $1/3 + 1/4 \approx 0.58$. `predict_proba` reports each class's share of the votes, in the order of `classes_`.

A tied vote goes to the class that comes first in `classes_`, which is sorted order. With two classes and equal weights, an odd $k$ prevents vote ties; with three or more classes it does not. There is a second kind of tie: if neighbours number $k$ and $k + 1$ are equally far but labelled differently, the result depends on the order of the training rows.

KNN is cheap to fit and expensive to use. A brute-force search compares each new point with all $n$ rows across $p$ features, so the work grows with $n \times p$. Tree structures (KD-tree, ball tree) can skip many comparisons when there are few features, and **approximate nearest neighbour** methods give up exactness for speed on huge collections. With very many features, the nearest and farthest points also tend to be at similar distances, so "nearest" says less. [Dimensionality Reduction](../dimensionality-reduction/README.md) takes this up.

**Check yourself:** (1) Neighbours at distances 2 (class A), 4 and 4 (class B) use inverse-distance weights. Who wins? (2) Which gets slower as the training set grows, fitting or predicting?

<details><summary>Answers</summary>

(1) A has $1/2$ and B has $1/4 + 1/4 = 1/2$: a tie, so A wins by sorted order. (2) Both take longer, but the cost that hurts is predicting, which searches the data for every new point.

</details>

### 4. Training, validation and test sets

The **training error** is the share of mistakes on the data used for fitting. With $k = 1$, each training point is its own nearest neighbour, so the training error is zero (unless identical inputs carry different labels). What you want is the expected loss on new examples, also called the **risk**. Data that the model has not seen can estimate it.

| Set | Its job | How often you look |
|---|---|---|
| training | fit the model | freely |
| validation | compare choices such as $k$ | many times |
| test | estimate how the final choice generalizes | once, at the end |

Here are 600 invented avocados whose chance of being ripe rises with darkness, so some mistakes are unavoidable. `stratify` keeps the class shares equal across the parts. `make_pipeline` chains the scaler and the model, so that `fit` computes the means and spreads from the training rows only.

```python
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

def make_fruit(n, seed):
    rng = np.random.default_rng(seed)
    darkness, weight = rng.uniform(0, 10, n), rng.normal(205, 25, n)
    p_ripe = np.clip((darkness - 3) / 4, 0.05, 0.95)
    return np.column_stack([darkness, weight]), (rng.random(n) < p_ripe).astype(int)

X, y = make_fruit(600, seed=1)
X_rest, X_test, y_rest, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=0)
X_train, X_val, y_train, y_val = train_test_split(
    X_rest, y_rest, test_size=0.25, stratify=y_rest, random_state=0)   # 360, 120, 120

for k in [1, 5, 15, 45, 135]:
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(k)).fit(X_train, y_train)
    print(f"k={k:3d}  train {model.score(X_train, y_train):.3f}"
          f"  validation {model.score(X_val, y_val):.3f}")
```

```text
k=  1  train 1.000  validation 0.825
k=  5  train 0.908  validation 0.892
k= 15  train 0.889  validation 0.892
k= 45  train 0.889  validation 0.858
k=135  train 0.883  validation 0.858
```

`score` returns **accuracy**, the share of correct predictions. The model that looks perfect in training is the worst on validation. A large gap between the two columns signals **overfitting**: the model has learned accidents of its training set. A model too simple for the pattern scores poorly on both, which is **underfitting**.

The test set stays untouched here. If you look at a test score and then change anything because of it, the test set has become a second validation set and its score is optimistic.

**Check yourself:** (1) Why is the best validation score itself a little optimistic? (2) You tried ten values of $k$ on the test set. What is your test set now?

<details><summary>Answers</summary>

(1) You picked the highest of several noisy numbers, and part of its lead may be luck ([many tests](../../math/probability-and-statistics/hypothesis-testing-and-confidence-intervals/README.md#9-many-tests-and-effects-that-matter)). (2) A validation set. You need fresh data for an honest final score.

</details>

### 5. Cross-validation

One validation set of 120 rows is noisy, and those rows never help to train. **k-fold cross-validation** cuts the non-test data into equal folds (the number of folds has nothing to do with the number of neighbours). Each fold takes one turn as validation data while a fresh model is fitted on the others. You average the scores.

![Four grids showing which rows are used for training and validation in each split. K-fold takes consecutive blocks, stratified folds keep the class shares, group folds keep each group together, and time series splits always validate on rows that come after the training rows.](assets/split-schemes.png)
*Pick the scheme that imitates how new data will arrive.*

| Splitter | Use it when |
|---|---|
| `KFold(shuffle=True)` | rows are independent and in no meaningful order |
| `StratifiedKFold(shuffle=True)` | classification, so each fold has about the same class shares |
| `GroupKFold` | several rows share a source (patient, device, user) that will be new at prediction time |
| `TimeSeriesSplit` | rows are in time order and you predict the future |

```python
from sklearn.model_selection import StratifiedKFold, cross_val_score

folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
for k in [1, 5, 15, 45, 135]:
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(k))
    s = cross_val_score(model, X_rest, y_rest, cv=folds)
    print(f"k={k:3d}  mean {s.mean():.3f}  std {s.std():.3f}  folds {s.round(2)}")

final = make_pipeline(StandardScaler(), KNeighborsClassifier(15)).fit(X_rest, y_rest)
print("test accuracy of k = 15:", round(final.score(X_test, y_test), 3))
```

```text
k=  1  mean 0.815  std 0.029  folds [0.78 0.79 0.81 0.86 0.82]
k=  5  mean 0.865  std 0.035  folds [0.91 0.8  0.88 0.89 0.85]
k= 15  mean 0.879  std 0.034  folds [0.88 0.82 0.9  0.93 0.88]
k= 45  mean 0.873  std 0.028  folds [0.89 0.82 0.89 0.91 0.86]
k=135  mean 0.877  std 0.026  folds [0.89 0.83 0.91 0.9  0.86]
test accuracy of k = 15: 0.9
```

Read the spread along with the mean. Single folds vary by several points, so settings such as $k = 15$, $45$ and $135$ are too close to separate here. The five scores are not independent, because any two models share most of their training rows. The familiar formula "standard deviation over $\sqrt{5}$" therefore does not give a trustworthy standard error.

A k-fold mean estimates how well the **procedure** (scaling plus KNN with this $k$) does when trained on samples like yours, here about 80% of the rows passed in. It is not a measurement of the one model you will finally ship. So the last two lines of the block take $k = 15$ for its highest mean, refit it on all the non-test rows, and open the test set once.

With 120 test rows the [95% interval](../../math/probability-and-statistics/hypothesis-testing-and-confidence-intervals/README.md#6-confidence-intervals) is still several points wide on each side.

**Check yourself:** (1) With 5 folds and 6 values of $k$, how many models are fitted? (2) Ten photos were taken of each plant. Which splitter do you use to predict for new plants?

<details><summary>Answers</summary>

(1) 30, plus one final refit. (2) `GroupKFold` with the plant as the group. A random split would put photos of one plant on both sides.

</details>

### 6. Data leakage

**Data leakage** means that information unavailable at real prediction time reaches the model or the choices behind it. The score looks good and the model then disappoints. The usual leak is preprocessing fitted on all rows: scaling, filling gaps or selecting features before splitting.

Below, 2000 features are pure noise and the labels are coin flips, so no honest method can beat 50% in the long run. `SelectKBest` keeps the features that differ most between the classes.

```python
from sklearn.feature_selection import SelectKBest, f_classif

rng = np.random.default_rng(3)
noise, coin = rng.normal(size=(100, 2000)), rng.integers(0, 2, 100)
knn = KNeighborsClassifier(15)

picked = SelectKBest(f_classif, k=20).fit_transform(noise, coin)   # MISTAKE: all labels
print("select, then cross-validate:", cross_val_score(knn, picked, coin, cv=folds).mean().round(2))

pipe = make_pipeline(SelectKBest(f_classif, k=20), knn)
print("selection inside pipeline:  ", cross_val_score(pipe, noise, coin, cv=folds).mean().round(2))
```

```text
select, then cross-validate: 0.88
selection inside pipeline:   0.53
```

The first score is false, because the validation labels helped to choose the features. Inside a **pipeline**, every step is refitted on the training folds alone. Leaks from scaling are usually much smaller than this one, and the same habit removes them.

Repeated rows leak in another way, and a pipeline alone cannot help. If each row is stored three times, a random split puts copies on both sides, and 1-nearest-neighbour looks up the answer. In the notebook, random data with random labels then scores 0.97, against 0.48 when `GroupKFold` keeps the copies of a row together.

A third leak is a feature that is recorded after, or because of, the answer, such as "repair invoice number" when predicting faults. No splitter catches it. Ask of each feature whether you would have it at the moment of prediction.

**Check yourself:** (1) You fill missing values with the column mean of the whole table, then split. Is that leakage? (2) Would a test set drawn from the same duplicated table expose the problem?

<details><summary>Answers</summary>

(1) Yes. Test rows influenced a value used in training. Compute the mean on training rows, inside the pipeline. (2) No. The test rows have twins in training too.

</details>

### 7. Bias and variance

Suppose $y = f(x) + \varepsilon$, where $f$ is the true pattern and $\varepsilon$ is noise with mean 0 and variance $\sigma^2$. A model $\hat f$ is fitted to a random training set, so its prediction at a point $x_0$ is random too. Average over all training sets and over the noise in a new $y_0$, independent of the training data:

```math
E\big[(y_0 - \hat f(x_0))^2\big] = \underbrace{\sigma^2}_{\text{noise}} + \underbrace{\big(E[\hat f(x_0)] - f(x_0)\big)^2}_{\text{bias}^2} + \underbrace{\mathrm{Var}\big(\hat f(x_0)\big)}_{\text{variance}}.
```

This is the [estimator split](../../math/probability-and-statistics/estimation-and-mle/README.md#2-bias-variance-and-mean-squared-error) of $f(x_0)$ plus the noise no model can remove (exercise 8 proves it). **Bias** is how far the average prediction is from the truth. **Variance** is how much the prediction changes from one training set to another. The formula is for squared error; other losses do not split this neatly.

For KNN regression you can watch both. The simulation draws 1000 training sets of 80 points from $f(x) = \sin 1.5x$.

```python
def knn_1d(x_train, y_train, x0, k):
    order = np.argsort(np.abs(x0[:, None] - x_train[None, :]), axis=1)
    return y_train[order[:, :k]].mean(axis=1)

rng = np.random.default_rng(0)
x0, sigma = np.linspace(0.5, 5.5, 50), 0.4
for k in [1, 3, 9, 25, 80]:
    preds = []
    for _ in range(1000):                              # 1000 separate training sets
        x = rng.uniform(0, 6, 80)
        noisy = np.sin(1.5 * x) + rng.normal(0, sigma, 80)
        preds.append(knn_1d(x, noisy, x0, k))
    preds = np.array(preds)
    bias2 = ((preds.mean(axis=0) - np.sin(1.5 * x0)) ** 2).mean()
    var = preds.var(axis=0).mean()
    error = ((np.sin(1.5 * x0) + rng.normal(0, sigma, preds.shape) - preds) ** 2).mean()
    print(f"k={k:2d}  bias^2 {bias2:.3f}  variance {var:.3f}"
          f"  noise+bias^2+variance {sigma**2 + bias2 + var:.3f}  measured {error:.3f}")
```

```text
k= 1  bias^2 0.000  variance 0.164  noise+bias^2+variance 0.324  measured 0.323
k= 3  bias^2 0.000  variance 0.057  noise+bias^2+variance 0.217  measured 0.220
k= 9  bias^2 0.002  variance 0.024  noise+bias^2+variance 0.185  measured 0.186
k=25  bias^2 0.056  variance 0.022  noise+bias^2+variance 0.238  measured 0.236
k=80  bias^2 0.535  variance 0.008  noise+bias^2+variance 0.703  measured 0.700
```

![Left panel: eight fitted curves for k = 1 scatter widely around the true sine curve. Middle panel: eight curves for k = 25 stay close together but are flatter than the sine. Right panel: squared bias rises with k, variance falls, and their sum with the noise is lowest at a middle k.](assets/bias-variance.png)
*Small k gives scattered curves; large k gives similar curves that miss the shape.*

Raising $k$ lowers variance, since more noisy targets are averaged, and raises bias, since farther points are less like $x_0$. This is the **bias-variance trade-off**. The best $k$ depends on the noise, the amount of data and the shape of $f$, which is why you measure it. More data lets you use a larger $k$ and still stay local. In the figure, variance rises slightly near $k = 35$: training points fall at random places, so which part of the curve gets averaged also varies.

**Check yourself:** (1) At $k = 80$ the model always predicts the mean of its 80 targets. Why is the variance small but the error large? (2) Can any $k$ push the expected squared error below $\sigma^2$?

<details><summary>Answers</summary>

(1) An average of 80 values is stable, but it ignores $x_0$, so the bias is large. (2) No. The noise in the new observation is independent of everything the model learned.

</details>

### 8. The confusion matrix, precision and recall

A water company flags meters that may be leaking. The **positive** class is the one you are looking for, here "leak". A **confusion matrix** counts the four outcomes. Take 1000 meters of which 40 leak:

| | Flagged | Not flagged |
|---|---|---|
| **Leaking** | 30 true positives (TP) | 10 false negatives (FN) |
| **Fine** | 60 false positives (FP) | 900 true negatives (TN) |

Accuracy is $930/1000 = 0.93$. A rule that never flags anything scores $0.96$ and finds no leak. Accuracy fails on rare classes because the common class dominates it. Two other ratios are more useful here, and $F_1$ combines them:

```math
\text{precision} = \frac{TP}{TP + FP}, \qquad \text{recall} = \frac{TP}{TP + FN}, \qquad F_1 = \frac{2\,TP}{2\,TP + FP + FN}.
```

Precision asks how many flags were right: $30/90 = 0.33$. Recall asks how many leaks were found: $30/40 = 0.75$. $F_1$ is their harmonic mean, $60/130 = 0.46$, which stays low if either one is low. Precision depends on the [base rate](../../math/probability-and-statistics/bayesian-probability/README.md#2-base-rates-and-false-alarms), so report the share of positives with it.

```python
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)

actual = np.repeat([1, 1, 0, 0], [30, 10, 60, 900])     # 1 means leaking
flag = np.repeat([1, 0, 1, 0], [30, 10, 60, 900])
print(confusion_matrix(actual, flag))                   # rows actual, columns predicted
for metric in [accuracy_score, precision_score, recall_score, f1_score]:
    print(f"{metric.__name__:16s}{metric(actual, flag):.3f}")
print("macro F1        ", round(f1_score(actual, flag, average="macro"), 3))

never = np.zeros_like(actual)
print(precision_score(actual, never, zero_division=0.0), f1_score(actual, never))
```

```text
[[900  60]
 [ 10  30]]
accuracy_score  0.930
precision_score 0.333
recall_score    0.750
f1_score        0.462
macro F1         0.712
0.0 0.0
```

scikit-learn sorts the classes, so for labels 0 and 1 the matrix reads `[[TN, FP], [FN, TP]]`, not the order of the table above. **Macro averaging** computes a score for each class and takes their plain mean, so a rare class weighs as much as a common one.

When nothing is flagged, precision is $0/0$. By default scikit-learn returns 0 and warns (`UndefinedMetricWarning`); `zero_division` sets the value and silences the warning. $F_1$ is 0 here without a warning, since its denominator counts the 40 missed leaks. It is undefined only when neither the labels nor the predictions contain a positive.

**Check yourself:** (1) TP 8, FP 2, FN 8. Compute precision and recall. (2) How do you get recall 1 with no effort, and what happens to precision?

<details><summary>Answers</summary>

(1) $0.8$ and $0.5$. (2) Flag everything. Precision falls to the share of positives.

</details>

### 9. Thresholds, ROC and precision-recall curves

Most classifiers give a **score** before a yes or no. For KNN it is the share of neighbours that are positive. You flag a case when its score reaches a **threshold**; lowering it catches more positives and raises more false alarms.

The **ROC curve** plots, for every threshold, the **true positive rate** (recall) against the **false positive rate** $FP/(FP + TN)$. **AUC** is the [area under it](../../math/calculus-and-optimization/integrals/README.md#auc-is-an-integral). It equals the chance that a random positive gets a higher score than a random negative, counting a tie as one half. So $1$ is a perfect ranking and $0.5$ is no better than random.

```python
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

actual10 = np.array([1, 1, 0, 1, 0, 0, 1, 0, 0, 0])
score10 = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.2, 0.1])
fpr, tpr, thresholds = roc_curve(actual10, score10)
print("threshold", thresholds)
print("FPR      ", fpr.round(2))
print("TPR      ", tpr)

diff = score10[actual10 == 1][:, None] - score10[actual10 == 0][None, :]   # all 24 pairs
print(((diff > 0) + 0.5 * (diff == 0)).mean(), roc_auc_score(actual10, score10))
print("average precision:", round(average_precision_score(actual10, score10), 3))
```

```text
threshold [inf 0.9 0.8 0.7 0.6 0.4 0.3 0.2 0.1]
FPR       [0.   0.   0.   0.17 0.17 0.5  0.5  0.83 1.  ]
TPR       [0.   0.25 0.5  0.5  0.75 0.75 1.   1.   1.  ]
0.8333333333333334 0.8333333333333334
average precision: 0.83
```

`roc_curve` takes its thresholds from the scores themselves, highest first, with "positive" meaning score at or above the threshold. It adds `inf` at the start, the point where nothing is flagged. By default (`drop_intermediate=True`) it also drops points in the middle of a straight stretch, which changes neither the drawn curve nor the area. That is why some scores are missing from the list.

A **precision-recall curve** plots precision against recall over the thresholds. It ignores true negatives, so it shows more clearly how many alarms are false when positives are rare. A random ranking scores about the share of positives. `average_precision_score` summarizes the curve, weighting each precision by the gain in recall.

![Left: a ROC curve bending well above the diagonal of random ranking. Right: the precision-recall curve of the same scores, falling from high precision and ending far lower, with a dashed line at the share of positives.](assets/roc-pr.png)
*The same scores: the ROC view looks comfortable, the precision-recall view shows the false alarms.*

AUC judges the ordering only. It does not say which threshold to use, or whether a score of 0.8 means an 80% chance. KNN's `predict` picks the majority class, which for two classes means a share above $0.5$. Nothing makes that the right threshold for your problem. Choose it on validation data, never on the test set.

**Check yourself:** (1) You square every score in `score10`. Does the AUC change? (2) A model gives every case the same score. What is its AUC?

<details><summary>Answers</summary>

(1) No. Squaring non-negative numbers keeps their order. (2) $0.5$, since every pair is a tie.

</details>

### 10. Regression metrics, costs and baselines

For numeric targets, **MAE** is the mean of $`\lvert y_i - \hat y_i\rvert`$, **RMSE** is the square root of the mean of $(y_i - \hat y_i)^2$, and **R squared** is 1 minus the model's sum of squared errors divided by that of always predicting the mean of the scored targets. MAE and RMSE are in the units of $y$, and RMSE punishes large misses more. R squared is 1 for perfect predictions and negative when the model does worse than that mean ([Linear Regression](../linear-regression/README.md) says more).

For targets $2, 4, 6, 8$ and predictions $3, 4, 5, 12$ the misses are $1, 0, 1, 4$. MAE is $6/4 = 1.5$, RMSE is $\sqrt{18/4} \approx 2.12$, and R squared is $1 - 18/20 = 0.1$. scikit-learn calls them `mean_absolute_error`, `root_mean_squared_error` and `r2_score`.

Choose the metric from what a mistake costs, before you compare models.

| Situation | What hurts | Look at |
|---|---|---|
| Classes about balanced, mistakes equally bad | any error | accuracy |
| Screening for something serious | misses | recall, at a precision you can live with |
| Each alarm costs staff time | false alarms | precision, at a recall you need |
| Ranking cases for a limited team | wrong order | ROC AUC, average precision |
| You know the price of each mistake | total cost | $\text{cost} = c_{FP} \cdot FP + c_{FN} \cdot FN$ |
| A large miss is much worse than several small ones | big errors | RMSE rather than MAE |

If a missed leak costs 10 times a wasted visit, the detector of section 8 costs $60 + 10 \times 10 = 160$ visits' worth, and the silent rule costs $10 \times 40 = 400$. The model with lower accuracy is far cheaper.

Always report a **baseline** next to the model. `DummyClassifier` predicts from the class shares alone and ignores the features; `DummyRegressor` predicts the training mean by default. A model that barely beats them has found little.

**Check yourself:** (1) Errors are 1, 1, 1 and 9. Compute MAE and RMSE. (2) 2% of cases are positive. What accuracy does the most-frequent baseline reach?

<details><summary>Answers</summary>

(1) MAE $3$; RMSE $\sqrt{84/4} = \sqrt{21} \approx 4.58$. (2) $0.98$.

</details>

### 11. Mini-project: finding leaking water meters

Put it together. Each meter has a night flow, a daily use and a pipe age; a few percent leak. A visit costs 1 and a missed leak costs 10. The plan: set the test data aside, choose $k$ by cross-validation, choose the threshold from **out-of-fold** scores (each row scored by the model that did not train on it), then test once.

```python
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import cross_val_predict

rng = np.random.default_rng(11)
leak = (rng.random(3000) < 0.06).astype(int)
night = rng.gamma(2, 3, 3000) + leak * rng.gamma(3, 5, 3000)     # litres per hour
daily = rng.normal(350, 90, 3000) + leak * rng.normal(90, 60, 3000)
age = rng.uniform(0, 40, 3000) + 5 * leak
meters = np.column_stack([night, daily, age])
X_tr, X_te, y_tr, y_te = train_test_split(
    meters, leak, test_size=0.25, stratify=leak, random_state=0)

def knn_pipe(k):
    return make_pipeline(StandardScaler(), KNeighborsClassifier(k))

results = {}
for k in [5, 15, 45, 135, 405]:
    results[k] = cross_val_score(knn_pipe(k), X_tr, y_tr, cv=folds,
                                 scoring="average_precision").mean()
    print(f"k={k:3d}  average precision {results[k]:.3f}")
best_k = max(results, key=results.get)

oof = cross_val_predict(knn_pipe(best_k), X_tr, y_tr, cv=folds,
                        method="predict_proba")[:, 1]

def cost(actual, flag):
    return int(((flag == 1) & (actual == 0)).sum() + 10 * ((flag == 0) & (actual == 1)).sum())

threshold = min(np.unique(oof), key=lambda t: cost(y_tr, (oof >= t).astype(int)))
print("k =", best_k, " threshold =", round(float(threshold), 3))

model = knn_pipe(best_k).fit(X_tr, y_tr)         # every choice is fixed: open the test set
flags = (model.predict_proba(X_te)[:, 1] >= threshold).astype(int)
dummy = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
for name, pred in [("baseline", dummy.predict(X_te)),
                   ("KNN at 0.5", model.predict(X_te)), ("KNN tuned", flags)]:
    print(f"{name:11s} accuracy {accuracy_score(y_te, pred):.3f}"
          f"  precision {precision_score(y_te, pred, zero_division=0.0):.2f}"
          f"  recall {recall_score(y_te, pred):.2f}  cost {cost(y_te, pred)}")
print("leaks in test set:", y_te.sum(), "of", len(y_te))
```

```text
k=  5  average precision 0.601
k= 15  average precision 0.690
k= 45  average precision 0.730
k=135  average precision 0.745
k=405  average precision 0.730
k = 135  threshold = 0.074
baseline    accuracy 0.941  precision 0.00  recall 0.00  cost 440
KNN at 0.5  accuracy 0.956  precision 1.00  recall 0.25  cost 330
KNN tuned   accuracy 0.901  precision 0.36  recall 0.89  cost 119
leaks in test set: 44 of 750
```

The threshold chosen for cost gives up accuracy and precision to find more leaks, and it is the cheapest of the three. Only 44 test meters leak, so recall could easily move by several points on another sample. To put an interval on any of these numbers, [bootstrap](../../math/probability-and-statistics/hypothesis-testing-and-confidence-intervals/README.md#10-testing-by-simulation) the test rows.

## Common mistakes

- **Reporting the training score.** It measures memory.
- **Calling `fit_transform` before splitting.** Put preprocessing in a pipeline and pass the pipeline to cross-validation.
- **Using the test set to choose.** This includes picking a threshold or a metric after seeing test results.
- **Splitting rows when the unit is a group or a time.** Ask what will be new when the model is used.
- **Forgetting to shuffle.** An integer `cv` makes unshuffled folds (stratified for classifiers), which mislead if the rows are sorted by date or source.
- **Reading `predict_proba` from KNN as a precise probability.** With $k = 5$ it can only take six values.

## Why this matters for AI/ML

Retrieval systems turn texts or images into vectors and look up the nearest ones, often by cosine similarity and with approximate search, which you meet again in [retrieval-augmented generation](../../deep-learning/retrieval-augmented-generation/README.md).

The evaluation habits apply to every later model. A tree ensemble and a neural network use the same splits, leakage rules and metrics. For large language models, leakage returns as benchmark questions that appear in the training text.

After release, the data drifts. When the share of positives changes, precision changes with it, so teams keep measuring ([MLOps](../../deep-learning/mlops/README.md)). A code test and a model evaluation also answer [different questions](../../software-engineering/testing-and-debugging/README.md#testing-code-is-not-evaluating-a-model).

## Summary

KNN predicts from the $k$ closest training examples, so the distance, the feature scales and $k$ decide what it says. Training error cannot judge it: fit on training data, choose on validation data or by cross-validation, and use the test set once. Keep every learned step inside the training folds, and keep groups and time order intact. Expected squared error splits into noise, squared bias and variance. Pick metrics from the cost of mistakes and compare with a baseline. Next comes [Linear Regression](../linear-regression/README.md).

## Further reading

Free books, documentation and papers are listed in [resources.md](resources.md).

## Practice

- [Notebook](notebook.ipynb): run and extend the ideas on this page.

  | Lesson section | Notebook section |
  |---|---|
  | 1 to 3. KNN | 1. KNN from scratch, 2. Distances and scaling, 3. Weights and cost |
  | 4 to 6. Splits, cross-validation, leakage | 4. How noisy is one split, 5. Folds and groups, 6. Time order, 7. Scaling leaks |
  | 7. Bias and variance | 8. The trade-off and the training size |
  | 8 to 11. Metrics | 9. Base rates, 10. ROC by hand, 11. Costs and thresholds, 12. Three classes, 13. Regression scores |

- [Exercises](exercises/problems.md) (with [solutions](exercises/solutions.md)): ten problems, easy to harder.
- [Assignment](assignment.md): evaluate a fault detector for rental scooters without fooling yourself.

---

[← Previous: Data Science Stack](../data-science-stack/README.md) | [Next: Linear Regression →](../linear-regression/README.md)
