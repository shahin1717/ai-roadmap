# Dimensionality Reduction

**Course:** [Machine Learning](../README.md) · **Hands-on:** [notebook.ipynb](notebook.ipynb) · **Practice:** [exercises](exercises/problems.md), [assignment](assignment.md)

A camera at a fish farm measures the width of every passing fish at 60 places from nose to tail. That is 60 numbers per fish, yet most of what differs between two fish is how long they are and how well fed they are. Dimensionality reduction finds a few numbers that keep most of what many columns say. You can then plot the data, run slower models faster, and notice rows that do not fit the usual pattern.

## Learning goals

By the end of this topic you can:

- compute principal component analysis (PCA) by hand on a few 2D points, and explain why it uses eigenvectors of the covariance matrix;
- run PCA with NumPy and scikit-learn, and get the same answer up to the signs;
- choose the number of components and decide whether to standardize, using evidence from your task;
- fit PCA inside a pipeline, rebuild rows, and find odd rows by their reconstruction error;
- say when PCA throws away what you need;
- read a t-SNE map without believing its cluster sizes, gaps or apparent groups.

## Prerequisites

- [Eigenvalues and Eigenvectors](../../math/linear-algebra/eigenvalues-and-eigenvectors/README.md#2-diagonalization-symmetric-matrices-and-positive-definiteness) and [PCA from the SVD](../../math/linear-algebra/singular-value-decomposition/README.md#6-pca-from-the-svd), where the singular value decomposition (SVD) is taught.
- [The covariance matrix](../../math/probability-and-statistics/expectation-variance-and-covariance/README.md#7-the-covariance-matrix), [projection onto a line](../../math/linear-algebra/projections-and-least-squares/README.md#1-projection-onto-a-line), and Python 3.10 or newer with NumPy, pandas, SciPy, scikit-learn and Matplotlib.
- [Distances and scaling](../knn-and-model-evaluation/README.md#2-distance-and-scaling), [cross-validation and leakage](../knn-and-model-evaluation/README.md#5-cross-validation), and [pipelines](../data-science-stack/README.md#7-pipelines-and-mixed-columns).

## Outline

PCA: [why fewer columns](#1-why-use-fewer-columns), [by hand](#2-pca-by-hand), [why eigenvectors](#3-why-the-top-eigenvector-wins), [in code](#4-pca-through-the-svd-and-scikit-learn), [how many](#5-how-many-components), [scaling and loadings](#6-standardizing-loadings-and-whitening), [pipelines](#7-pca-inside-a-pipeline), [limits](#8-when-pca-does-not-help), [odd rows](#9-rebuilding-rows-and-finding-odd-ones), [other data](#10-sparse-counts-big-data-and-curves). Maps: [t-SNE and UMAP](#11-t-sne-and-umap-maps-of-neighbours). Then a [mini-project](#mini-project-three-numbers-per-fish).

> [!NOTE]
> **Concept ownership.** This topic teaches PCA, t-SNE and UMAP. Eigenvectors, the SVD and covariance are recapped and linked (see the [ownership map](../../docs/design-notes.md)).

| Left for later | Where |
|---|---|
| Finding groups in data | [Clustering](../clustering/README.md) |
| Modelling how dense the data is, and spotting novelty that way | [Density estimation and GMM](../density-estimation-and-gmm/README.md) |
| Kernels in full | [Support vector machines](../support-vector-machines/README.md#5-the-kernel-trick) |
| Nonlinear compression learned by neural networks (autoencoders) | [Deep learning](../../deep-learning/README.md) |

## Key intuition

Picture a thin pancake of points floating in a room: three coordinates per point, but two directions within the pancake say nearly everything. PCA finds them.

| Word | Meaning |
|---|---|
| dimension | the number of columns (features) $p$; rows are the $n$ examples |
| principal component | a direction of length 1 in feature space; PC1 has the most variance, PC2 the most of what is left |
| score | an example's coordinate along a component |
| loading | the weight of one original feature in a component |
| reconstruction | the row rebuilt from its scores; its error is what was lost |

All the data on this page is invented. Run the Python blocks in order in one session.

### 1. Why use fewer columns

You can **plot** two or three columns but not sixty. Models and distance searches run **faster** and store less. Some **noise** can be left behind. **Correlated** columns, which repeat each other and make [weights unstable](../linear-regression/README.md#6-reading-the-coefficients), merge into one. The price is information: whatever you drop is gone, and "0.4 length plus 0.5 weight" is harder to explain than "length".
There are two routes. **Feature selection** keeps some of the original columns and drops the rest, so meanings survive ([covered here](../feature-engineering-and-scaling/README.md#5-does-a-feature-help-and-which-ones-to-keep)). **Feature extraction**, the subject of this page, builds new columns out of all the old ones.

Many columns also hurt anything based on distance. In high dimensions, random points are all roughly equally far apart, which is one face of the **curse of dimensionality**. Below, one point looks for its nearest and farthest neighbour among 1000 others:

```python
import numpy as np

rng = np.random.default_rng(0)
for p in [2, 10, 100, 1000]:
    independent = rng.uniform(size=(1001, p))                    # every column on its own
    hidden = rng.normal(size=(1001, 3)) @ rng.normal(size=(3, p))     # p columns from 3 numbers
    hidden += 0.1 * rng.normal(size=(1001, p))                        # plus a little noise
    distances = [np.linalg.norm(X[1:] - X[0], axis=1) for X in (independent, hidden)]
    ratios = [d.min() / d.max() for d in distances]
    print(f"p = {p:4d}  nearest / farthest: independent {ratios[0]:.2f}, from 3 numbers {ratios[1]:.2f}")
```

```text
p =    2  nearest / farthest: independent 0.01, from 3 numbers 0.01
p =   10  nearest / farthest: independent 0.33, from 3 numbers 0.03
p =  100  nearest / farthest: independent 0.71, from 3 numbers 0.09
p = 1000  nearest / farthest: independent 0.88, from 3 numbers 0.05
```

At a ratio near 1, the word "nearest" tells you little. Independent columns drift toward that. Columns driven by three hidden numbers stay far from it however many there are. Real data is often closer to the second case, and then reduction works well.

**Check yourself:** (1) Is "keep length and weight, drop the rest" selection or extraction? (2) Why did the second column of ratios stay small?

<details><summary>Answers</summary>

(1) Selection. (2) The points lie close to a 3D flat inside the large space, so their distances behave like distances in 3D.
</details>

### 2. PCA by hand

Five fish, each with a length and a girth (distance around the body) in cm: $(25, 18)$, $(27, 14)$, $(30, 18)$, $(35, 18)$, $(33, 22)$.

First centre the data. The mean is $(30, 18)$, and subtracting it leaves $(-5, 0)$, $(-3, -4)$, $(0, 0)$, $(5, 0)$ and $(3, 4)$. Call this table $X_c$. Next comes the covariance matrix: divide the sums of squares and products by $n - 1 = 4$. The squared lengths add to $25 + 9 + 0 + 25 + 9 = 68$, the squared girths to $32$, and the products to $24$:

```math
C = \frac{1}{n-1} X_c^\top X_c = \begin{pmatrix} 17 & 6 \\ 6 & 8 \end{pmatrix}.
```

The [eigenvalues](../../math/linear-algebra/eigenvalues-and-eigenvectors/README.md#1-eigenvalues-and-eigenvectors) of $C$ are 20 and 5, with eigenvectors $`v_1 = (2, 1)/\sqrt5`$ and $`v_2 = (-1, 2)/\sqrt5`$. Check the first: $C (2, 1) = (40, 20) = 20 \cdot (2, 1)$. So PC1 points along "2 cm longer goes with 1 cm thicker", and the variance along it is 20.

The **score** of a fish is the dot product of its centred row with $v_1$. For $(-5, 0)$ it is $-10/\sqrt5 = -4.47$. The five scores are $-4.47, -4.47, 0, 4.47, 4.47$: one number per fish instead of two.

To **reconstruct** a fish, take the mean plus score times direction, $\hat x = \bar x + z v_1$. The first fish becomes $(30, 18) - 2 \cdot (2, 1) = (26, 16)$ instead of $(25, 18)$. It is off by $(-1, 2)$, a squared error of 5.

![Five points around their mean, arrows for PC1 and PC2, and dashed lines from four of the points to their rebuilt positions on the PC1 line.](assets/pca-by-hand.png)

*Keeping one score moves each fish to the nearest point on the PC1 line.*

**Check yourself:** (1) What is the score of a new fish with length 34 and girth 20? (2) What fraction of the total variance does PC1 keep?

<details><summary>Answers</summary>

(1) Centred it is $(4, 2)$, so the score is $(8 + 2)/\sqrt5 = 4.47$. It sits exactly on the line. (2) $20 / (20 + 5) = 0.8$, or 80%.
</details>

### 3. Why the top eigenvector wins

Which direction $u$ of length 1 gives scores with the most variance? The scores are $z_i = u \cdot (x_i - \bar x)$, their mean is zero, and by the [covariance rule](../../math/probability-and-statistics/expectation-variance-and-covariance/README.md#7-the-covariance-matrix) their variance is $u^\top C u$.

$C$ is symmetric, so it has perpendicular unit eigenvectors $v_1, \dots, v_p$ with $`\lambda_1 \ge \lambda_2 \ge \dots \ge 0`$. Write $u$ in that basis, $`u = a_1 v_1 + \dots + a_p v_p`$. Length 1 means $\sum a_j^2 = 1$. The cross terms vanish because the eigenvectors are perpendicular, so

```math
u^\top C u = \sum_{j=1}^{p} \lambda_j a_j^2 \;\le\; \lambda_1 \sum_{j=1}^{p} a_j^2 = \lambda_1.
```

The variance is a weighted average of the eigenvalues. It is largest when all the weight sits on $\lambda_1$, that is $u = v_1$. Among directions perpendicular to $v_1$ we have $a_1 = 0$, and the same argument picks $v_2$, and so on. ([Lagrange multipliers](../../math/calculus-and-optimization/constrained-optimization-and-kkt/README.md#3-lagrange-multipliers-equality-constraints) lead to the same equation, $C u = \lambda u$.)

The same direction also loses the least. The score times $u$ is the [projection](../../math/linear-algebra/projections-and-least-squares/README.md#1-projection-onto-a-line) of the centred row onto $u$, and the error is perpendicular to it. Pythagoras gives, for each row,

```math
\lVert x_i - \bar x \rVert^2 = z_i^2 + \lVert x_i - \hat x_i \rVert^2.
```

Sum over the rows. The left side does not depend on $u$, so making the $z_i^2$ large is the same as making the errors small. With $k$ components the total squared error is $(n-1)$ times the sum of the eigenvalues you dropped. In section 2 that is $4 \times 5 = 20$. This is not the [regression line](../linear-regression/README.md#1-one-feature-a-line-and-its-cost), which measures errors vertically, in the target only.

**Check yourself:** (1) $C$ has eigenvalues 9, 4 and 1. How much variance do two components keep? (2) If $\lambda_1 = \lambda_2$, is PC1 unique?

<details><summary>Answers</summary>

(1) $13$ of $14$, about 93%. (2) No. Every direction in their plane has the same variance, so the computer picks one more or less arbitrarily.
</details>

### 4. PCA through the SVD and scikit-learn

Libraries usually avoid forming $C$ and take the thin [SVD](../../math/linear-algebra/singular-value-decomposition/README.md#6-pca-from-the-svd) $`X_c = U \Sigma V^\top`$. The components are the rows of $`V^\top`$, the variances are $\sigma_j^2/(n-1)$ and the scores are $U\Sigma$. Here are 300 invented trout with five measurements:

```python
import pandas as pd


def make_trout(n=300, seed=7):
    rng = np.random.default_rng(seed)
    length = rng.normal(32, 4, n)
    plump = rng.normal(0, 1, n)                        # how well fed; never recorded
    girth = 0.55 * length + 1.6 * plump + rng.normal(0, 0.5, n)
    depth = 0.24 * length + 0.7 * plump + rng.normal(0, 0.25, n)
    head = 0.22 * length + rng.normal(0, 0.3, n)
    weight = 0.012 * length**3 * (1 + 0.1 * plump) + rng.normal(0, 12, n)
    return pd.DataFrame(dict(length_cm=length, girth_cm=girth, depth_cm=depth,
                             head_cm=head, weight_g=weight)).round(1)


trout = make_trout()
mean = trout.to_numpy().mean(axis=0)
U, sigma, Vt = np.linalg.svd(trout.to_numpy() - mean, full_matrices=False)
directions, variances = Vt[:2], sigma[:2] ** 2 / (len(trout) - 1)
scores = U[:, :2] * sigma[:2]

from sklearn.decomposition import PCA

pca = PCA(n_components=2).fit(trout)
print("variances", variances.round(2), pca.explained_variance_.round(2))
flip = np.sign((directions * pca.components_).sum(axis=1))
print("signs that differ:", flip)
print("same scores after flipping:", np.allclose(scores * flip, pca.transform(trout)))
```

```text
variances [1.734262e+04 2.160000e+00] [1.734262e+04 2.160000e+00]
signs that differ: [-1. -1.]
same scores after flipping: True
```

The signs can differ because $v$ and $-v$ describe the same line: $C(-v) = \lambda(-v)$. Flip a component and its scores flip with it, and the reconstruction is unchanged. scikit-learn 1.5 and later makes the largest entry (by size) of each component positive. That is only a convention, so never read meaning into a sign, and compare results from two tools only after aligning them.

`PCA` subtracts the mean for you (`mean_`) but does **not** rescale. The default `svd_solver="auto"` picks a method from the shape of the data: an eigendecomposition of $C$ when rows far outnumber a modest number of columns, a full SVD for small problems, and a faster approximate (randomized) SVD for large ones when you ask for few components.

**Check yourself:** (1) What shape is `pca.components_` here? (2) Your plot is the mirror image of a colleague's. Is one of you wrong?

<details><summary>Answers</summary>

(1) $2 \times 5$: one row per component, one column per feature. (2) No. Signs are arbitrary.
</details>

### 5. How many components

`explained_variance_ratio_` is each eigenvalue divided by the sum of all of them. Now use the camera data: 60 widths per fish. The target `premium` marks well-fed fish.

```python
def make_profiles(n=2000, seed=11):
    rng = np.random.default_rng(seed)
    s = np.linspace(0.02, 0.98, 60)                            # positions from nose to tail
    length, plump, hump = rng.normal(32, 4, n), rng.normal(0, 1, n), rng.normal(0, 1, n)
    shape = (0.24 * np.sin(np.pi * s) ** 0.7
             + np.outer(plump, 0.02 * np.exp(-((s - 0.4) / 0.15) ** 2))     # belly
             + np.outer(hump, 0.012 * np.exp(-((s - 0.85) / 0.1) ** 2)))    # tail
    X = length[:, None] * shape + rng.normal(0, 0.45, (n, 60))              # cm, with noise
    premium = (plump + rng.normal(0, 0.25, n) > 0.4).astype(int)
    return X, premium


X, premium = make_profiles()
ratio = PCA().fit(X).explained_variance_ratio_
print("each     ", ratio[:5].round(3))
print("running  ", ratio.cumsum()[:5].round(3))
print("components needed for 95%:", PCA(n_components=0.95).fit(X).n_components_)
```

```text
each      [0.702 0.05  0.018 0.005 0.005]
running   [0.702 0.751 0.77  0.775 0.78 ]
components needed for 95%: 45
```

The first three components stand out and the rest are small and nearly equal, which is what noise looks like. A **scree plot** shows the ratios in order, and you look for the **elbow** where the steep part ends.

Treat a **variance threshold** such as 95% as a habit that needs checking. Here it keeps dozens of noise components, because noise adds up to a large share. In other data, 95% can drop the one small direction you care about.

If the components feed a model, let the model decide. Cross-validate the whole pipeline for several values of $k$. For compression alone, check the reconstruction error on rows PCA has not seen. A third tool is `PCA.score`, the average log-likelihood of held-out rows under a probabilistic version of PCA (higher is better):

```python
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline

kept, held = train_test_split(X, test_size=0.25, random_state=0)
for k in [1, 2, 3, 5, 20, 60]:
    p = PCA(n_components=k).fit(kept)
    error = np.mean((held - p.inverse_transform(p.transform(held))) ** 2)
    model = make_pipeline(PCA(n_components=k), KNeighborsClassifier(15))
    accuracy = cross_val_score(model, X, premium, cv=5).mean()
    likelihood = cross_val_score(PCA(n_components=k), X, cv=5).mean()
    print(f"k={k:2d}  rebuild error {error:.3f}  accuracy {accuracy:.3f}  log-likelihood {likelihood:.2f}")
```

```text
k= 1  rebuild error 0.249  accuracy 0.647  log-likelihood -46.52
k= 2  rebuild error 0.208  accuracy 0.818  log-likelihood -42.88
k= 3  rebuild error 0.193  accuracy 0.860  log-likelihood -41.96
k= 5  rebuild error 0.186  accuracy 0.857  log-likelihood -42.01
k=20  rebuild error 0.136  accuracy 0.846  log-likelihood -42.30
k=60  rebuild error 0.000  accuracy 0.834  log-likelihood -42.52
```

![Three panels: variance shares drop sharply for three components and then stay flat; rebuild error keeps falling to zero at 60; accuracy peaks at about 3 components.](assets/choosing-k.png)

*Three components is where the scree plot bends, and where accuracy and likelihood peak.*

The reconstruction error never turns back up, not even on new rows: each row's own values are used to compute its scores, so more components always copy it better. Look for where the fall slows, not for a minimum. About a third of the fish are premium, so always answering "no" would score 0.65.

**Check yourself:** (1) Ratios are 0.60, 0.25, 0.10, 0.05. How many components reach 90%? (2) Why is the rebuild error zero at $k = 60$?

<details><summary>Answers</summary>

(1) Three (0.95; two give 0.85). (2) Sixty perpendicular directions span the whole space, so nothing is dropped. It is a change of coordinates.
</details>

### 6. Standardizing, loadings and whitening

PCA chases variance, and variance depends on units. In the trout table, weight in grams varies far more than any length in cm:

```python
from sklearn.preprocessing import StandardScaler

Z = StandardScaler().fit_transform(trout)
in_kg = trout.assign(weight_g=trout["weight_g"] / 1000)
for name, table in [("grams", trout), ("kilograms", in_kg), ("standardized", Z)]:
    p = PCA().fit(table)
    print(f"{name:12s} shares {p.explained_variance_ratio_[:2].round(3)}  PC1 {p.components_[0].round(2)}")
print("standardized PC2", PCA().fit(Z).components_[1].round(2))
```

```text
grams        shares [1. 0.]  PC1 [0.03 0.02 0.01 0.01 1.  ]
kilograms    shares [0.896 0.096]  PC1 [0.82 0.5  0.23 0.18 0.03]
standardized shares [0.88 0.09]  PC1 [0.45 0.44 0.44 0.43 0.47]
standardized PC2 [ 0.41 -0.51 -0.51  0.56  0.05]
```

In grams, PC1 is weight and nothing else. In kilograms, weight almost drops out of it. After [standardizing](../feature-engineering-and-scaling/README.md#6-scaling-three-ways-and-who-needs-it), PC1 takes all five measurements about equally (overall **size**), and PC2 sets girth and depth against length and head (**shape**: slender versus plump). Standardize when columns have different units. Keep raw values when they share a unit and their spread is meaningful, as the 60 widths do: standardizing would make a noisy tail position count as much as the belly.

Read **loadings** with care. The word is used for the entries of `components_`, and also for those entries multiplied by $\sqrt{\lambda_j}$, which for standardized data are (almost exactly) correlations between feature and score. Check which one a tool prints. Signs are arbitrary, correlated features share the weight, and a component is a summary, not a discovered cause. Later components can wobble too. Over 200 [bootstrap](../../math/probability-and-statistics/hypothesis-testing-and-confidence-intervals/README.md#10-testing-by-simulation) resamples of the trout, 95% of refits kept PC1 within 1 degree and PC2 within 4, while PC3 to PC5 swung by 10 to 15 degrees: their eigenvalues are small and similar, so they trade places ([exercise 8](exercises/problems.md)).

**Whitening** also divides each score by $\sqrt{\lambda_j}$, so that every new column has variance 1 and the columns stay uncorrelated (`PCA(whiten=True)`). It helps methods that expect equal spread. It also blows up the weak, noisy directions, so keep only a few components when you use it.

**Check yourself:** (1) Why did changing grams to kilograms change the components? (2) What is the covariance matrix of whitened training scores?

<details><summary>Answers</summary>

(1) The variance of that column shrank a millionfold, so it stopped mattering. (2) The identity matrix.
</details>

### 7. PCA inside a pipeline

The mean, the scales and the components are all learned from data. Fit them on training rows only, which a [pipeline](../data-science-stack/README.md#7-pipelines-and-mixed-columns) does by itself in cross-validation ([why](../knn-and-model-evaluation/README.md#6-data-leakage)). PCA ignores the target, so is a leak harmless? Measure it, with 40 training and 40 test fish, averaged over 30 datasets:

```python
from sklearn.linear_model import LogisticRegression

results = []
for seed in range(30):
    Xs, ys = make_profiles(80, seed)
    A, B, ya, yb = train_test_split(Xs, ys, test_size=40, random_state=seed)
    for fit_rows in (A, Xs):                                    # honest, then leaking
        p = PCA(n_components=20).fit(fit_rows)
        model = LogisticRegression(max_iter=5000).fit(p.transform(A), ya)
        error = np.mean((B - p.inverse_transform(p.transform(B))) ** 2)
        results.append((error, model.score(p.transform(B), yb)))
for name, offset in [("training rows", 0), ("all rows     ", 1)]:
    error, accuracy = np.mean(results[offset::2], axis=0)
    print(f"fitted on {name}: test rebuild error {error:.3f}, accuracy {accuracy:.3f}")
```

```text
fitted on training rows: test rebuild error 0.149, accuracy 0.828
fitted on all rows     : test rebuild error 0.065, accuracy 0.823
```

The accuracy barely moves. The reconstruction error of the test rows is less than half of the honest value, because the components were bent toward those very rows. An unsupervised leak can be small or large depending on what you measure, and a pipeline removes the question. Tune `n_components` as a [hyperparameter](../regularization-and-hyperparameter-tuning/README.md#10-how-good-is-the-tuned-model-really), as the mini-project does.

**Check yourself:** (1) Name three things PCA-after-scaling learns. (2) Why is the leak larger with 40 rows than it would be with 40,000?

<details><summary>Answers</summary>

(1) Column means, column standard deviations and the component directions. (2) With few rows, each test row has a large pull on the fitted directions.
</details>

### 8. When PCA does not help

PCA keeps what varies most. Nothing says that is what predicts your target. A tank has a flow sensor on the water going in and one on the water going out. Both follow the pump. A leak shows only as a small **difference** between them:

```python
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

rng = np.random.default_rng(5)
flow, leak = rng.normal(50, 8, 600), rng.integers(0, 2, 600)
tank = np.column_stack([flow + rng.normal(0, 0.3, 600), flow - 1.5 * leak + rng.normal(0, 0.3, 600)])

print("variance shares", PCA().fit(tank).explained_variance_ratio_.round(4))
for name, model in [("PCA, 1 component ", make_pipeline(PCA(1), LogisticRegression())),
                    ("PCA, 2 components", make_pipeline(PCA(2), LogisticRegression())),
                    ("LDA, 1 component ", LinearDiscriminantAnalysis(n_components=1))]:
    print(name, "accuracy", cross_val_score(model, tank, leak, cv=5).mean().round(3))
```

```text
variance shares [0.9971 0.0029]
PCA, 1 component  accuracy 0.533
PCA, 2 components accuracy 0.968
LDA, 1 component  accuracy 0.97
```

![Left: inflow against outflow, two nearly overlapping diagonal bands. Middle: PC1 scores of both classes overlap completely. Right: scores on the LDA axis form two separate humps.](assets/label-direction.png)

*The direction with 99.7% of the variance says nothing about leaks. The answer is in the other 0.3%.*

**Linear discriminant analysis** (LDA) is a supervised projection. It looks for directions where the class means are far apart compared with the spread inside each class. It gives at most one fewer component than there are classes, assumes the classes have similar, roughly Gaussian shapes, and, since it uses labels, must be fitted on training data only.

**Outliers** are the other trap. Variance squares distances, so one bad row can capture a component. If a single trout length is typed as 315 cm instead of 31.5, the second standardized component turns into almost pure "length" (weight 0.98), which is to say the typo, and PC1 changes too. Look for impossible values [before](../data-cleaning/README.md#7-outliers) fitting.

**Check yourself:** (1) In the tank example, what would feature engineering do? (2) How many LDA components exist for 3 classes?

<details><summary>Answers</summary>

(1) Add the column inflow minus outflow, which states the answer directly. (2) At most 2.
</details>

### 9. Rebuilding rows and finding odd ones

A fitted pipeline handles new rows: `transform` uses the training mean, scales and components, and `inverse_transform` goes back to original units, approximately. A row that follows the usual relationships between columns is rebuilt well. A row that breaks them is not.

```python
model = make_pipeline(StandardScaler(), PCA(n_components=2)).fit(trout)
rows = [[31.5, 17.1, 7.5, 6.9, 375],                  # ordinary
        [41.0, 22.5, 9.8, 9.0, 800],                  # very large, normal proportions
        [31.5, 14.0, 9.0, 8.4, 380]]                  # thin yet deep, with a big head
new = pd.DataFrame(rows, columns=trout.columns)


def rebuild_error(frame):
    scaled = model[0].transform(frame)
    back = model[1].inverse_transform(model[1].transform(scaled))
    return ((scaled - back) ** 2).sum(axis=1)


limit = np.quantile(rebuild_error(trout), 0.99)
print("scores\n", model.transform(new).round(1) + 0)          # + 0 turns -0.0 into 0.0
print("rebuilt, third fish:", model.inverse_transform(model.transform(new))[2].round(1))
print("errors", rebuild_error(new).round(2), " limit", limit.round(2))
```

```text
scores
 [[0.  0. ]
 [5.5 0.4]
 [0.8 0.9]]
rebuilt, third fish: [ 34.1  16.8   7.3   7.6 436.3]
errors [0.   0.42 4.82]  limit 0.77
```

Only the third fish is over the limit, although each of its five values is within the range of the training fish. No check of one column at a time would catch it. The large fish has a big score and a small error: it lies far along the usual pattern while staying close to it. To watch for both, set a limit on the scores as well. The limit is a choice between false alarms and misses ([thresholds](../knn-and-model-evaluation/README.md#9-thresholds-roc-and-precision-recall-curves)).

**Check yourself:** (1) Why measure the error on standardized values? (2) The 99th percentile of training errors is the limit. What share of healthy new rows do you expect above it?

<details><summary>Answers</summary>

(1) Otherwise grams would dominate the sum. (2) About 1%, or a little more, since new rows are rebuilt slightly worse than training rows.
</details>

### 10. Sparse counts, big data and curves

A [bag of words](../logistic-regression-and-naive-bayes/README.md#8-naive-bayes-in-code-logarithms-variants-and-tf-idf) table is nearly all zeros, and a sparse matrix stores only the rest. Take 3000 short notes and 2000 words. A dense table has 6,000,000 cells of 8 bytes, 48 MB. With about 90,000 nonzero entries of 12 bytes each (value and position), the sparse form is about 1 MB. Subtracting column means would turn the zeros into nonzeros and bring back the 48 MB. `TruncatedSVD` skips the centring, so the data stays sparse.

The catch is that without centring, the first component mostly points at the average row, a kind of "typical note". For text this is usually acceptable, and TF-IDF weighting is applied first (the combination is called latent semantic analysis). `PCA` also accepts sparse input, with the `"arpack"` solver (scikit-learn 1.4) or `"covariance_eigh"` (1.5), and centres behind the scenes without building the dense table.

For big tables, `svd_solver="randomized"` approximates the top components quickly. `IncrementalPCA` learns from one batch at a time, for tables that do not fit in memory. On the camera data both give the same top three shares as the full solver, to three decimals.

PCA only finds flat directions, so curved structure needs something else. **Kernel PCA** (`KernelPCA`) runs PCA in the feature space of a [kernel](../support-vector-machines/README.md#6-the-rbf-kernel) without building that space. It can pull apart two rings, one inside the other, which no single straight direction can. The result depends heavily on the kernel and on `gamma`, and the kernel table has $n \times n$ entries, so it does not suit very large data. The notebook tries both.

**Check yourself:** (1) Why not call `StandardScaler()` on a sparse word table? (2) Can kernel PCA transform a new row?

<details><summary>Answers</summary>

(1) Subtracting the mean destroys sparsity, and scikit-learn raises an error. `StandardScaler(with_mean=False)` only divides. (2) Yes, `KernelPCA` has `transform`. Going back needs `fit_inverse_transform=True` and is approximate.
</details>

### 11. t-SNE and UMAP: maps of neighbours

PCA is driven by the large distances. **t-SNE** (t-distributed stochastic neighbour embedding) tries to keep **neighbours** together, and is used to draw high-dimensional data in 2D. It works with two sets of similarities.

In the original space, each point $x_i$ hands out probability to the others, more to near ones, with a Gaussian bell of width $\sigma_i$:

```math
p_{j|i} = \frac{\exp\left(-\lVert x_i - x_j \rVert^2 / 2\sigma_i^2\right)}{\sum_{k \ne i} \exp\left(-\lVert x_i - x_k \rVert^2 / 2\sigma_i^2\right)}, \qquad p_{ij} = \frac{p_{j|i} + p_{i|j}}{2n}.
```

You choose the **perplexity**, roughly how many neighbours each point should care about. The method adjusts each $\sigma_i$ until point $i$ has that effective number: narrow bells in crowded regions, wide ones in sparse regions. (Precisely, perplexity is $`2^{H_i}`$, where $`H_i = -\sum_j p_{j|i} \log_2 p_{j|i}`$ is the entropy of those probabilities.)

On the map, each point $x_i$ gets a position $y_i$, and map similarity uses a bell with much heavier tails, a Student t distribution:

```math
q_{ij} = \frac{\left(1 + \lVert y_i - y_j \rVert^2\right)^{-1}}{\sum_{k \ne l} \left(1 + \lVert y_k - y_l \rVert^2\right)^{-1}}.
```

Gradient descent then moves the $y_i$ to make $q$ resemble $p$, by minimising the [KL divergence](../../math/probability-and-statistics/estimation-and-mle/README.md#12-priors-and-wrong-models) $`\sum_{i \ne j} p_{ij} \ln (p_{ij}/q_{ij})`$. Putting true neighbours far apart costs a lot (large $p$, small $q$). Putting strangers close together costs little. The heavy tails let moderately distant points move well apart, which relieves the crowding of many neighbours into a flat page. In code it is `TSNE(n_components=2, perplexity=30).fit_transform(X)`. There is no `transform` method: scikit-learn's `TSNE` positions the rows it was given and learns no rule for new ones, so it cannot be a preprocessing step for a model that must predict later.

#### Reading a map

Test what a t-SNE map preserves on data where you know the truth, over several perplexities and seeds. (`init="random"` makes seeds matter. The default, `init="pca"`, is usually more stable.)

```python
from scipy.spatial.distance import pdist, squareform
from sklearn.manifold import TSNE


def blobs(centres, spreads):                          # groups of 100 points in 10 dimensions
    rng = np.random.default_rng(0)
    return np.vstack([rng.normal(0, s, (100, 10)) + np.r_[c, np.zeros(9)]
                      for c, s in zip(centres, spreads)])


def measure(two, three, noise):
    size = two[100:].std(axis=0).mean() / two[:100].std(axis=0).mean()       # spread 2 / spread 1
    a, b, c = three[:100].mean(axis=0), three[100:200].mean(axis=0), three[200:].mean(axis=0)
    gap = np.linalg.norm(c - b) / np.linalg.norm(b - a)                      # gap 2-3 / gap 1-2
    d = np.sort(squareform(pdist(noise)), axis=1)
    knots = np.median(d[:, 5]) / np.median(d)                                # small means tight knots
    return size, gap, knots


data = (blobs([0, 40], [1, 8]), blobs([0, 10, 50], [1, 1, 1]),
        np.random.default_rng(0).normal(size=(300, 50)))
print("truth: size ratio %.1f, gap ratio %.1f" % measure(*data)[:2])
for perplexity in [2, 30, 100]:
    found = [measure(*[TSNE(perplexity=perplexity, init="random", random_state=seed).fit_transform(d)
                       for d in data]) for seed in range(3)]
    low, high = np.min(found, axis=0), np.max(found, axis=0)
    print(f"perplexity {perplexity:3d}: size {low[0]:.1f} to {high[0]:.1f},  "
          f"gap {low[1]:.1f} to {high[1]:.1f},  noise knots {low[2]:.2f} to {high[2]:.2f}")
```

```text
truth: size ratio 8.4, gap ratio 3.9
perplexity   2: size 0.9 to 1.0,  gap 1.0 to 1.1,  noise knots 0.12 to 0.13
perplexity  30: size 1.2 to 1.2,  gap 0.9 to 1.1,  noise knots 0.17 to 0.17
perplexity 100: size 2.1 to 2.2,  gap 2.5 to 2.9,  noise knots 0.16 to 0.16
```

![A grid of maps. PCA keeps the true sizes and gaps. t-SNE makes groups of very different spread look similar, spaces unequal gaps evenly at perplexity 30, and breaks pure noise into small knots at perplexity 2.](assets/tsne-traps.png)

*Rows are datasets, columns are methods. Colours and shapes show the true groups.*

Read a map with these results in mind. Cluster sizes mean little, since a group eight times as wide can look about the same size. Gaps mean little too: a gap four times as large can vanish or only partly show. Apparent clusters can be artefacts. An evenly filled disc of 300 random points scores about 0.14 on the knot measure, and at perplexity 2 pure noise is knottier than that. So try several perplexities and seeds, colour the map by things you know, and confirm any group in the original columns. Do not cluster the 2D map and report the result as a finding.

#### UMAP and choosing a method

**UMAP** (uniform manifold approximation and projection) has the same aim. It builds a graph of each point's nearest neighbours and lays it out in 2D. It is often faster on large data, can transform new rows, and `n_neighbors` plays the role of perplexity. It is often said to keep more of the large-scale layout, but that depends on settings and starting positions, so read its sizes and gaps with the same suspicion. It comes from a separate package, `umap-learn`, which this course does not require. With it installed, `umap.UMAP(n_neighbors=15, random_state=0).fit_transform(X)` draws a map, and the fitted object has a `transform` method for new rows.

| You want | Try first | Keep in mind |
|---|---|---|
| fewer columns for a model, or compression | PCA in a pipeline | linear; choose $k$ by the task |
| the same for sparse counts | `TruncatedSVD` | no centring |
| a supervised projection | LDA | few components, assumes similar class shapes |
| curved structure, small data | kernel PCA | kernel and `gamma` to tune |
| a picture of neighbourhoods | t-SNE or UMAP | for looking; sizes and gaps mislead |
| to keep the original columns | feature selection | misses information spread over many columns |

**Check yourself:** (1) Which costs t-SNE more, separating two near neighbours or placing two distant points side by side? (2) Cluster A looks twice as large as cluster B on a map. What can you conclude?

<details><summary>Answers</summary>

(1) Separating neighbours. (2) Nothing about their spread in the data. Measure it in the original columns.
</details>

## Mini-project: three numbers per fish

The farm's sorting computer classifies fish as premium with a 15-nearest-neighbour model on all 60 widths. Would storing a few PCA scores instead make it faster without sorting worse? Choose $k$ by cross-validation on the training rows, score once on test rows, and repeat over 10 splits:

```python
import timeit
from sklearn.model_selection import GridSearchCV

Xm, ym = make_profiles(4000)
everything, reduced, chosen = [], [], []
for seed in range(10):
    A, B, ya, yb = train_test_split(Xm, ym, test_size=1000, stratify=ym, random_state=seed)
    full = KNeighborsClassifier(15).fit(A, ya)
    search = GridSearchCV(make_pipeline(PCA(random_state=0), KNeighborsClassifier(15)),
                          {"pca__n_components": [1, 2, 3, 5, 10, 20]}, cv=5).fit(A, ya)
    everything.append(full.score(B, yb))
    reduced.append(search.score(B, yb))
    chosen.append(search.best_params_["pca__n_components"])

for name, scores in [("all 60 widths", everything), ("PCA then kNN", reduced)]:
    print(f"{name:14s} accuracy mean {np.mean(scores):.3f}, from {min(scores):.3f} to {max(scores):.3f}")
print("chosen k:", chosen)
print("splits where PCA was better:", sum(r > e for r, e in zip(reduced, everything)), "of 10")

ms = [1000 * min(timeit.repeat(lambda: m.predict(B), number=1, repeat=5))       # best of 5
      for m in (full, search.best_estimator_)]
print(f"time to sort 1000 fish: {ms[0]:.0f} ms and {ms[1]:.0f} ms")
```

```text
all 60 widths  accuracy mean 0.842, from 0.834 to 0.857
PCA then kNN   accuracy mean 0.866, from 0.855 to 0.878
chosen k: [3, 3, 5, 3, 5, 3, 10, 3, 3, 3]
splits where PCA was better: 9 of 10
time to sort 1000 fish: 14 ms and 7 ms
```

The reduced model was better on nine of the ten splits, stores a few numbers per fish instead of 60 and answers faster. Times differ from machine to machine and from run to run, so compare the two and ignore the absolute values. It is more accurate because the dropped components were mostly camera noise, which had been blurring the distances. That is a property of this invented data. Before the farm switches, it should repeat the comparison on real fish and check that $k$ and the accuracy hold on a later day's batch.

## Common mistakes

- **Running PCA with mixed units without thinking about scale.** The largest numbers win.
- **Fitting the scaler or PCA on all rows**, or calling `fit_transform` again on test data.
- **Keeping 95% of variance by reflex.** Ask what the components are for.
- **Assuming high variance means useful**, or reading components as causes.
- **Treating t-SNE sizes, gaps or knots as real**, or feeding t-SNE output to a model that must handle new rows.

## Why this matters for AI/ML

PCA shrinks inputs for distance-based methods and merges near-duplicate columns for linear ones. The same best-low-rank idea compresses weight matrices and underlies [LoRA](../../math/linear-algebra/singular-value-decomposition/README.md#why-this-matters-for-aiml). PCA, t-SNE and UMAP are also the usual tools for looking at [embeddings](../../deep-learning/text-representations/README.md), the long vectors that networks make for words and images. In monitoring, a reconstruction error that creeps up over weeks can signal that new data no longer looks like the training data.

## Summary

PCA centres the data and keeps the perpendicular directions of largest variance, which are the top eigenvectors of the covariance matrix and the right singular vectors of $X_c$. Those directions also give the smallest squared reconstruction error. Signs are arbitrary, units matter, and everything is fitted on training data. Choose $k$ by what the components are for. High variance need not mean useful. t-SNE and UMAP draw neighbourhoods; do not measure anything on their maps.

## Further reading

Free books, papers and documentation pages are listed in [resources.md](resources.md).

## Practice

- [Notebook](notebook.ipynb): the same ideas on invented weather-station data, with things to change.

  | Lesson section | Notebook section |
  |---|---|
  | 1 to 4. Distances, PCA by hand and in code | 1. Distances, 2. PCA from scratch, 3. scikit-learn and signs |
  | 5 to 7. Components, scaling, pipelines | 4. How many, 5. Scaling and loadings, 6. Pipeline and leakage |
  | 8 to 10. Limits, odd rows, other methods | 7. A label PCA misses, 8. Odd rows, 9. Sparse and incremental |
  | 11. Maps | 10. t-SNE |

- [Exercises](exercises/problems.md) (with [solutions](exercises/solutions.md)): ten problems, easy to harder.
- [Assignment](assignment.md): watch the sensors of a ski lift and pass a checker.

---

[← Previous: Gradient Boosting](../gradient-boosting/README.md) | [Next: Density Estimation and GMM →](../density-estimation-and-gmm/README.md)
