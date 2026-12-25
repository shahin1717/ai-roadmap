# Exercises: Dimensionality Reduction

Ten problems, easy to harder. Do the first four on paper. For the rest you need NumPy, pandas, SciPy and scikit-learn. All the data is invented. Worked answers are in [solutions.md](solutions.md); give each problem a real attempt before you open them. Back to the [topic](../README.md).

## Warm up

**1. PCA on four points.** A gardener measures the height and width (cm) of four shrubs: $(8, 3)$, $(12, 7)$, $(9, 6)$, $(11, 4)$. Find the mean, the covariance matrix (divide by $n - 1$), its eigenvalues and unit eigenvectors, the four scores on PC1, the share of variance PC1 keeps, and the total squared reconstruction error with one component.

**2. Reading eigenvalues.** A table with 101 rows and 5 columns has covariance eigenvalues 6, 3, 0.6, 0.3 and 0.1.

1. What share of the variance does each component have?
2. How many components reach 90%?
3. With 2 components, what is the total squared reconstruction error over all rows?

**3. Variance along a direction.** For

```math
C = \begin{pmatrix} 17 & 6 \\ 6 & 8 \end{pmatrix}
```

compute $u^\top C u$ for the unit vectors $(1, 0)$, $(0, 1)$, $(1, 1)/\sqrt2$ and $(2, 1)/\sqrt5$. Which direction wins, and can any unit vector beat it?

**4. Which would you standardize?** For each table, say whether you would standardize before PCA, and why.

1. Age in years, income per year and number of children.
2. The brightness of 400 pixels in small photos, each from 0 to 255.
3. Ten lengths of a beetle, all in millimetres, from a 2 mm antenna to a 40 mm body, when you care about the shape of the antenna as much as the size of the body.

## Core

**5. PCA with eigendecomposition.** Write `my_pca(X, k)` that returns the components (one per row), the variances and the scores, using `np.cov` and `np.linalg.eigh`. Compare it with scikit-learn's `PCA` on this data. Make the comparison work even when signs differ.

```python
import numpy as np

rng = np.random.default_rng(1)
X = rng.normal(size=(200, 4)) @ rng.normal(size=(4, 4)) + 10
```

**6. Forgotten centring.** For the data below, compute the first right singular vector of `X` and of `X` minus its column means. Compare each with the direction of the mean, and explain.

```python
import numpy as np

rng = np.random.default_rng(2)
t = rng.normal(0, 3, 500)
X = np.column_stack([50 + t + rng.normal(0, 0.5, 500), 20 - t + rng.normal(0, 0.5, 500)])
```

**7. An error that cannot turn.** Make 200 rows of pure noise with 20 columns (`rng = np.random.default_rng(3)`, standard normal). Fit PCA on the first 150. For $k$ = 1, 5, 10, 15 and 20, print the reconstruction error on the other 50 rows and the mean of `cross_val_score(PCA(k), X, cv=5)` over all rows (use $k$ = 19 instead of 20 for the second). Which of the two numbers warns you that the components are worthless?

**8. How steady are the trout components?** Using `make_trout` from the lesson, standardize, fit all five components, and then refit on 200 bootstrap resamples (`rng = np.random.default_rng(1)`). For each component, report the 95th percentile of the angle it turns. Relate the result to the five eigenvalues.

## Harder

**9. One typing mistake.** In the trout table, set the length of the first fish to 315. Fit PCA after (a) `StandardScaler`, (b) `RobustScaler` and (c) `StandardScaler` with the impossible row removed. Print the first two variance shares and PC2 each time. Does robust scaling rescue you?

**10. Who keeps the neighbours?** Make 600 points with 10 columns from 6 hidden numbers, as below. For a 2D PCA map and a 2D t-SNE map, compute the average share of each point's 10 nearest neighbours in the original data that are also among its 10 nearest on the map. Then compute the correlation between all pairwise distances in the data and on the map. Which method wins on which measure?

```python
import numpy as np

rng = np.random.default_rng(4)
X = rng.normal(size=(600, 6)) @ rng.normal(size=(6, 10)) + 0.1 * rng.normal(size=(600, 10))
```
