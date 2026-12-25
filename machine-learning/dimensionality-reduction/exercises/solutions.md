# Solutions: Dimensionality Reduction

Worked answers to the [problems](problems.md). Back to the [topic](../README.md). Code under one heading runs on its own, and other correct solutions exist.

## 1. PCA on four points

The mean is $(10, 5)$. The centred points are $(-2, -2)$, $(2, 2)$, $(-1, 1)$ and $(1, -1)$. The squares in each column add to 10 and the products add to $4 + 4 - 1 - 1 = 6$. Dividing by 3,

```math
C = \begin{pmatrix} 10/3 & 2 \\ 2 & 10/3 \end{pmatrix}.
```

When both diagonal entries are equal, the eigenvectors are $(1, 1)/\sqrt2$ and $(1, -1)/\sqrt2$. Their eigenvalues are $10/3 + 2 = 16/3$ and $10/3 - 2 = 4/3$. So PC1 is $(1, 1)/\sqrt2$, "larger in both directions".

The scores are the sums of the two centred values divided by $\sqrt2$: $-2.83$, $2.83$, $0$ and $0$. PC1 keeps $(16/3) / (20/3) = 0.8$, or 80%, of the variance. The total squared error is $(n - 1) \lambda_2 = 3 \times 4/3 = 4$: the first two shrubs lie on the line, and each of the other two is at squared distance 2 from it.

## 2. Reading eigenvalues

The eigenvalues add to 10, so the shares are 60%, 30%, 6%, 3% and 1%. Two components reach 90% exactly. The error is $(n - 1)$ times the dropped eigenvalues: $100 \times (0.6 + 0.3 + 0.1) = 100$.

## 3. Variance along a direction

| $u$ | $u^\top C u$ |
|---|---|
| $(1, 0)$ | 17 |
| $(0, 1)$ | 8 |
| $(1, 1)/\sqrt2$ | $(17 + 6 + 6 + 8)/2 = 18.5$ |
| $(2, 1)/\sqrt5$ | $(68 + 12 + 12 + 8)/5 = 20$ |

The last one wins. Nothing beats it, because it is the eigenvector of the largest eigenvalue, 20, and the variance of any unit direction is a weighted average of the eigenvalues 20 and 5.

## 4. Which would you standardize?

1. Yes. The units differ, and income would otherwise take over PC1.
2. Usually not. All pixels share a unit, and a pixel that barely changes (a corner of the background) carries little. Standardizing would blow its noise up to the size of the others.
3. It depends on the goal, and the goal here says yes (or take logarithms of the lengths, so that relative differences count). Without it the body length dominates, because long parts vary by more millimetres.

## 5. PCA with eigendecomposition

```python
import numpy as np
from sklearn.decomposition import PCA


def my_pca(X, k):
    values, vectors = np.linalg.eigh(np.cov(X, rowvar=False))
    order = np.argsort(values)[::-1][:k]                 # eigh sorts from small to large
    components = vectors[:, order].T
    return components, values[order], (X - X.mean(axis=0)) @ components.T


rng = np.random.default_rng(1)
X = rng.normal(size=(200, 4)) @ rng.normal(size=(4, 4)) + 10

components, variances, scores = my_pca(X, 2)
pca = PCA(n_components=2).fit(X)
flip = np.sign((components * pca.components_).sum(axis=1))
print(variances.round(4), pca.explained_variance_.round(4))
print(np.allclose(components * flip[:, None], pca.components_), np.allclose(scores * flip, pca.transform(X)))
```

```text
[10.6277  3.8737] [10.6277  3.8737]
True True
```

`np.cov` subtracts the mean itself and divides by $n - 1$, as `PCA` does. The `flip` vector is $+1$ or $-1$ for each component.

## 6. Forgotten centring

```python
import numpy as np

rng = np.random.default_rng(2)
t = rng.normal(0, 3, 500)
X = np.column_stack([50 + t + rng.normal(0, 0.5, 500), 20 - t + rng.normal(0, 0.5, 500)])

mean_direction = X.mean(axis=0) / np.linalg.norm(X.mean(axis=0))
for name, table in [("raw", X), ("centred", X - X.mean(axis=0))]:
    first = np.linalg.svd(table, full_matrices=False)[2][0]
    print(f"{name:8s} first vector {first.round(3)}  |cosine with the mean| {abs(first @ mean_direction):.3f}")
```

```text
raw      first vector [-0.928 -0.372]  |cosine with the mean| 1.000
centred  first vector [-0.708  0.707]  |cosine with the mean| 0.392
```

The data varies along $(1, -1)$: when one column goes up, the other goes down. Only the centred table finds that. Without centring, the biggest feature of the rows is that they all sit far from the origin, so the first vector points from the origin to the cloud.

## 7. An error that cannot turn

```python
import numpy as np
from sklearn.decomposition import PCA
from sklearn.model_selection import cross_val_score

rng = np.random.default_rng(3)
X = rng.normal(size=(200, 20))

for k in [1, 5, 10, 15, 20]:
    p = PCA(n_components=k).fit(X[:150])
    error = np.mean((X[150:] - p.inverse_transform(p.transform(X[150:]))) ** 2)
    likelihood = cross_val_score(PCA(n_components=min(k, 19)), X, cv=5).mean()
    print(f"k={k:2d}  rebuild error {error:.3f}  log-likelihood {likelihood:.2f}")
```

```text
k= 1  rebuild error 0.930  log-likelihood -28.58
k= 5  rebuild error 0.723  log-likelihood -28.77
k=10  rebuild error 0.501  log-likelihood -29.01
k=15  rebuild error 0.261  log-likelihood -29.29
k=20  rebuild error 0.000  log-likelihood -29.36
```

The reconstruction error falls steadily to zero although there is nothing to find. The cross-validated log-likelihood is best with the fewest components and gets worse as you add them, which is the warning. The error falling about in proportion to $k$, with no bend, is a second hint.

## 8. How steady are the trout components?

```python
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def make_trout(n=300, seed=7):
    rng = np.random.default_rng(seed)
    length = rng.normal(32, 4, n)
    plump = rng.normal(0, 1, n)
    girth = 0.55 * length + 1.6 * plump + rng.normal(0, 0.5, n)
    depth = 0.24 * length + 0.7 * plump + rng.normal(0, 0.25, n)
    head = 0.22 * length + rng.normal(0, 0.3, n)
    weight = 0.012 * length**3 * (1 + 0.1 * plump) + rng.normal(0, 12, n)
    return pd.DataFrame(dict(length_cm=length, girth_cm=girth, depth_cm=depth,
                             head_cm=head, weight_g=weight)).round(1)


trout = make_trout()
full = PCA().fit(StandardScaler().fit_transform(trout))
rng = np.random.default_rng(1)
angles = []
for _ in range(200):
    sample = trout.iloc[rng.integers(0, len(trout), len(trout))]
    again = PCA().fit(StandardScaler().fit_transform(sample)).components_
    cosine = np.abs((again * full.components_).sum(axis=1)).clip(0, 1)
    angles.append(np.degrees(np.arccos(cosine)))
print("eigenvalues     ", full.explained_variance_.round(3))
print("95th pct. angle ", np.percentile(angles, 95, axis=0).round(1))
```

```text
eigenvalues      [4.413 0.454 0.083 0.041 0.026]
95th pct. angle  [ 0.4  3.5 10.1 14.7 14.4]
```

PC1's eigenvalue is far from all the others, and it hardly moves. PC3, PC4 and PC5 have small eigenvalues that are close together, so a different sample can rotate them into one another. Interpret a component only if it survives this kind of check.

## 9. One typing mistake

```python
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import RobustScaler, StandardScaler


def make_trout(n=300, seed=7):
    rng = np.random.default_rng(seed)
    length = rng.normal(32, 4, n)
    plump = rng.normal(0, 1, n)
    girth = 0.55 * length + 1.6 * plump + rng.normal(0, 0.5, n)
    depth = 0.24 * length + 0.7 * plump + rng.normal(0, 0.25, n)
    head = 0.22 * length + rng.normal(0, 0.3, n)
    weight = 0.012 * length**3 * (1 + 0.1 * plump) + rng.normal(0, 12, n)
    return pd.DataFrame(dict(length_cm=length, girth_cm=girth, depth_cm=depth,
                             head_cm=head, weight_g=weight)).round(1)


typo = make_trout()
typo.loc[0, "length_cm"] = 315.0
for name, scaler, table in [("standard", StandardScaler(), typo),
                            ("robust", RobustScaler(), typo),
                            ("row removed", StandardScaler(), typo[typo["length_cm"] < 100])]:
    p = PCA().fit(scaler.fit_transform(table))
    print(f"{name:11s} shares {p.explained_variance_ratio_[:2].round(2)}  PC2 {p.components_[1].round(2)}")
```

```text
standard    shares [0.72 0.19]  PC2 [ 0.98 -0.08 -0.05 -0.12 -0.09]
robust      shares [0.85 0.14]  PC2 [-0.12  0.52  0.52  0.48  0.47]
row removed shares [0.88 0.09]  PC2 [ 0.41 -0.52 -0.5   0.55  0.05]
```

Robust scaling does not rescue you, and here it makes things much worse. It computes the scale from the quartiles, so the typo does not inflate the scale and the bad value stays enormous after scaling: PC1 becomes the typo. A scaler that resists outliers does not make PCA resist them. Fix or remove impossible values first.

## 10. Who keeps the neighbours?

```python
import numpy as np
from scipy.spatial.distance import pdist
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors

rng = np.random.default_rng(4)
X = rng.normal(size=(600, 6)) @ rng.normal(size=(6, 10)) + 0.1 * rng.normal(size=(600, 10))


def neighbours(data):
    finder = NearestNeighbors(n_neighbors=10).fit(data)
    return [set(row) for row in finder.kneighbors(return_distance=False)]   # each point, itself excluded


truth = neighbours(X)
maps = {"PCA": PCA(n_components=2).fit_transform(X),
        "t-SNE": TSNE(perplexity=30, random_state=0).fit_transform(X)}
for name, page in maps.items():
    kept = np.mean([len(a & b) / 10 for a, b in zip(truth, neighbours(page))])
    print(f"{name:6s} neighbours kept {kept:.2f}   distance correlation {np.corrcoef(pdist(X), pdist(page))[0, 1]:.2f}")
```

```text
PCA    neighbours kept 0.23   distance correlation 0.84
t-SNE  neighbours kept 0.53   distance correlation 0.66
```

t-SNE keeps more than twice as many of the neighbours: it is built for that. PCA's distances follow the true ones more closely, because it only drops directions and never stretches anything. Which map is better depends on the question you ask of it. The exact t-SNE numbers may differ a little between library versions.
