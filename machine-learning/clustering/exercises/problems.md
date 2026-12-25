# Exercises: Clustering

Ten problems, easy to harder. Do the first five on paper. For the rest you need NumPy and scikit-learn 1.6 or newer. All the data is invented. Worked answers are in [solutions.md](solutions.md); give each problem a real attempt before you open them. Back to the [topic](../README.md).

## On paper

**1. k-means on a line.** The points are 1, 2, 4, 9, 10 and 14. Run k-means with $k = 2$ from starting centres 1 and 2. Write down the clusters and centres after each round, and the final inertia.

**2. Silhouette.** There are two clusters on a line: $`\{0, 2\}`$ and $`\{6, 7, 11\}`$. Compute $s$ for the points 2, 6 and 11. Which of the three sits least comfortably?

**3. Linkage.** Four examples have these distances:

| | Q | R | S |
|---|---|---|---|
| P | 2 | 6 | 10 |
| Q | | 5 | 9 |
| R | | | 4 |

Build the tree with single, complete and average linkage, giving the height of every merge. How many clusters does each tree give when cut at height 6?

**4. DBSCAN.** Take the points (0, 0), (0, 1), (1, 0), (1, 1), (2.2, 1), (5, 5), (5, 6) and (8, 0), with Euclidean distance.

1. With `eps` = 1.5 and `min_samples` = 4, label each point core, border or noise, and list the clusters.
2. Repeat with `min_samples` = 2.

**5. Adjusted Rand index.** Ten examples have two known types, five of each. A clustering puts all five of type a in cluster 0. Of type b it puts two in cluster 0 and three in cluster 1. Compute the ARI. Compare it with the accuracy you get by matching cluster 0 to type a.

## With code

**6. Silhouette from scratch.** Write `silhouettes(X, labels)` in NumPy that returns one value per example, with 0 for an example that is alone in its cluster. Check it against `silhouette_samples` on the data below, where the last point has a cluster to itself.

```python
import numpy as np

rng = np.random.default_rng(2)
X = np.vstack([rng.normal(0, 1, (30, 3)), rng.normal(3, 1, (30, 3)), [[9.0, 9.0, 9.0]]])
labels = np.repeat([0, 1, 2], [30, 30, 1])
```

**7. k-means with restarts.** Write `best_kmeans(X, k, n_init, seed)` with k-means++ starting centres, Lloyd's two steps and `n_init` restarts. It returns the labels, centres and inertia of the best run. An empty cluster should get a new centre of your choice. Test it on the data below against `KMeans`.

```python
rng = np.random.default_rng(4)
X = np.vstack([rng.normal(c, 0.7, (60, 2)) for c in [(0, 0), (4, 0), (0, 4), (4, 4), (2, 8)]])
```

**8. Weather days.** Cluster these days into three groups: on the raw columns, on standardized columns, and on standardized columns after `np.log1p` of the rainfall. Compare each with the hidden kinds by ARI, and describe the clusters of your best version in original units. Explain the differences.

```python
def make_days(n=365, seed=9):
    rng = np.random.default_rng(seed)
    kind = rng.choice(3, n, p=[0.5, 0.3, 0.2])      # 0 calm and sunny, 1 rainy, 2 windy
    sun_h = np.clip(np.array([8.0, 2.0, 5.0])[kind] + rng.normal(0, 1.5, n), 0, 14)
    rain_mm = np.array([0.2, 9.0, 1.0])[kind] * rng.lognormal(0, 0.8, n)
    wind_kmh = np.clip(np.array([10.0, 16.0, 38.0])[kind] + rng.normal(0, 6, n), 0, None)
    return np.column_stack([sun_h, rain_mm, wind_kmh]).round(1), kind


days, kind = make_days()
```

## Harder

**9. Is anything there?** For each of the two data sets below, find the $k$ from 2 to 6 with the highest silhouette. Then compare that silhouette with what you get from 20 clouds without groups: Gaussian samples with the same mean and covariance. Decide which data set has groups.

```python
rng = np.random.default_rng(6)
first = rng.multivariate_normal([0, 0], [[4.0, 1.5], [1.5, 1.0]], 300)
second = np.vstack([rng.multivariate_normal(c, [[0.5, 0.2], [0.2, 0.5]], 100)
                    for c in [(0, 0), (3, 0), (1.5, 2.6)]])
```

**10. A score too good to believe.** A colleague wants to predict which wind turbines will fail within a month. They cluster the turbines, add the cluster number as a feature, and report a cross-validated accuracy near 1. Find the mistake, fix it with a pipeline, and report the honest score beside that of a model without clusters.

```python
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(12)
vibration = rng.normal(5, 1.5, 600)
temperature = rng.normal(60, 8, 600)
failed = (rng.random(600) < 1 / (1 + np.exp(-(1.2 * (vibration - 5) + 0.1 * (temperature - 60) - 2)))).astype(int)
features = np.column_stack([vibration, temperature])

table = np.column_stack([features, 100 * failed])
cluster = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(table)
X = StandardScaler().fit_transform(np.column_stack([features, cluster]))
print(cross_val_score(LogisticRegression(), X, failed, cv=5).mean().round(3))
```
