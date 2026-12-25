# Solutions: Clustering

Worked answers to the [problems](problems.md). Back to the [topic](../README.md). Run the code blocks in order in one Python session, after the setup code of each problem. Other correct solutions exist.

## 1. k-means on a line

| Round | Centres used | Cluster 1 | Cluster 2 | New centres |
|---|---|---|---|---|
| 1 | 1 and 2 | 1 | 2, 4, 9, 10, 14 | 1 and 7.8 |
| 2 | 1 and 7.8 | 1, 2, 4 | 9, 10, 14 | 7/3 and 11 |
| 3 | 7/3 and 11 | 1, 2, 4 | 9, 10, 14 | no change |

The inertia is $(16 + 1 + 25)/9 = 4.67$ for the first cluster plus $4 + 1 + 9 = 14$ for the second, $18.67$ in all.

## 2. Silhouette

| Point | $a$ | $b$ | $s$ |
|---|---|---|---|
| 2 | 2 | $(4 + 5 + 9)/3 = 6$ | $4/6 = 0.67$ |
| 6 | $(1 + 5)/2 = 3$ | $(6 + 4)/2 = 5$ | $2/5 = 0.40$ |
| 11 | $(5 + 4)/2 = 4.5$ | $(11 + 9)/2 = 10$ | $5.5/10 = 0.55$ |

The point 6 is the least comfortable. It is at the edge of its cluster that faces the other one, and close to both on average.

## 3. Linkage

All three trees merge P and Q at height 2 first, and R and S at 4. (After P and Q, the distance from the pair to R is 5 or more under every linkage, which is more than 4.) The last merge joins the two pairs, using the four distances 6, 10, 5 and 9:

| Linkage | Last merge | Clusters when cut at 6 |
|---|---|---|
| single | 5 | 1 |
| complete | 10 | 2 |
| average | $(6 + 10 + 5 + 9)/4 = 7.5$ | 2 |

## 4. DBSCAN

1. Each of the four corner points of the unit square has the other three within 1.5 (the diagonal is 1.41), so with itself it has 4: **core**. The point (1, 1) also has (2.2, 1) and counts 5. The point (2.2, 1) has only itself and (1, 1), since (1, 0) is 1.56 away: **border**. The points (5, 5), (5, 6) and (8, 0) are **noise**. There is one cluster of five points.
2. With `min_samples` = 2, (2.2, 1) becomes core, and (5, 5) and (5, 6) are each core because of the other. There are two clusters, of five and two points, and only (8, 0) is noise.

## 5. Adjusted Rand index

The cells are 5, 0 for type a and 2, 3 for type b. Pairs together in both: $10 + 0 + 1 + 3 = 14$. Pairs by type: $10 + 10 = 20$. Pairs by cluster, with sizes 7 and 3: $21 + 3 = 24$. The chance value is $20 \times 24 / 45 = 10.67$.

```math
\text{ARI} = \frac{14 - 10.67}{(20 + 24)/2 - 10.67} = \frac{3.33}{11.33} = 0.29 .
```

Accuracy is $8/10 = 0.8$, which sounds far better. Guessing already gives 0.5 on two equal types, while ARI puts chance at 0.

## 6. Silhouette from scratch

```python
import numpy as np
from sklearn.metrics import silhouette_samples


def silhouettes(X, labels):
    D = np.sqrt(((X[:, None] - X) ** 2).sum(axis=2))       # all pairwise distances
    names = np.unique(labels)
    out = np.zeros(len(X))
    for i in range(len(X)):
        own = labels == labels[i]
        if own.sum() == 1:
            continue                                        # alone: s stays 0
        a = D[i, own].sum() / (own.sum() - 1)               # the distance to itself adds 0
        b = min(D[i, labels == j].mean() for j in names if j != labels[i])
        out[i] = (b - a) / max(a, b)
    return out


rng = np.random.default_rng(2)
X = np.vstack([rng.normal(0, 1, (30, 3)), rng.normal(3, 1, (30, 3)), [[9.0, 9.0, 9.0]]])
labels = np.repeat([0, 1, 2], [30, 30, 1])
mine = silhouettes(X, labels)
print(np.allclose(mine, silhouette_samples(X, labels)), round(float(mine.mean()), 3), mine[-1])
```

```text
True 0.596 0.0
```

The full distance matrix needs $n^2$ numbers, so this version suits small data.

## 7. k-means with restarts

```python
from sklearn.cluster import KMeans


def one_run(X, k, rng):
    centres = [X[rng.integers(len(X))]]                     # k-means++
    for _ in range(k - 1):
        d2 = ((X[:, None] - np.array(centres)) ** 2).sum(axis=2).min(axis=1)
        centres.append(X[rng.choice(len(X), p=d2 / d2.sum())])
    centres = np.array(centres)
    while True:
        d2 = ((X[:, None] - centres) ** 2).sum(axis=2)
        labels = d2.argmin(axis=1)
        far = X[d2.min(axis=1).argmax()]                    # used if a cluster is empty
        new = np.array([X[labels == j].mean(axis=0) if (labels == j).any() else far for j in range(k)])
        if np.allclose(new, centres):
            return labels, centres, d2.min(axis=1).sum()
        centres = new


def best_kmeans(X, k, n_init=10, seed=0):
    rng = np.random.default_rng(seed)
    return min((one_run(X, k, rng) for _ in range(n_init)), key=lambda run: run[2])


rng = np.random.default_rng(4)
X = np.vstack([rng.normal(c, 0.7, (60, 2)) for c in [(0, 0), (4, 0), (0, 4), (4, 4), (2, 8)]])
print(f"mine {best_kmeans(X, 5)[2]:.2f}   scikit-learn {KMeans(n_clusters=5, n_init=10, random_state=0).fit(X).inertia_:.2f}")
```

```text
mine 284.98   scikit-learn 284.98
```

The cluster numbers may differ from scikit-learn's, so compare inertias, or use ARI on the labels.

## 8. Weather days

```python
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler


def make_days(n=365, seed=9):
    rng = np.random.default_rng(seed)
    kind = rng.choice(3, n, p=[0.5, 0.3, 0.2])      # 0 calm and sunny, 1 rainy, 2 windy
    sun_h = np.clip(np.array([8.0, 2.0, 5.0])[kind] + rng.normal(0, 1.5, n), 0, 14)
    rain_mm = np.array([0.2, 9.0, 1.0])[kind] * rng.lognormal(0, 0.8, n)
    wind_kmh = np.clip(np.array([10.0, 16.0, 38.0])[kind] + rng.normal(0, 6, n), 0, None)
    return np.column_stack([sun_h, rain_mm, wind_kmh]).round(1), kind


days, kind = make_days()
logged = days.copy()
logged[:, 1] = np.log1p(logged[:, 1])
for name, table in [("raw", days), ("standardized", StandardScaler().fit_transform(days)),
                    ("log rain, standardized", StandardScaler().fit_transform(logged))]:
    found = KMeans(n_clusters=3, n_init=10, random_state=0).fit_predict(table)
    print(f"{name:23s} ARI {adjusted_rand_score(kind, found):.2f}")

for j in range(3):                                          # the last version, in original units
    sun, rain, wind = np.median(days[found == j], axis=0)
    print(f"cluster {j}: {np.sum(found == j):3d} days, sun {sun:.1f} h, rain {rain:.1f} mm, wind {wind:.0f} km/h")
```

```text
raw                     ARI 0.49
standardized            ARI 0.93
log rain, standardized  ARI 0.98
cluster 0:  70 days, sun 4.9 h, rain 0.9 mm, wind 39 km/h
cluster 1: 174 days, sun 8.1 h, rain 0.2 mm, wind 11 km/h
cluster 2: 121 days, sun 1.8 h, rain 9.3 mm, wind 16 km/h
```

On raw columns wind and rain, which have the largest spreads, decide almost everything. Sunshine barely counts, and most rainy days end up in the same cluster as the sunny ones. Standardizing gives sunshine a fair say. Rain still has a long tail: a few very wet days sit far from everything and pull a centre towards them. The logarithm shortens the tail, so the three clusters can be read as calm sunny, rainy and windy days.

## 9. Is anything there?

```python
from sklearn.metrics import silhouette_score


def best_silhouette(X):
    scores = {k: silhouette_score(X, KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X))
              for k in range(2, 7)}
    k = max(scores, key=scores.get)
    return k, scores[k]


rng = np.random.default_rng(6)
first = rng.multivariate_normal([0, 0], [[4.0, 1.5], [1.5, 1.0]], 300)
second = np.vstack([rng.multivariate_normal(c, [[0.5, 0.2], [0.2, 0.5]], 100)
                    for c in [(0, 0), (3, 0), (1.5, 2.6)]])
for name, X in [("first", first), ("second", second)]:
    k, score = best_silhouette(X)
    clouds = [np.random.default_rng(s).multivariate_normal(X.mean(axis=0), np.cov(X.T), len(X)) for s in range(20)]
    null = [best_silhouette(c)[1] for c in clouds]
    print(f"{name:6s} best k={k}  silhouette {score:.3f}   clouds without groups: {min(null):.3f} to {max(null):.3f}")
```

```text
first  best k=2  silhouette 0.487   clouds without groups: 0.450 to 0.506
second best k=3  silhouette 0.580   clouds without groups: 0.337 to 0.373
```

The first silhouette lies inside the range that structureless clouds produce, so there is no evidence of groups, although 0.4 or more might have looked respectable on its own. The second is well above every cloud. Each cloud gets the same search over $k$, which keeps the comparison fair.

## 10. A score too good to believe

The clustering used `failed`, multiplied by 100, so the cluster number is almost a copy of the target. That is [data leakage](../../knn-and-model-evaluation/README.md#6-data-leakage). At prediction time nobody knows whether a turbine will fail, so the feature could not even be computed.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(12)
vibration = rng.normal(5, 1.5, 600)
temperature = rng.normal(60, 8, 600)
failed = (rng.random(600) < 1 / (1 + np.exp(-(1.2 * (vibration - 5) + 0.1 * (temperature - 60) - 2)))).astype(int)
features = np.column_stack([vibration, temperature])

plain = make_pipeline(StandardScaler(), LogisticRegression())
clustered = make_pipeline(StandardScaler(), KMeans(n_clusters=8, n_init=10, random_state=0), LogisticRegression())
for name, model in [("no clusters", plain), ("distances to 8 centres", clustered)]:
    print(f"{name:23s} accuracy {cross_val_score(model, features, failed, cv=5).mean():.3f}")
print(f"always predict no failure {1 - failed.mean():.3f}")
```

```text
no clusters             accuracy 0.815
distances to 8 centres  accuracy 0.812
always predict no failure 0.777
```

The honest score is far lower, and only a little above the baseline of always predicting "no failure". Here the clusters add nothing: the risk in this invented data rises smoothly with both measurements, which logistic regression already handles. For a task with rare failures you would also report recall and precision.
