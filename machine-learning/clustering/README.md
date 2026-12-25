# Clustering

**Course:** [Machine Learning](../README.md) · **Hands-on:** [notebook.ipynb](notebook.ipynb) · **Practice:** [exercises](exercises/problems.md), [assignment](assignment.md)

A walking club has a few hundred routes on file and wants to print a leaflet that sorts them into a few types. Nobody has labelled them "easy" or "hard", and nobody has decided how many types there are. Clustering finds groups in data like this. It also returns groups for data that has none, so this topic spends as much time on checking the groups as on making them.

## Learning goals

By the end of this topic you can:

- run k-means by hand, in NumPy and in scikit-learn, and say why it stops and why it can stop at a poor answer;
- explain how features, units and distance change the groups, and prepare data with that in mind;
- choose a number of clusters with the elbow, the silhouette, resampling and the needs of the person who will use them, and recognise data with no groups;
- use hierarchical clustering and DBSCAN, and pick a method that suits the shapes in your data;
- compare two groupings with the adjusted Rand index;
- describe clusters in plain terms without overstating what they show.

## Prerequisites

- [Length and the dot product](../../math/linear-algebra/vectors-and-matrices/README.md#2-length-and-the-dot-product), [distance and scaling](../knn-and-model-evaluation/README.md#2-distance-and-scaling) and [three ways to scale](../feature-engineering-and-scaling/README.md#6-scaling-three-ways-and-who-needs-it).
- [Learning without given answers](../what-is-machine-learning/README.md#5-learning-without-given-answers), and the estimator interface and pipelines from [Data Science Stack](../data-science-stack/README.md#6-the-estimator-interface).
- Python 3.10 or newer with NumPy, pandas, scikit-learn 1.6 or newer, SciPy and Matplotlib.

## Outline

The idea and k-means (sections [1](#1-groups-without-a-target) to [5](#5-features-units-and-scaling)), judging the result ([6](#6-two-scores-silhouette-and-adjusted-rand-index), [7](#7-how-many-clusters-and-are-there-any)), other methods ([8](#8-shapes-k-means-handles-badly), [9](#9-hierarchical-clustering), [10](#10-dbscan-and-hdbscan)), using it ([11](#11-describing-the-groups-for-people), [12](#12-practical-matters)), then a [mini-project](#mini-project-route-types-for-a-leaflet).

> [!NOTE]
> **Concept ownership.** This topic teaches k-means, hierarchical and density-based clustering, and how to choose and check clusters. Distances and scaling come from earlier topics (see the [ownership map](../../docs/design-notes.md)).

| Taught elsewhere | Where |
|---|---|
| Soft, probabilistic groups: Gaussian mixtures and the EM algorithm | [Density estimation and GMM](../density-estimation-and-gmm/README.md) |
| PCA and t-SNE, to reduce or draw many features | [Dimensionality reduction](../dimensionality-reduction/README.md) |

## Key intuition

| Word | Meaning |
|---|---|
| cluster | a group of examples that are close to each other |
| centre (centroid), $\mu_j$ | the mean of the examples in cluster $j$ |
| $k$ | the number of clusters, a hyperparameter |
| inertia | the sum of squared distances from each example to its centre |

As before, $X$ is the $n$ by $p$ feature matrix and $x_i$ is one example. All data on this page is invented. Run the code blocks in order in one Python session.

### 1. Groups without a target

In supervised learning each example comes with a target, and you can check a prediction against it. Clustering has no target. It is **unsupervised**: you give it $X$ alone, and it returns a group number for each example. People use it to summarise many records as a few types, to treat types differently, to build features for another model and to compress data.

The missing target has a price. Sort a deck of cards into groups: by suit gives four, by colour gives two, by rank gives thirteen. None of these is wrong. A clustering method settles the question through choices that you make: which features describe an example, what units and scaling they have, how distance is measured, and what kind of group the method looks for. Change one and the groups can change.

So a clustering cannot promise that the groups are real, that they are the only sensible ones, or that they matter to anyone. It gives you a proposal, which you then have to check and put to use.

**Check yourself:** (1) Why can't you compute a test accuracy for a clustering of walking routes? (2) Two people cluster the same routes, one on length and climb, one on scenery ratings, and get different groups. Who is right?

<details><summary>Answers</summary>

(1) There is no known correct group for any route to compare with. (2) Both can be. They asked different questions, and which answer is useful depends on what the groups are for.
</details>

### 2. k-means by hand

**k-means** looks for $k$ centres such that every example is close to one of them. You pick $k$ and $k$ starting centres, then repeat two steps until nothing changes:

1. **Assign** each example to its nearest centre.
2. **Update** each centre to the mean of the examples assigned to it.

Its objective is the **inertia**, where $c_i$ is the cluster that example $i$ is assigned to:

```math
J = \sum_{i=1}^{n} \lVert x_i - \mu_{c_i} \rVert^2 .
```

Six walks are described by length (in units of 1 km) and climb (in units of 100 m): A (1, 1), B (2, 1), C (2, 2), D (6, 5), E (7, 5), F (7, 6). Take $k = 2$ and, on purpose, a poor start: the centres on A and on B.

| Walk | to (1, 1) | to (2, 1) | cluster | to (1, 1) | to (4.8, 3.8) | cluster |
|---|---|---|---|---|---|---|
| A (1, 1) | 0 | 1 | 1 | 0 | 22.28 | 1 |
| B (2, 1) | 1 | 0 | 2 | 1 | 15.68 | 1 |
| C (2, 2) | 2 | 1 | 2 | 2 | 11.08 | 1 |
| D (6, 5) | 41 | 32 | 2 | 41 | 2.88 | 2 |
| E (7, 5) | 52 | 41 | 2 | 52 | 6.28 | 2 |
| F (7, 6) | 61 | 50 | 2 | 61 | 9.68 | 2 |

The distances in the table are squared. **Round 1** (columns 2 to 4): only A joins the first centre. The inertia is $0 + 0 + 1 + 32 + 41 + 50 = 124$. The second centre moves to the mean of B to F, which is $(4.8, 3.8)$, and the first stays on A. Measured from the new centres, the same assignments cost 45.6.

**Round 2** (the last three columns): B and C are now closer to the first centre. The inertia with these assignments is $0 + 1 + 2 + 2.88 + 6.28 + 9.68 = 21.84$. The centres move to $(5/3, 4/3)$ and $(20/3, 16/3)$, and the inertia drops to $2.67$. A third round changes no assignment, so the algorithm has **converged**.

Neither step can raise the inertia. In the assign step each example takes the nearest centre, so its own term stays the same or shrinks. In the update step, for a cluster $C$ with mean $m$ and any other point $c$,

```math
\sum_{i \in C} \lVert x_i - c \rVert^2 = \sum_{i \in C} \lVert x_i - m \rVert^2 + \lvert C \rvert \, \lVert m - c \rVert^2 ,
```

and the last term is never negative, so the mean is the best centre. There are only finitely many ways to split $n$ examples into $k$ groups. If ties are broken the same way every time, each change of assignment lowers the inertia, so no split comes back and the loop must end.

**Check yourself:** (1) Compute the mean of B to F and confirm $(4.8, 3.8)$. (2) In one dimension, a cluster holds 1, 2 and 6. What is the sum of squared distances to the mean, and to 2?

<details><summary>Answers</summary>

(1) $x$: $(2+2+6+7+7)/5 = 4.8$. $y$: $(1+2+5+5+6)/5 = 3.8$. (2) The mean is 3: $4 + 1 + 9 = 14$. For 2: $1 + 0 + 16 = 17 = 14 + 3 \times (3-2)^2$.
</details>

### 3. k-means in code, and where it gets stuck

The two steps are a few lines of NumPy. The function records the inertia after each of them.

```python
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans


def kmeans(X, centres):
    centres, history = np.array(centres, dtype=float), []
    while True:
        d2 = ((X[:, None] - centres) ** 2).sum(axis=2)        # n rows, k columns
        labels = d2.argmin(axis=1)                            # assign
        new = np.array([X[labels == j].mean(axis=0) if (labels == j).any() else centres[j]
                        for j in range(len(centres))])        # update
        history += [float(d2.min(axis=1).sum()), float(((X - new[labels]) ** 2).sum())]
        if np.allclose(new, centres):
            return labels, centres, history
        centres = new


six = np.array([[1, 1], [2, 1], [2, 2], [6, 5], [7, 5], [7, 6]], float)
labels, centres, history = kmeans(six, six[:2])
print(labels, centres.round(2).tolist(), [round(v, 2) for v in history])
model = KMeans(n_clusters=2, init=six[:2], n_init=1, tol=0).fit(six)
print(model.labels_, model.cluster_centers_.round(2).tolist(), round(model.inertia_, 2))
```

```text
[0 0 0 1 1 1] [[1.67, 1.33], [6.67, 5.33]] [124.0, 45.6, 21.84, 2.67, 2.67, 2.67]
[0 0 0 1 1 1] [[1.67, 1.33], [6.67, 5.33]] 2.67
```

From the same starting centres, scikit-learn gives the same labels, centres and inertia. Its labels count from 0, so cluster 1 of the table is label 0. (`tol=0` asks it to run until nothing moves.)

Falling at every step does not mean reaching the lowest possible inertia. Take four points at the corners of a flat rectangle, (0, 0), (0, 2), (5, 0) and (5, 2). Started on the two bottom corners, k-means finds a left pair and a right pair, with an inertia of 4. Started on the two left corners, it finds a bottom pair and a top pair. Its centres are then $(2.5, 0)$ and $(2.5, 2)$, every point is already at its nearest centre (distance 2.5 against about 3.2), and each centre is already a mean, so neither step can move. The inertia stays at 25. This is a **local minimum**: no single step improves it, although its inertia is more than six times the best.

**Check yourself:** (1) Which two arguments make `KMeans` start once, from centres you choose? (2) Both runs have converged. How would you tell which to keep?

<details><summary>Answers</summary>

(1) `init` with an array of centres, and `n_init=1`. (2) Keep the one with the lower inertia. Inertias are comparable when the data and $k$ are the same.
</details>

### 4. Better starting centres

The usual fix is to start with centres that are spread out. **k-means++** picks the first centre at random among the examples. Each further centre is also an example, chosen with probability proportional to its squared distance from the nearest centre picked so far.

Suppose the first pick among the six walks is A. The squared distances to A are 0, 1, 2, 41, 52 and 61, with total 157. The chance that the second centre is D, E or F is $`(41 + 52 + 61)/157 = 98\%`$, so a start like the one in section 2 is now very unlikely.

```python
def plus_plus(X, k, rng):
    centres = [X[rng.integers(len(X))]]
    for _ in range(k - 1):
        d2 = ((X[:, None] - np.array(centres)) ** 2).sum(axis=2).min(axis=1)
        centres.append(X[rng.choice(len(X), p=d2 / d2.sum())])
    return np.array(centres)


labels, centres, history = kmeans(six, plus_plus(six, 2, np.random.default_rng(0)))
print(centres.round(2).tolist(), round(history[-1], 2))
```

```text
[[6.67, 5.33], [1.67, 1.33]] 2.67
```

The other remedy is to run k-means from several starts and keep the run with the lowest inertia. `n_init` sets how many. Its default, `"auto"` (since scikit-learn 1.4), means **one** run with k-means++ and ten with `init="random"`. scikit-learn also uses a "greedy" k-means++ that tries a few candidates at each pick and keeps the best. The [notebook](notebook.ipynb) tries three settings on eight round blobs with 100 seeds each. One random start comes within 1% of the best inertia 30 times, one k-means++ start 98 times, and ten k-means++ starts all 100 times. Set `n_init=10` or more yourself; on small data the extra runs cost next to nothing.

A centre can also end up with no examples, an **empty cluster**, whose mean is undefined. Start the six walks from centres at (1, 1), (7, 5) and (50, 50): the NumPy function leaves the third centre where it is and ends with clusters of 3, 3 and 0. scikit-learn moves such a centre to an example that lies far from its own centre, and ends with 2, 3 and 1.

**Check yourself:** (1) Under k-means++, what is the probability of picking an example that is already a centre? (2) Why not always take the farthest example?

<details><summary>Answers</summary>

(1) Zero, since its distance to the nearest centre is zero. (2) The farthest example is often an outlier. Chance, weighted by distance, usually picks from a large far-off group.
</details>

### 5. Features, units and scaling

Now a bigger invented file of 200 walks, with length in kilometres and climb in metres.

```python
from sklearn.preprocessing import StandardScaler


def make_walks(n=200, seed=7):
    rng = np.random.default_rng(seed)
    kind = rng.choice(3, n, p=[0.45, 0.3, 0.25])
    km = np.array([5.0, 15.0, 10.0])[kind] + np.array([2.0, 3.0, 2.5])[kind] * rng.normal(size=n)
    climb = np.array([120, 220, 620])[kind] + np.array([70, 100, 130])[kind] * rng.normal(size=n)
    return pd.DataFrame(dict(km=km.clip(1.5).round(1), climb_m=climb.clip(10).round().astype(int)))


walks = make_walks()
versions = [("km and metres", walks), ("metres and metres", walks.assign(km=1000 * walks["km"])),
            ("standardized", StandardScaler().fit_transform(walks))]
for name, table in versions:
    labels = KMeans(n_clusters=3, n_init=10, random_state=0).fit_predict(table)
    parts = walks.groupby(labels).median().sort_values("km")
    print(f"{name:18s}" + "; ".join(f"{km:4.1f} km, {up:3.0f} m up" for km, up in parts.to_numpy()))
```

```text
km and metres      5.7 km, 116 m up;  9.8 km, 619 m up; 13.1 km, 318 m up
metres and metres  5.0 km, 114 m up; 10.1 km, 422 m up; 15.1 km, 260 m up
standardized       5.1 km, 110 m up;  9.9 km, 590 m up; 14.5 km, 216 m up
```

The same walks give three different answers. With kilometres and metres, climb spans hundreds of units and length about twenty, so the groups are three bands of climb. Recording length in metres turns it round and gives three bands of length. After [standardizing](../knn-and-model-evaluation/README.md#2-distance-and-scaling) both count comparably, and the groups are short gentle walks, long gentle walks and hill walks.

Standardizing is a choice too: it says that one standard deviation of length matters as much as one of climb. Other choices matter as much.

- **Which features.** Two near-copies of one measurement (distance and walking time) count that property twice. A feature with no bearing on your question adds noise.
- **Skew.** A log or power [transform](../feature-engineering-and-scaling/README.md#7-transforms-that-change-the-shape) stops a long tail from claiming clusters of its own.
- **Distance.** k-means is built on squared Euclidean distance. For direction-only comparisons such as word counts, scale each row to length 1 first, which makes Euclidean distance follow [cosine distance](../knn-and-model-evaluation/README.md#2-distance-and-scaling).

**Check yourself:** (1) You add the walk's postcode as a number. What happens? (2) Should the scaler be fitted again when new walks arrive to be assigned?

<details><summary>Answers</summary>

(1) Distances between postcode numbers mean nothing, yet they will shape the groups. Leave it out. (2) No. Keep the scaler and centres from fitting, so that old and new walks are measured the same way.
</details>

### 6. Two scores: silhouette and adjusted Rand index

The **silhouette** scores a grouping using only the data. For one example, let $a$ be its mean distance to the others in its own cluster and $b$ its mean distance to the examples of the nearest other cluster:

```math
s = \frac{b - a}{\max(a, b)} .
```

It lies between $-1$ and $1$: near 1 is well inside a cluster, near 0 is on a border, and negative is closer to another cluster. For walk C in the converged six, $a$ is the mean of its distances to A and B, $(1.414 + 1)/2 = 1.207$. The distances to D, E and F are 5, 5.831 and 6.403, so $b = 5.745$ and $s = (5.745 - 1.207)/5.745 = 0.790$, which `silhouette_samples` confirms. The score of a grouping is the average over all examples.

The second score compares two groupings, such as clusters against known types. Plain accuracy does not work, because cluster numbers are arbitrary names. The **adjusted Rand index (ARI)** looks at pairs of examples and asks whether both groupings put a pair together. Ten examples of two types were clustered like this:

| | cluster 0 | cluster 1 | total |
|---|---|---|---|
| type a | 4 | 1 | 5 |
| type b | 0 | 5 | 5 |
| total | 4 | 6 | 10 |

A group of $m$ examples contains $m(m-1)/2$ pairs. Pairs together in both groupings come from the cells: $6 + 0 + 0 + 10 = 16$. Pairs together by type come from the row totals, $10 + 10 = 20$, and by cluster from the column totals, $6 + 15 = 21$. There are 45 pairs in all, so a random grouping with the same group sizes would share about $20 \times 21 / 45 = 9.33$ of them. The index rescales so that chance gives 0 and identical groupings give 1:

```math
\text{ARI} = \frac{16 - 9.33}{(20 + 21)/2 - 9.33} = 0.597 .
```

`accuracy_score` gives this grouping 0.9. Swap the two cluster numbers, which changes nothing about who is grouped with whom, and accuracy falls to 0.1. `adjusted_rand_score` gives 0.597 both times. ARI can also compare 3 clusters with 2 types, and it is slightly negative for worse than chance.

**Check yourself:** (1) What is $s$ when $a = 2$ and $b = 1$? (2) What is the ARI of putting every example in its own cluster, against the two types?

<details><summary>Answers</summary>

(1) $(1 - 2)/2 = -0.5$. (2) 0. No pair is ever together, which is also what chance would give for those group sizes.
</details>

### 7. How many clusters, and are there any?

Inertia cannot choose $k$: it falls as $k$ grows and reaches zero when every example is its own centre. The **elbow method** plots inertia against $k$ and looks for the bend where further clusters stop helping much. The silhouette gives a second view.

A third is **stability**, since real groups should come back when the data changes a little. Resample the rows with replacement (the [bootstrap](../../math/probability-and-statistics/hypothesis-testing-and-confidence-intervals/README.md)), fit again, assign all the original rows with the new model, and compare with the first grouping by ARI. Run all three on the walks, and on 200 points spread evenly over a square, which have no groups.

```python
from sklearn.metrics import adjusted_rand_score, silhouette_samples, silhouette_score


def stability(Z, k, rounds=20, seed=0):
    rng = np.random.default_rng(seed)
    first = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(Z)
    scores = []
    for _ in range(rounds):
        rows = rng.choice(len(Z), len(Z), replace=True)
        again = KMeans(n_clusters=k, n_init=10, random_state=0).fit(Z[rows]).predict(Z)
        scores.append(adjusted_rand_score(first, again))
    return np.mean(scores), np.min(scores)


scaled = StandardScaler().fit_transform(walks)
square = StandardScaler().fit_transform(np.random.default_rng(0).uniform(size=(200, 2)))
print("     walks: inertia, silhouette, mean and worst ARI   |   no groups: the same")
for k in range(2, 7):
    cells = []
    for Z in [scaled, square]:
        model = KMeans(n_clusters=k, n_init=10, random_state=0).fit(Z)
        mean, worst = stability(Z, k)
        cells.append(f"{model.inertia_:6.1f}  {silhouette_score(Z, model.labels_):.2f}  {mean:.2f}  {worst:.2f}")
    print(f"k={k}  {cells[0]}   |   {cells[1]}")
```

```text
     walks: inertia, silhouette, mean and worst ARI   |   no groups: the same
k=2   191.2  0.50  0.96  0.92   |    241.4  0.37  0.56  0.07
k=3    82.7  0.59  0.98  0.93   |    146.0  0.40  0.65  0.27
k=4    65.9  0.51  0.88  0.60   |     97.1  0.41  0.84  0.36
k=5    55.5  0.47  0.80  0.57   |     77.5  0.40  0.75  0.55
k=6    46.3  0.34  0.67  0.50   |     63.9  0.42  0.77  0.52
```

![Three panels. Left: points spread evenly over a square, coloured by k-means into four tidy quarters. Middle: inertia against k falls steeply and then flattens for both the walks and the structureless square. Right: silhouette against k peaks sharply at 3 for the walks and stays near 0.4 for the square.](assets/choosing-k.png)
*k-means cuts an even spread into neat pieces, and its inertia curve still bends. Only the walks have a silhouette that stands well clear.*

The square gets clusters of similar size and an inertia curve with a plausible "elbow", although there is nothing to find. A silhouette of 0.4 is also no proof of groups. What helps is the comparison: the walks reach 0.59 at $k = 3$ and come back almost unchanged under resampling, while the structureless data stays near 0.4 and shifts. Stability alone is not enough either, because a long thin cloud cut in half can be stable.

The last judge is the person who will use the groups. A leaflet with 11 route types is useless however well it scores, and a club with exactly two guides may want two groups. Say so plainly when the number comes from the need and not from the data.

**Check yourself:** (1) Why is "pick the $k$ with the lowest inertia" a bad rule? (2) Your silhouette is highest at $k = 2$, at 0.36. What would you report?

<details><summary>Answers</summary>

(1) It always picks the largest $k$ you try. (2) That there is little evidence of separate groups. Compare with structureless data and check stability before naming any types.
</details>

### 8. Shapes k-means handles badly

k-means gives each example to the nearest centre, so the border between two clusters is a straight line halfway between their centres. That suits round clusters of similar spread and size. The [notebook](notebook.ipynb) builds four invented data sets with two true groups each that break these conditions, and scores four methods by mean ARI over 10 random draws:

| Data | k-means | Ward | single linkage | HDBSCAN |
|---|---|---|---|---|
| a large group and a small one | 0.57 | 0.98 | 0.40 | 0.91 |
| a tight group and a loose one | 0.75 | 0.92 | 0.00 | 0.76 |
| two long parallel bands | 0.00 | 0.01 | 1.00 | 1.00 |
| two curved groups | 0.26 | 0.45 | 0.90 | 1.00 |

![Two rows of four scatter plots. The top row, k-means, takes a slice off the large group, gives part of the loose group to the tight one, and cuts the long bands and curved shapes across. The bottom row, HDBSCAN, follows the small group, the bands and the curves, and marks some points as noise, almost all around the loose group.](assets/shapes.png)
*k-means (top) and HDBSCAN (bottom) on one seed. Colour and marker show the cluster; grey crosses are noise.*

No method wins every row. k-means fails completely on the long bands, because cutting them across gives a lower inertia than following them. The other three methods are the subject of the next two sections. For elongated or unequal elliptical groups, a [Gaussian mixture](../density-estimation-and-gmm/README.md) is another option: a softer relative of k-means that learns a shape for each cluster.

The internal scores share k-means' taste. On the curved data, the silhouette gives the wrong k-means answer 0.515 and the true grouping only 0.346. The silhouette, like the Davies-Bouldin and Calinski-Harabasz scores in `sklearn.metrics`, rewards compact groups that are far apart. Do not use it to compare a density-based method with k-means where long or curved groups are possible.

**Check yourself:** (1) Where is the border between k-means centres at $(0, 0)$ and $(6, 0)$? (2) A curved grouping has a low silhouette. Does that make it wrong?

<details><summary>Answers</summary>

(1) The line $x = 3$, whatever the spreads or sizes of the two clusters. (2) No. The score measures compactness, which curved groups lack.
</details>

### 9. Hierarchical clustering

**Agglomerative** clustering starts with every example as its own cluster and merges the two closest clusters again and again until one is left. The **linkage** says how far apart two clusters are. **Single** linkage uses the closest pair, one example from each, and can follow chains. **Complete** linkage uses the farthest pair and favours compact groups. **Average** linkage takes the mean over all pairs. **Ward** linkage merges the two clusters whose union raises the inertia least, so it leans towards round groups, as k-means does.

Take five points on a line: a = 0, b = 1, c = 3, d = 5.2, e = 9. All linkages first merge a and b (distance 1). Then:

- **single**: c is 2 from the pair {a, b} (to b), d is 2.2 from c, e is 3.8 from d. So c joins, then d, then e: heights 1, 2, 2.2, 3.8.
- **complete**: {a, b} to c is 3 (from a), while c to d is 2.2. So {c, d} forms next. Then {a, b} to {c, d} is 5.2 and {c, d} to e is 6, so the two pairs merge, and e comes last at 9.
- **average**: {c, d} also forms first, since {a, b} to c is $(3 + 2)/2 = 2.5$. Then {a, b} to {c, d} is $(3 + 5.2 + 2 + 4.2)/4 = 3.6$.

```python
from scipy.cluster.hierarchy import fcluster, linkage

line = np.array([0, 1, 3, 5.2, 9]).reshape(-1, 1)
for method in ["single", "complete", "average", "ward"]:
    Z = linkage(line, method=method)          # one row per merge: two clusters, height, size
    groups = fcluster(Z, t=3, criterion="maxclust")
    print(f"{method:9s} heights {Z[:, 2].round(2).tolist()}  three groups {groups.tolist()}")
```

```text
single    heights [1.0, 2.0, 2.2, 3.8]  three groups [1, 1, 1, 2, 3]
complete  heights [1.0, 2.2, 5.2, 9.0]  three groups [1, 1, 2, 2, 3]
average   heights [1.0, 2.2, 3.6, 6.7]  three groups [1, 1, 2, 2, 3]
ward      heights [1.0, 2.2, 5.09, 8.47]  three groups [1, 1, 2, 2, 3]
```

The tree of merges is drawn as a **dendrogram**. Leaves are examples, and the height of each join is the distance at which the two branches merged. **Cutting** the tree with a horizontal line gives one cluster per branch crossed, so one run covers every number of clusters. A long vertical stretch without a join is a hint that the groups below it are well apart. The left-to-right order of the leaves carries little meaning: the two branches of any join can be swapped.

![A dendrogram of 40 walks. Three coloured branches join low down, and two tall joins connect them higher up. A dashed horizontal line cuts the tree across the three branches.](assets/dendrogram.png)
*Ward linkage on 40 standardized walks, drawn with `scipy.cluster.hierarchy.dendrogram`. The dashed cut gives three clusters.*

The price is size. These methods keep the distances between all pairs, so memory grows with $n^2$: 100,000 examples have about 5 billion pairs, some 40 GB. SciPy's running time for the four linkages above also grows with $n^2$. A merge is never undone, so an early poor one stays.

**Check yourself:** (1) Cut the single-linkage tree at height 2.1. Which clusters do you get? (2) You double every coordinate. What changes in the dendrogram?

<details><summary>Answers</summary>

(1) {a, b, c}, {d} and {e}. (2) All heights double and the tree keeps its form. Scaling one feature alone can change it.
</details>

### 10. DBSCAN and HDBSCAN

**DBSCAN** defines a cluster as a crowded region. It has two settings: a radius `eps` and a count `min_samples`.

- A **core point** has at least `min_samples` points within `eps`, counting itself.
- A **border point** is not core but lies within `eps` of a core point.
- Every other point is **noise**, labelled $-1$.

Core points within `eps` of each other share a cluster, and border points join a neighbouring core point. You do not choose the number of clusters. Take points on a line with `eps` = 1.2 and `min_samples` = 3: 1, 2, 3, 4.1, 7, 7.5, 8, 11. Around 2 lie 1, 2 and 3, so 2 is core, and so is 3 (with 2 and 4.1). The points 1 and 4.1 have only two each, but each is next to a core point: border. The points 7, 7.5 and 8 are all core, and 11 is noise. `DBSCAN(eps=1.2, min_samples=3)` from `sklearn.cluster` returns exactly these labels: `0 0 0 0 1 1 1 -1`.

To set the two values, start with `min_samples` around twice the number of features, or more for noisy data. Then find for every point the distance to its `min_samples`-th nearest point (itself included) and sort these distances. Points inside clusters have small values and noise has large ones. A value of `eps` near the bend of this **k-distance plot** (here $k$ means `min_samples`) separates them.

DBSCAN applies one radius everywhere, which is its weakness when clusters differ in density. Here are two tight groups close together and one loose group farther off.

```python
from sklearn.cluster import DBSCAN, HDBSCAN
from sklearn.neighbors import NearestNeighbors

rng = np.random.default_rng(1)
dense = [rng.normal([x, 0], 0.25, (200, 2)) for x in (0, 1.8)]
mixed = np.vstack(dense + [rng.normal([7, 0], 1.5, (150, 2))])      # the last 150 are loose
kdist = NearestNeighbors(n_neighbors=8).fit(mixed).kneighbors(mixed)[0][:, -1]
print("k-distance quantiles 50%, 75%, 90%:", np.quantile(kdist, [0.5, 0.75, 0.9]).round(2))
for model in [DBSCAN(eps=0.3, min_samples=8), DBSCAN(eps=1.0, min_samples=8),
              HDBSCAN(min_cluster_size=30, min_samples=8, copy=True)]:
    found = model.fit_predict(mixed)
    print(f"{type(model).__name__:8s} cluster sizes {np.bincount(found[found >= 0]).tolist()}, "
          f"loose points called noise {np.mean(found[400:] == -1):.0%}")
```

```text
k-distance quantiles 50%, 75%, 90%: [0.11 0.43 0.82]
DBSCAN   cluster sizes [198, 199, 8], loose points called noise 95%
DBSCAN   cluster sizes [401, 134], loose points called noise 10%
HDBSCAN  cluster sizes [129, 198, 199], loose points called noise 14%
```

![Left: two tight blobs close together and one wide loose cloud. Right: the sorted k-distances stay low for about 350 points and then rise, very steeply at the end, with horizontal lines at 0.3 and 1.0.](assets/kdistance.png)
*A radius of 0.3, near the bend, suits the tight groups. The loose group needs a much larger one, which also joins the tight pair.*

With `eps` = 0.3 (the first DBSCAN line) the loose group vanishes into noise. With 1.0 it appears and the two tight groups merge. **HDBSCAN** (in scikit-learn since version 1.3) considers all radii at once and keeps the clusters that persist over a wide range of them. Its main setting, `min_cluster_size`, is the smallest group you care about, and it still labels some points as noise. Pass `copy=True` to avoid a warning about a changing default.

| Method | You choose | Group shapes | Noise | Assigns new rows | Cost as $n$ grows |
|---|---|---|---|---|---|
| k-means | $k$ | round, similar spread | no | yes, `predict` | roughly linear |
| agglomerative | $k$ or a cut height, linkage | depends on linkage | no | no | memory $n^2$ |
| DBSCAN | `eps`, `min_samples` | any, one density | yes | no | up to $n^2$ memory |
| HDBSCAN | `min_cluster_size` | any, varying density | yes | no | up to $n^2$ time |

**Check yourself:** (1) In the line example, what is 4.1 if `min_samples` is 2? (2) Can a border point pull two clusters into one?

<details><summary>Answers</summary>

(1) Core: it has itself and 3 within 1.2. (2) No. Only core points link clusters. A border point within reach of two clusters goes to one of them.
</details>

### 11. Describing the groups for people

A label such as "cluster 2" means nothing to a walker. Give each group its size and typical values **in original units**, and then a name. A shallow [decision tree](../decision-trees/README.md) trained to predict the cluster label turns the grouping into rules.

```python
from sklearn.tree import DecisionTreeClassifier, export_text

walks["type"] = KMeans(n_clusters=3, n_init=10, random_state=0).fit_predict(scaled)
print(walks.groupby("type")[["km", "climb_m"]].median().assign(walks=walks["type"].value_counts()))
tree = DecisionTreeClassifier(max_leaf_nodes=3, random_state=0).fit(walks[["km", "climb_m"]], walks["type"])
print(export_text(tree, feature_names=["km", "climb_m"]), end="")
print(f"the rules match the clusters for {tree.score(walks[['km', 'climb_m']], walks['type']):.0%} of walks")
```

```text
        km  climb_m  walks
type                      
0     14.5    216.0     59
1      5.1    110.0     89
2      9.9    590.5     52
|--- km <= 8.45
|   |--- class: 1
|--- km >  8.45
|   |--- climb_m <= 372.00
|   |   |--- class: 0
|   |--- climb_m >  372.00
|   |   |--- class: 2
the rules match the clusters for 94% of walks
```

In words: a walk of up to about 8.5 km is a short one, and a longer walk is a hill walk if it climbs more than about 370 m. The rules describe the clusters, and their match rate says how faithfully. They are not evidence that the clusters are right.

A tempting next step is to test whether the groups "differ significantly" in the features you clustered on. They will, by construction. k-means with $k = 2$ splits 200 numbers spread evenly between 0 and 1 into a lower and an upper half, and a [t-test](../../math/probability-and-statistics/hypothesis-testing-and-confidence-intervals/README.md) on the two halves then reports a p-value around $10^{-61}$. The test assumes the groups were fixed before anyone looked at the numbers. To learn something about the groups, compare them on information the clustering never saw, such as bookings or ratings, or on new data.

When the examples are people, take more care. A cluster is a summary, and a name like "disengaged" can stick to every member, including those on the border who barely belong. Age, income or address can drive the groups directly or through [proxies](../explainability-and-error-analysis/README.md#3-slices-and-fairness), so check the make-up of each group before anyone acts on it. Say how the groups were made, let people correct their data, and do not decide something important about a person from a group number.

**Check yourself:** (1) The tree matches 94% of walks. Does that show there are three kinds of walk? (2) What could you fairly test between the three groups?

<details><summary>Answers</summary>

(1) No. It shows that simple rules reproduce the labels. A tree can also reproduce a split of structureless data. (2) Something not used to build them, for example how often each walk was chosen last year.
</details>

### 12. Practical matters

**Mixed columns.** A mean of "mud" and "paved" does not exist, and one-hot columns give only a rough distance. **Gower distance** averages one difference per column: for a number, the gap divided by that column's range; for a category, 0 if equal and 1 if not. For a 6 km, 100 m, paved walk that allows dogs and a 10 km, 500 m, muddy one that does too, with ranges of 20 km and 800 m, it is $(0.2 + 0.5 + 1 + 0)/4 = 0.425$. Hierarchical clustering and DBSCAN accept such a distance matrix through `metric="precomputed"`. Another route is **k-prototypes**, a relative of k-means whose centres hold the most common category, in the separate `kmodes` package.

**Large data.** `MiniBatchKMeans` updates the centres from small random batches. It is much faster on large tables and usually ends with slightly higher inertia.

**Outliers.** A mean chases extreme values. Add one walk mistyped as 40 km to the six and k-means with $k = 2$ spends a whole cluster on it. [Check for errors](../data-cleaning/README.md) first. For real but odd cases, use a method with noise, or set aside examples far from every centre and report them.

**New rows.** `predict` gives a new example to the nearest centre, after the same fitted scaling, which a [pipeline](../data-science-stack/README.md#7-pipelines-and-mixed-columns) applies for you. It will assign anything, so look at the distance too: fitted on the walks, the model sends a 40 km route with 1500 m of climb to the nearest type although it lies far from every centre (`transform` gives the distances). DBSCAN, HDBSCAN and agglomerative clustering in scikit-learn have no `predict`. You can train a classifier on their labels, which is a second model with its own errors.

**Clusters as features.** `transform` returns the distances to all the centres, and a simple model can use them as new columns. On the curved data of section 8, distances to 10 centres lift the cross-validation accuracy of logistic regression from 0.88 to 0.95. Fit the clustering inside a pipeline so that cross-validation stays [free of leakage](../knn-and-model-evaluation/README.md#6-data-leakage).

**Vector quantisation** uses the centres as a codebook: store one centre number per example in place of the example. For an image, cluster the pixel colours, then keep a small palette and one palette index per pixel. The [notebook](notebook.ipynb) does this with a picture drawn in NumPy.

**Check yourself:** (1) How many bits per pixel does a palette of 16 colours need? (2) Why must the k-means step sit inside the pipeline for cross-validation?

<details><summary>Answers</summary>

(1) 4, since $2^4 = 16$, plus the palette itself once. (2) Otherwise the centres are fitted using the held-out rows too.
</details>

## Mini-project: route types for a leaflet

The club's secretary asks for route types for next season's leaflet, drawn from 300 routes. She needs few enough to explain (at most six), and each type should cover at least 10% of routes. Fix the rule **before** looking at any score:

1. the smallest cluster holds at least 10% of routes;
2. mean stability is at least 0.9 on each of three resampling seeds;
3. the silhouette beats the best of ten data sets with no groups (one Gaussian cloud with the same correlation);
4. among the $k$ that pass, take the highest silhouette. If none passes, print no types.

```python
routes = make_walks(300, seed=21)
scaler = StandardScaler().fit(routes)
Z = scaler.transform(routes)
passed = {}
for k in range(2, 7):
    model = KMeans(n_clusters=k, n_init=10, random_state=0).fit(Z)
    score = silhouette_score(Z, model.labels_)
    clouds = [np.random.default_rng(s).multivariate_normal([0, 0], np.cov(Z.T), len(Z)) for s in range(10)]
    null = max(silhouette_score(c, KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(c)) for c in clouds)
    steady = [stability(Z, k, seed=s)[0] for s in range(3)]
    smallest = np.bincount(model.labels_).min() / len(Z)
    ok = smallest >= 0.10 and min(steady) >= 0.9 and score > null
    if ok:
        passed[k] = (score, model)
    print(f"k={k}  silhouette {score:.3f} (no groups up to {null:.3f})  "
          f"stability {' '.join(f'{v:.2f}' for v in steady)}  smallest {smallest:.0%}  {'pass' if ok else 'fail'}")

assert passed, "no k passes: print no types"
score, final = passed[max(passed, key=lambda k: passed[k][0])]
for j in range(final.n_clusters):
    part = routes[final.labels_ == j]
    (km_lo, km, km_hi), (up_lo, up, up_hi) = part.quantile([0.1, 0.5, 0.9]).to_numpy().T
    print(f"type {j}: {len(part):3d} routes, {km:4.1f} km ({km_lo:.0f} to {km_hi:.0f}), {up:3.0f} m up ({up_lo:.0f} to {up_hi:.0f})")
steep = routes[["km"]].assign(m_per_km=routes["climb_m"] / routes["km"])
other = KMeans(n_clusters=3, n_init=10, random_state=0).fit_predict(StandardScaler().fit_transform(steep))
border = silhouette_samples(Z, final.labels_) < 0.25
print(f"ARI with the steepness version {adjusted_rand_score(final.labels_, other):.2f}; "
      f"routes near a border {border.sum()} of {len(routes)}")
```

```text
k=2  silhouette 0.511 (no groups up to 0.382)  stability 0.96 0.96 0.97  smallest 49%  pass
k=3  silhouette 0.598 (no groups up to 0.377)  stability 0.98 0.98 0.98  smallest 23%  pass
k=4  silhouette 0.461 (no groups up to 0.355)  stability 0.72 0.76 0.73  smallest 17%  fail
k=5  silhouette 0.399 (no groups up to 0.364)  stability 0.76 0.83 0.83  smallest 12%  fail
k=6  silhouette 0.380 (no groups up to 0.358)  stability 0.69 0.76 0.80  smallest 10%  fail
type 0: 145 routes,  5.5 km (3 to 8), 138 m up (52 to 223)
type 1:  70 routes, 10.5 km (7 to 14), 654 m up (493 to 815)
type 2:  85 routes, 15.4 km (12 to 18), 211 m up (116 to 388)
ARI with the steepness version 0.76; routes near a border 24 of 300
```

**Decision.** Print three types, named from the output: short easy walks, long gentle walks and hill walks, with their typical ranges and no hard limits. Two clusters also passed, but three has the higher silhouette. Total climb is kept because walkers know it from the signs, and a version with climb per kilometre mostly agrees. Routes near a border get a note that they sit between two types, and the route leader has the final word. New routes are assigned with `final.predict` on values passed through `scaler`. Repeat the checks when the file has grown by a season.

## Common mistakes

- **Clustering raw columns in mixed units**, so that the largest numbers decide.
- **Trusting one start**, or taking any output as proof that groups exist.
- **Reading an elbow** that data with no groups would also show.
- **Comparing cluster numbers with labels by accuracy.**
- **Testing the clustered features** for differences between the clusters.
- **Forcing every example into a group** when some belong to none.

## Why this matters for AI/ML

Clustering is a fast way to see what a large collection holds: kinds of support requests, recurring failure patterns in logs, near-duplicate images. Deep learning models turn text or images into vectors called [embeddings](../../deep-learning/text-representations/README.md), and clustering those vectors groups items by meaning, with the same checks as above.

Vector quantisation with k-means compresses vectors and speeds up similarity search: compare a query with the centres first, then only with the members of the nearest clusters. k-means also alternates between assigning examples and re-estimating centres. The [EM algorithm](../density-estimation-and-gmm/README.md) does the same with fractions of membership, and k-means is its hard-assignment relative.

## Summary

Clustering proposes groups for data with no target, and your features, scaling and distance decide what "close" means. k-means alternates assignment and mean updates, lowers inertia at every step and can stop at a poor local minimum, so use k-means++ and several starts. It favours round, similar groups. Agglomerative clustering builds a tree you can cut anywhere, DBSCAN finds dense regions and leaves noise out, and HDBSCAN copes with differing densities. Choose and check clusters with the silhouette, a comparison with structureless data, stability under resampling and the needs of whoever will use them. Describe them in original units.

## Further reading

Free books, papers and documentation pages are listed in [resources.md](resources.md).

## Practice

- [Notebook](notebook.ipynb): group the tracks of a community radio station, and shrink the colours of a picture.

  | Lesson section | Notebook section |
  |---|---|
  | 2 to 4. k-means | 1. Watch k-means move, 2. Starting centres |
  | 5 to 7. Scaling, scores, choosing | 3. Radio tracks and scaling, 4. How many groups |
  | 8 to 10. Other methods | 5. Awkward shapes, 6. Dendrogram, 7. DBSCAN and HDBSCAN |
  | 11 and 12. Use | 8. Describe the groups, 9. A palette from k-means |

- [Exercises](exercises/problems.md) (with [solutions](exercises/solutions.md)): ten problems, easy to harder.
- [Assignment](assignment.md): sort soil samples into groups for advice, and hold back the faulty ones.

---

[← Previous: Density Estimation and GMM](../density-estimation-and-gmm/README.md) | [Next: Reinforcement Learning Intro →](../reinforcement-learning-intro/README.md)
