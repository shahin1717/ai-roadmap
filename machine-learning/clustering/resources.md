# Resources: Clustering

Titles, authors, chapter pointers, and free links only.

## Read

| Source | Where to look | Covers |
|---|---|---|
| James, Witten, Hastie, Tibshirani and Taylor, *An Introduction to Statistical Learning with Applications in Python* ([free from the authors](https://www.statlearning.com/)) | chapter 12 (unsupervised learning), the sections on clustering | k-means, hierarchical clustering, linkage, practical cautions |
| Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning*, 2nd ed. ([free from the authors](https://hastie.su.domains/ElemStatLearn/)) | 14.3 (cluster analysis) | Dissimilarities, k-means, vector quantisation, practical issues, hierarchical clustering |
| Leskovec, Rajaraman and Ullman, *Mining of Massive Datasets* ([free from the authors](http://www.mmds.org/)) | chapter 7 (clustering) | Clustering when the data is large |

## Papers

- Arthur and Vassilvitskii, [*k-means++: the advantages of careful seeding*](https://theory.stanford.edu/~sergei/papers/kMeansPP-soda.pdf) (2007).
- Ester, Kriegel, Sander and Xu, [*A density-based algorithm for discovering clusters in large spatial databases with noise*](https://cdn.aaai.org/KDD/1996/KDD96-037.pdf) (1996), the DBSCAN paper.
- Kleinberg, [*An impossibility theorem for clustering*](https://www.cs.cornell.edu/home/kleinber/nips15.pdf) (2002): three reasonable wishes that no clustering function can satisfy together. Short and more mathematical.

## Look up

- scikit-learn user guide: [clustering](https://scikit-learn.org/stable/modules/clustering.html), including a comparison of methods and the evaluation scores.
- scikit-learn reference: [`KMeans`](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html).
- SciPy reference: [hierarchical clustering](https://docs.scipy.org/doc/scipy/reference/cluster.hierarchy.html).
- The `hdbscan` library's explanation of [how HDBSCAN works](https://hdbscan.readthedocs.io/en/latest/how_hdbscan_works.html).
- [`kmodes`](https://github.com/nicodv/kmodes), a package with k-modes and k-prototypes for categorical and mixed data.

## Try

- scikit-learn example: [what k-means assumes](https://scikit-learn.org/stable/auto_examples/cluster/plot_kmeans_assumptions.html), with data that breaks each assumption.
- The book's [Python lab for chapter 12](https://islp.readthedocs.io/en/latest/labs/Ch12-unsup-lab.html).

## Related topics

- [Density estimation and GMM](../density-estimation-and-gmm/README.md) comes just before this topic and covers soft cluster membership.
- [Text representations](../../deep-learning/text-representations/README.md) turns text into vectors that can be clustered.
