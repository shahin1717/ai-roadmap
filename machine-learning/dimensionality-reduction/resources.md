# Resources: Dimensionality Reduction

Titles, authors, chapter pointers, and free links only.

## Read

| Source | Where to look | Covers |
|---|---|---|
| James, Witten, Hastie, Tibshirani and Taylor, *An Introduction to Statistical Learning with Applications in Python* ([free from the authors](https://www.statlearning.com/)) | 12.2 (principal components analysis), 6.3 (dimension reduction in regression), 6.4 (high dimensions), 4.4 (linear discriminant analysis) | PCA, the proportion of variance explained, scaling, LDA |
| Deisenroth, Faisal and Ong, *Mathematics for Machine Learning* ([free online](https://mml-book.com/)) | Chapter 10, especially 10.2 (maximum variance), 10.3 (projection) and 10.6 (PCA in practice) | Both derivations of PCA, in full |
| Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning*, 2nd ed. ([free from the authors](https://hastie.su.domains/ElemStatLearn/)) | 2.5 (local methods in high dimensions), 4.3 (LDA), 14.5 (principal components, including kernel PCA), 14.9 (nonlinear dimension reduction) | A more advanced treatment |
| Stanford CS229, [main lecture notes](https://cs229.stanford.edu/main_notes.pdf) | The chapter on principal components analysis | A short second derivation |

## Papers and articles

| Source | Covers |
|---|---|
| van der Maaten and Hinton, [Visualizing Data using t-SNE](https://www.jmlr.org/papers/v9/vandermaaten08a.html), *Journal of Machine Learning Research*, 2008 | The t-SNE method and perplexity |
| Wattenberg, Viégas and Johnson, [How to Use t-SNE Effectively](https://distill.pub/2016/misread-tsne/), *Distill*, 2016 | Interactive demonstrations of how t-SNE maps mislead |
| McInnes, Healy and Melville, [UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction](https://arxiv.org/abs/1802.03426) | The UMAP method |
| Coenen and Pearce, [Understanding UMAP](https://pair-code.github.io/understanding-umap/) | UMAP with pictures you can play with, and how to read it |

## Look up

- scikit-learn user guide: [matrix decomposition](https://scikit-learn.org/stable/modules/decomposition.html) (PCA, incremental PCA, kernel PCA, truncated SVD), [manifold learning](https://scikit-learn.org/stable/modules/manifold.html) (t-SNE) and [linear discriminant analysis](https://scikit-learn.org/stable/modules/lda_qda.html).
- scikit-learn reference: [`PCA`](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html), [`TruncatedSVD`](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.TruncatedSVD.html) and [`TSNE`](https://scikit-learn.org/stable/modules/generated/sklearn.manifold.TSNE.html).
- NumPy: [`linalg.svd`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.svd.html).
- [UMAP documentation](https://umap-learn.readthedocs.io/en/latest/), if you choose to install `umap-learn`.

## Try

- Victor Powell and Lewis Lehe, [Principal Component Analysis explained visually](https://setosa.io/ev/principal-component-analysis/): drag points and watch the components move.
- scikit-learn example: [importance of feature scaling](https://scikit-learn.org/stable/auto_examples/preprocessing/plot_scaling_importance.html).
- scikit-learn example: [choosing the number of components with probabilistic PCA and cross-validation](https://scikit-learn.org/stable/auto_examples/decomposition/plot_pca_vs_fa_model_selection.html).
- scikit-learn example: [t-SNE at several perplexities](https://scikit-learn.org/stable/auto_examples/manifold/plot_t_sne_perplexity.html).
- scikit-learn example: [kernel PCA](https://scikit-learn.org/stable/auto_examples/decomposition/plot_kernel_pca.html).

## Where this topic is used later

- [Density estimation and GMM](../density-estimation-and-gmm/README.md)
- [Clustering](../clustering/README.md)
- [Text representations](../../deep-learning/text-representations/README.md)
