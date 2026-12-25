# Resources: Density Estimation and GMM

Titles, authors, chapter pointers, and free links only.

## Read

| Source | Where to look | Covers |
|---|---|---|
| Deisenroth, Faisal and Ong, *Mathematics for Machine Learning* ([free from the authors](https://mml-book.github.io/)) | Chapter 11 (density estimation with Gaussian mixture models) | The mixture model, EM and the hidden-variable view, step by step |
| Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning*, 2nd ed. ([free from the authors](https://hastie.su.domains/ElemStatLearn/)) | 6.6 (kernel density estimation), 6.8 (mixtures), 8.5 (the EM algorithm), 14.3.7 (mixtures as soft k-means) | A more advanced treatment |
| Bishop, *Pattern Recognition and Machine Learning* ([free from Microsoft Research](https://www.microsoft.com/en-us/research/publication/pattern-recognition-machine-learning/)) | 2.5 (nonparametric methods) and chapter 9 (mixture models and EM) | Kernel estimators, EM for mixtures and EM in general |
| MacKay, *Information Theory, Inference, and Learning Algorithms* ([free from the author](https://www.inference.org.uk/mackay/itila/)) | Chapters 20 and 22 | Soft k-means and maximum likelihood clustering, including the collapsing component |

## Look up

- scikit-learn user guide: [density estimation](https://scikit-learn.org/stable/modules/density.html), [Gaussian mixture models](https://scikit-learn.org/stable/modules/mixture.html) and [novelty and outlier detection](https://scikit-learn.org/stable/modules/outlier_detection.html).
- scikit-learn reference: [`KernelDensity`](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KernelDensity.html), [`GaussianMixture`](https://scikit-learn.org/stable/modules/generated/sklearn.mixture.GaussianMixture.html) and [`BayesianGaussianMixture`](https://scikit-learn.org/stable/modules/generated/sklearn.mixture.BayesianGaussianMixture.html).
- SciPy reference: [`gaussian_kde`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gaussian_kde.html), whose bandwidth convention differs, and [`logsumexp`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.logsumexp.html).

## Try

- scikit-learn example: [choosing a mixture with BIC](https://scikit-learn.org/stable/auto_examples/mixture/plot_gmm_selection.html).
- scikit-learn example: [the four covariance types](https://scikit-learn.org/stable/auto_examples/mixture/plot_gmm_covariances.html).
- scikit-learn example: [simple one-dimensional kernel density estimates](https://scikit-learn.org/stable/auto_examples/neighbors/plot_kde_1d.html).
- Matthew Conlen, [an interactive page on kernel density estimation](https://mathisonian.github.io/kde/): move the bandwidth and watch the curve.

## Original papers

- A. Dempster, N. Laird and D. Rubin, "Maximum likelihood from incomplete data via the EM algorithm", *Journal of the Royal Statistical Society, Series B*, 1977. It named the EM algorithm and stated it generally.
- G. Schwarz, ["Estimating the dimension of a model"](https://doi.org/10.1214/aos/1176344136), *The Annals of Statistics*, 1978. The source of BIC.
- C. Keribin, "Consistent estimation of the order of mixture models", *Sankhya, Series A*, 2000. Conditions under which a penalized likelihood such as BIC finds the number of components as the sample grows.

## Where this topic is used later

- [Clustering](../clustering/README.md)
- [Generative models](../../deep-learning/generative-models/README.md)
