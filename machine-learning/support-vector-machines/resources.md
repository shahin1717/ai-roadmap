# Resources: Support Vector Machines

Titles, authors, chapter pointers, and free links only.

## Read

| Source | Where to look | Covers |
|---|---|---|
| James, Witten, Hastie, Tibshirani and Taylor, *An Introduction to Statistical Learning with Applications in Python* ([free from the authors](https://www.statlearning.com/)) | Chapter 9: 9.1 (maximal margin), 9.2 (support vector classifiers), 9.3 (kernels), 9.4 (more than two classes), 9.5 (relation to logistic regression), 9.6 (lab) | The same path as this topic, at a similar level. Its `C` is a budget for slack, so a larger `C` means a wider margin there, the opposite of scikit-learn |
| Deisenroth, Faisal and Ong, *Mathematics for Machine Learning* ([free online](https://mml-book.com/)) | Chapter 12: 12.1 to 12.3 (hyperplanes, primal, dual), 12.4 (kernels), 12.5 (numerical solution) | A careful derivation of the primal, the hinge loss view and the dual |
| Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning*, 2nd ed. ([free from the authors](https://hastie.su.domains/ElemStatLearn/)) | 4.5 (separating hyperplanes), 12.1 to 12.3 (support vector classifiers, kernels, SVM regression) | A more advanced treatment, including the SVM as a penalized method |
| Boyd and Vandenberghe, *Convex Optimization* ([free from the authors](https://web.stanford.edu/~boyd/cvxbook/)) | 8.6 (classification) | Margins seen as a geometric optimization problem |
| Hsu, Chang and Lin, *A Practical Guide to Support Vector Classification* ([PDF from the authors](https://www.csie.ntu.edu.tw/~cjlin/papers/guide/guide.pdf)) | Scaling and the search over `C` and `gamma` | Short, practical advice from the authors of LIBSVM |

## Original papers

- Cortes and Vapnik, "Support-vector networks", *Machine Learning* 20 (1995). The soft-margin SVM.
- Chang and Lin, [LIBSVM: a library for support vector machines](https://www.csie.ntu.edu.tw/~cjlin/papers/libsvm.pdf). The solver behind `SVC` and `SVR`.
- Fan, Chang, Hsieh, Wang and Lin, [LIBLINEAR: a library for large linear classification](https://www.csie.ntu.edu.tw/~cjlin/papers/liblinear.pdf). The solver behind `LinearSVC`.
- Shalev-Shwartz, Singer, Srebro and Cotter, [Pegasos: primal estimated sub-gradient solver for SVM](https://home.ttic.edu/~nati/Publications/PegasosMPB.pdf). Stochastic subgradient descent on the hinge loss.

## Look up

- scikit-learn user guide: [support vector machines](https://scikit-learn.org/stable/modules/svm.html) (formulations and practical tips), [probability calibration](https://scikit-learn.org/stable/modules/calibration.html), [kernel approximation](https://scikit-learn.org/stable/modules/kernel_approximation.html) and [stochastic gradient descent](https://scikit-learn.org/stable/modules/sgd.html).
- scikit-learn reference: [`SVC`](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html), [`LinearSVC`](https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html) and [`SVR`](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html).

## Try

- scikit-learn example: [RBF SVM parameters](https://scikit-learn.org/stable/auto_examples/svm/plot_rbf_parameters.html), a larger version of the `C` and `gamma` heat map.
- scikit-learn example: [scaling the regularization parameter](https://scikit-learn.org/stable/auto_examples/svm/plot_svm_scale_c.html), on how `C` depends on the number of examples.
- scikit-learn example: [support vector regression with linear and non-linear kernels](https://scikit-learn.org/stable/auto_examples/svm/plot_svm_regression.html).

## Where this topic is used later

- [Explainability and error analysis](../explainability-and-error-analysis/README.md)
- [Gradient boosting](../gradient-boosting/README.md), the usual alternative on tables
- [Neural network basics](../../deep-learning/neural-network-basics/README.md)
