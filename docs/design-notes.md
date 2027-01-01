# Design notes

Decisions about structure and content, and why we made them.

## Decisions

### Getting started comes first

Beginners need a working Python, Jupyter, and NumPy setup before the math notebooks make sense.

### CNN architectures before detection, segmentation, and pose

Detection, segmentation, and pose models are built on top of backbones like ResNet, so learners should meet the backbones first.

### Papers are matched to the topic where they are taught

Each paper note sits in the topic that actually introduces its idea, not in a reading list for some other week.

### Review weeks become review-and-project topics

This is a self-study guide, so there are no exams or grading. Review topics end with a small project instead.

### Graph neural networks get a full topic

Graphs show up in chemistry, social networks, and recommendations, and the spectral view links back to eigenvalues.

### Deep-learning explainability links back to machine learning

Explainability is taught once in machine-learning/explainability-and-error-analysis; the deep-learning side adds only what is new.

### MLOps includes cloud training and cost management

Shipping a model means paying for compute, so cost is part of the engineering story.

### Only README.md and resources.md are required per topic

Notebooks, exercises, assignments, paper notes, and labs are added only where they add real value.

### Concept ownership

The first topic where a concept appears teaches it fully. Later topics give a short recap, link back, and cover only what is new.

### Software engineering covers what ML work needs

Ten topics, from Python beyond the basics to deployment. It teaches Docker and CI/CD in general; the MLOps topic applies them to models.

## Concept ownership map

The owner topic teaches the concept fully. Later topics give a short recap, link back to the owner, and cover only what is new.

| Concept | Owner topic | Recapped in |
|---|---|---|
| Vectors, dot product, matrix multiplication | [vectors-and-matrices](../math/linear-algebra/vectors-and-matrices/README.md) | every later topic |
| Eigenvalues and eigenvectors | [eigenvalues-and-eigenvectors](../math/linear-algebra/eigenvalues-and-eigenvectors/README.md) | machine-learning/dimensionality-reduction, deep-learning/graph-neural-networks |
| SVD | [singular-value-decomposition](../math/linear-algebra/singular-value-decomposition/README.md) | machine-learning/dimensionality-reduction, deep-learning/gpt-and-efficient-llms (LoRA) |
| Least squares | [projections-and-least-squares](../math/linear-algebra/projections-and-least-squares/README.md) | machine-learning/linear-regression |
| Derivatives and the chain rule | [derivatives-and-taylor-series](../math/calculus-and-optimization/derivatives-and-taylor-series/README.md) | math/calculus-and-optimization/multivariable-calculus, deep-learning/backpropagation |
| Gradients and the Hessian | [multivariable-calculus](../math/calculus-and-optimization/multivariable-calculus/README.md) | deep-learning/backpropagation, deep-learning/optimization |
| Gradient descent, SGD, momentum, Adam | [gradient-descent-and-its-variants](../math/calculus-and-optimization/gradient-descent-and-its-variants/README.md) | machine-learning/linear-regression, deep-learning/optimization |
| Lagrange multipliers and KKT | [constrained-optimization-and-kkt](../math/calculus-and-optimization/constrained-optimization-and-kkt/README.md) | machine-learning/support-vector-machines |
| Events, conditional probability, independence | [probability-basics](../math/probability-and-statistics/probability-basics/README.md) | math/probability-and-statistics/bayesian-probability, machine-learning/logistic-regression-and-naive-bayes |
| Random variables, PMF, PDF, CDF, quantiles | [random-variables](../math/probability-and-statistics/random-variables/README.md) | math/probability-and-statistics/probability-distributions |
| Probability distributions (Bernoulli, Gaussian, ...) | [probability-distributions](../math/probability-and-statistics/probability-distributions/README.md) | machine-learning/logistic-regression-and-naive-bayes, machine-learning/density-estimation-and-gmm |
| Joint, marginal, and conditional distributions | [probability-distributions](../math/probability-and-statistics/probability-distributions/README.md) | math/probability-and-statistics/expectation-variance-and-covariance |
| Expectation, variance, covariance, correlation, covariance matrix | [expectation-variance-and-covariance](../math/probability-and-statistics/expectation-variance-and-covariance/README.md) | math/probability-and-statistics/estimation-and-mle, machine-learning/dimensionality-reduction |
| Law of large numbers, central limit theorem | [expectation-variance-and-covariance](../math/probability-and-statistics/expectation-variance-and-covariance/README.md) | math/probability-and-statistics/hypothesis-testing-and-confidence-intervals, math/probability-and-statistics/markov-chains-and-sampling |
| Bayes' theorem | [bayesian-probability](../math/probability-and-statistics/bayesian-probability/README.md) | machine-learning/logistic-regression-and-naive-bayes |
| Priors, posteriors, conjugacy, credible intervals, Bayesian networks | [bayesian-probability](../math/probability-and-statistics/bayesian-probability/README.md) | math/probability-and-statistics/estimation-and-mle, machine-learning/logistic-regression-and-naive-bayes |
| Standard error, hypothesis tests, confidence intervals, bootstrap | [hypothesis-testing-and-confidence-intervals](../math/probability-and-statistics/hypothesis-testing-and-confidence-intervals/README.md) | math/probability-and-statistics/estimation-and-mle, machine-learning/knn-and-model-evaluation |
| Estimators, bias, MSE, maximum likelihood (MLE), Fisher information | [estimation-and-mle](../math/probability-and-statistics/estimation-and-mle/README.md) | machine-learning/linear-regression, deep-learning/neural-network-basics (loss functions) |
| Markov chains | [markov-chains-and-sampling](../math/probability-and-statistics/markov-chains-and-sampling/README.md) | machine-learning/reinforcement-learning-intro |
| Monte Carlo, multivariate Gaussian, importance sampling, MCMC, Gibbs sampling | [markov-chains-and-sampling](../math/probability-and-statistics/markov-chains-and-sampling/README.md) | machine-learning/density-estimation-and-gmm, deep-learning/generative-models |
| Mutability, sets, comprehensions, generators, type hints, files, CSV and JSON, exceptions, modules and packages | [python-beyond-the-basics](../software-engineering/python-beyond-the-basics/README.md) | every later software-engineering topic |
| Git, branches, pull requests | [git-and-github](../software-engineering/git-and-github/README.md) | software-engineering/docker-deployment-and-ci-cd |
| Classes, properties, special methods, dataclasses, inheritance, composition, polymorphism | [object-oriented-programming](../software-engineering/object-oriented-programming/README.md) | software-engineering/software-design-and-patterns |
| Naming, function design, style tools, code smells, refactoring, technical debt, code review | [clean-code-and-refactoring](../software-engineering/clean-code-and-refactoring/README.md) | software-engineering/software-design-and-patterns |
| Unit tests, pytest, coverage, debugging method, the debugger, logging levels, git bisect | [testing-and-debugging](../software-engineering/testing-and-debugging/README.md) | software-engineering/docker-deployment-and-ci-cd, deep-learning/mlops |
| Coupling, layers, SOLID, dependency injection, function decorators, design patterns | [software-design-and-patterns](../software-engineering/software-design-and-patterns/README.md) | later software-engineering topics |
| Relational tables, SQL, keys, joins, transactions, indexes, normalization, SQL injection | [databases-and-sql](../software-engineering/databases-and-sql/README.md) | machine-learning/data-cleaning |
| HTTP, status codes, REST, API clients, FastAPI and request validation, API keys and tokens | [apis-and-web-services](../software-engineering/apis-and-web-services/README.md) | deep-learning/mlops |
| Threads, processes, the GIL, locks, race conditions, deadlock, queues, executors, asyncio | [concurrency-in-python](../software-engineering/concurrency-in-python/README.md) | deep-learning/mlops |
| Images, containers, Dockerfiles, Compose, GitHub Actions, CI/CD, release strategies, health checks, rollback | [docker-deployment-and-ci-cd](../software-engineering/docker-deployment-and-ci-cd/README.md) | deep-learning/mlops |
| Rules versus learning, kinds of learning, regression versus classification, problem framing, baselines, project workflow | [what-is-machine-learning](../machine-learning/what-is-machine-learning/README.md) | every later ML and DL topic |
| pandas tables, first exploratory plots, the scikit-learn estimator interface, `Pipeline` and `ColumnTransformer` | [data-science-stack](../machine-learning/data-science-stack/README.md) | every later ML topic |
| Nearest neighbours, distance measures | [knn-and-model-evaluation](../machine-learning/knn-and-model-evaluation/README.md) | machine-learning/clustering, machine-learning/dimensionality-reduction |
| Train/validation/test split, cross-validation, data leakage, metrics | [knn-and-model-evaluation](../machine-learning/knn-and-model-evaluation/README.md) | every later ML and DL topic |
| Linear regression as a model, R squared, reading coefficients, residual plots, polynomial and interaction features | [linear-regression](../machine-learning/linear-regression/README.md) | machine-learning/regularization-and-hyperparameter-tuning, machine-learning/feature-engineering-and-scaling |
| Bias-variance trade-off | [knn-and-model-evaluation](../machine-learning/knn-and-model-evaluation/README.md) | machine-learning/regularization-and-hyperparameter-tuning |
| Regularization (L1, L2, weight decay), validation and learning curves, hyperparameter search | [regularization-and-hyperparameter-tuning](../machine-learning/regularization-and-hyperparameter-tuning/README.md) | deep-learning/regularization |
| Logistic regression, log loss, softmax, Naive Bayes, bag of words, TF-IDF, calibration curves | [logistic-regression-and-naive-bayes](../machine-learning/logistic-regression-and-naive-bayes/README.md) | machine-learning/imbalanced-data, deep-learning/neural-network-basics, deep-learning/text-representations |
| Messy types, duplicates, validation rules, missing values and imputation, outliers, encoding categories | [data-cleaning](../machine-learning/data-cleaning/README.md) | machine-learning/feature-engineering-and-scaling, deep-learning/mlops |
| Building features, scaling, power transforms, feature selection | [feature-engineering-and-scaling](../machine-learning/feature-engineering-and-scaling/README.md) | machine-learning/support-vector-machines, deep-learning/neural-network-basics |
| Choosing charts, perception, colour, error bars, misleading charts, Simpson's paradox | [data-visualization](../machine-learning/data-visualization/README.md) | machine-learning/explainability-and-error-analysis |
| Resampling, SMOTE, class weights, threshold moving for rare classes, probability correction | [imbalanced-data](../machine-learning/imbalanced-data/README.md) | machine-learning/gradient-boosting, machine-learning/explainability-and-error-analysis |
| Margins, hinge loss, support vectors, the SVM dual, kernels | [support-vector-machines](../machine-learning/support-vector-machines/README.md) | machine-learning/gradient-boosting |
| Decision trees, Gini impurity, entropy, information gain, pruning, impurity importance | [decision-trees](../machine-learning/decision-trees/README.md) | machine-learning/random-forests-and-bagging, gradient-boosting, explainability-and-error-analysis |
| Bagging, bootstrap samples for models, out-of-bag error, random feature subsets, variance reduction by averaging, voting and stacking | [random-forests-and-bagging](../machine-learning/random-forests-and-bagging/README.md) | machine-learning/gradient-boosting |
| Boosting: AdaBoost, gradient boosting, pseudo-residuals, second-order gain and leaf weights, histogram boosting, quantile intervals, imbalance in tree ensembles | [gradient-boosting](../machine-learning/gradient-boosting/README.md) | machine-learning/explainability-and-error-analysis |
| Histograms and kernel density estimation, Gaussian mixtures, responsibilities, EM, BIC and AIC for the number of components, novelty detection by density | [density-estimation-and-gmm](../machine-learning/density-estimation-and-gmm/README.md) | machine-learning/clustering, deep-learning/generative-models |
| k-means, hierarchical and density-based clustering, silhouette, adjusted Rand index, choosing and checking clusters | [clustering](../machine-learning/clustering/README.md) | machine-learning/density-estimation-and-gmm, deep-learning/text-representations |
| Bandits, Markov decision processes, Bellman equations, value and policy iteration, TD learning, Q-learning, SARSA, a first look at policy gradients | [reinforcement-learning-intro](../machine-learning/reinforcement-learning-intro/README.md) | deep-learning/alignment-and-responsible-ai |
| Neurons and MLPs, activation functions, output layers and losses on logits, tensors and `nn.Module`, the training loop | [neural-network-basics](../deep-learning/neural-network-basics/README.md) | every later DL topic |
| Backpropagation, computational graphs, gradient checking in practice, autograd, vanishing and exploding gradients | [backpropagation](../deep-learning/backpropagation/README.md) | deep-learning/optimization, deep-learning/convolutional-networks, deep-learning/recurrent-networks |
| Weight initialization, `DataLoader` and batch size, learning-rate schedules in PyTorch, AdamW, clipping, debugging a training run | [optimization](../deep-learning/optimization/README.md) | every later DL topic |
| Convolution, pooling, receptive field, shape and parameter arithmetic, upsampling | [convolutional-networks](../deep-learning/convolutional-networks/README.md) | deep-learning/cnn-architectures-and-transfer-learning, deep-learning/detection-segmentation-and-pose, deep-learning/generative-models |
| Dropout, batch and layer normalization, early stopping, label smoothing, mixup | [regularization](../deep-learning/regularization/README.md) | deep-learning/convolutional-networks, cnn-architectures-and-transfer-learning, transformers |
| Data augmentation | [regularization](../deep-learning/regularization/README.md) | deep-learning/augmentation-and-self-supervised-learning |
| PCA, reconstruction error, LDA as a projection, t-SNE, UMAP | [dimensionality-reduction](../machine-learning/dimensionality-reduction/README.md) | deep-learning/text-representations |
| Explainability (SHAP, LIME, error analysis) | [explainability-and-error-analysis](../machine-learning/explainability-and-error-analysis/README.md) | deep-learning/alignment-and-responsible-ai |
| Attention | [attention-and-seq2seq](../deep-learning/attention-and-seq2seq/README.md) | deep-learning/transformers, deep-learning/vision-transformers-and-multimodal |
| CNN architectures, residual connections, transfer learning and fine-tuning, negative transfer, domain shift | [cnn-architectures-and-transfer-learning](../deep-learning/cnn-architectures-and-transfer-learning/README.md) | deep-learning/pretrained-language-models, deep-learning/gpt-and-efficient-llms |
| Boxes and IoU, non-maximum suppression, average precision and mAP, focal loss, segmentation masks, mean IoU and Dice, keypoint heatmaps, PCK and OKS | [detection-segmentation-and-pose](../deep-learning/detection-segmentation-and-pose/README.md) | deep-learning/vision-transformers-and-multimodal |
| Augmentation policies and strength, CutMix, test-time augmentation, pretext tasks, linear probes, contrastive learning (NT-Xent), collapse, pseudo-labels | [augmentation-and-self-supervised-learning](../deep-learning/augmentation-and-self-supervised-learning/README.md) | deep-learning/pretrained-language-models, deep-learning/vision-transformers-and-multimodal |
| Embeddings | [text-representations](../deep-learning/text-representations/README.md) | deep-learning/retrieval-augmented-generation, deep-learning/vision-transformers-and-multimodal |
