# Resources: Expectation Variance and Covariance

Titles, authors, chapter pointers, and free links only. Items marked *(library)* are good books that are not free to download; borrow or buy them if you can.

## Read

| Source | Where to look | Covers |
|---|---|---|
| Pishro-Nik, *Introduction to Probability, Statistics, and Random Processes* ([free online](https://www.probabilitycourse.com/)) | [3.2.2 Expectation](https://www.probabilitycourse.com/chapter3/3_2_2_expectation.php), [3.2.3 Functions of random variables](https://www.probabilitycourse.com/chapter3/3_2_3_functions_random_var.php), [3.2.4 Variance](https://www.probabilitycourse.com/chapter3/3_2_4_variance.php), [4.1.2 Expected value and variance](https://www.probabilitycourse.com/chapter4/4_1_2_expected_val_variance.php) | Sections 1 to 3, discrete and then continuous |
| Same book | [5.3.1 Covariance and correlation](https://www.probabilitycourse.com/chapter5/5_3_1_covariance_correlation.php), [5.1.5 Conditional expectation and variance](https://www.probabilitycourse.com/chapter5/5_1_5_conditional_expectation.php), [6.1.3 Moment generating functions](https://www.probabilitycourse.com/chapter6/6_1_3_moment_functions.php), [6.1.5 Random vectors](https://www.probabilitycourse.com/chapter6/6_1_5_random_vectors.php) | Sections 5 to 8 |
| Same book | [6.2.2 Markov and Chebyshev](https://www.probabilitycourse.com/chapter6/6_2_2_markov_chebyshev_inequalities.php), [6.2.5 Jensen](https://www.probabilitycourse.com/chapter6/6_2_5_jensen's_inequality.php), [7.1.1 Law of large numbers](https://www.probabilitycourse.com/chapter7/7_1_1_law_of_large_numbers.php), [7.1.2 Central limit theorem](https://www.probabilitycourse.com/chapter7/7_1_2_central_limit_theorem.php) | Sections 2 and 9 |
| Wasserman, *All of Statistics* (Springer, 2004) *(library)* | Ch. 3 (Expectation), 3.1 to 3.6; Ch. 4 (Inequalities), 4.1 and 4.2; Ch. 5, 5.3 and 5.4 | A compact and precise version of the whole topic, with the conditions stated |
| Wackerly, Mendenhall & Scheaffer, *Mathematical Statistics with Applications*, 7th ed. *(library)* | 3.3, 3.9, 3.11, 4.3, 4.10; 5.5, 5.7, 5.8, 5.11; 6.5 (method of MGFs); 7.3 and 7.4 (CLT) | Slower, with many exercises |
| Deisenroth, Faisal & Ong, *Mathematics for Machine Learning* ([free PDF](https://mml-book.com)) | Ch. 6, especially 6.4 (Summary Statistics and Independence) | Means, covariance matrices and linear maps in machine learning notation |

## Watch

- MIT OpenCourseWare, [*18.05 Introduction to Probability and Statistics*](https://ocw.mit.edu/courses/18-05-introduction-to-probability-and-statistics-spring-2022/): class notes and problem sets on expectation, variance, covariance and the central limit theorem.
- MIT OpenCourseWare, [*Introduction to Probability* (RES.6-012)](https://ocw.mit.edu/courses/res-6-012-introduction-to-probability-spring-2018/): short lecture videos, including conditional expectation and the laws of large numbers.
- 3Blue1Brown, [*But what is the Central Limit Theorem?*](https://www.3blue1brown.com/lessons/clt): a visual account of section 9.

## Try

- Brown University, *Seeing Theory*: [basic probability](https://seeing-theory.brown.edu/basic-probability/index.html) (expectation and variance) and [probability distributions](https://seeing-theory.brown.edu/probability-distributions/index.html) (including the central limit theorem).
- NumPy documentation: [`var`](https://numpy.org/doc/stable/reference/generated/numpy.var.html), [`cov`](https://numpy.org/doc/stable/reference/generated/numpy.cov.html) and [`corrcoef`](https://numpy.org/doc/stable/reference/generated/numpy.corrcoef.html). Read what `ddof` and `rowvar` do before using them.
- SciPy documentation: [`moment`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.moment.html), [`skew`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.skew.html) and [`kurtosis`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.kurtosis.html), which reports excess kurtosis unless you ask otherwise.

## Going further

- Glorot and Bengio, [*Understanding the difficulty of training deep feedforward neural networks*](https://proceedings.mlr.press/v9/glorot10a.html) (2010): variance of signals and gradients used to choose initial weights.
- He, Zhang, Ren and Sun, [*Delving Deep into Rectifiers*](https://arxiv.org/abs/1502.01852) (2015): the same calculation for ReLU networks.
- Ioffe and Szegedy, [*Batch Normalization*](https://arxiv.org/abs/1502.03167) (2015): standardising inside a network.

## Where this topic is used later

- [Bayesian probability](../bayesian-probability/README.md)
- [Hypothesis testing and confidence intervals](../hypothesis-testing-and-confidence-intervals/README.md)
- [Estimation and MLE](../estimation-and-mle/README.md)
- [Markov chains and sampling](../markov-chains-and-sampling/README.md)
- [Dimensionality reduction](../../../machine-learning/dimensionality-reduction/README.md)
