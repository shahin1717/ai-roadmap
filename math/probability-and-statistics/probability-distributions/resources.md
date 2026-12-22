# Resources: Probability Distributions

Titles, authors, chapter pointers, and free links only. Items marked *(library)* are good books that are not free to download; borrow or buy them if you can.

Parametrisations differ between sources. This topic uses the **rate** $\lambda$ for the exponential and gamma. Wasserman and Wackerly use the **scale** $\beta = 1/\lambda$, as `scipy.stats` does.

## Read

| Source | Where to look | Covers |
|---|---|---|
| Pishro-Nik, *Introduction to Probability, Statistics, and Random Processes* ([free online](https://www.probabilitycourse.com/)) | 3.1.5 [Special discrete distributions](https://www.probabilitycourse.com/chapter3/3_1_5_special_discrete_distr.php) | Bernoulli, binomial, Poisson and others (sections 2 and 3) |
| Same book | [4.2.1 Uniform](https://www.probabilitycourse.com/chapter4/4_2_1_uniform.php), [4.2.2 Exponential](https://www.probabilitycourse.com/chapter4/4_2_2_exponential.php), [4.2.3 Normal](https://www.probabilitycourse.com/chapter4/4_2_3_normal.php), [4.2.4 Gamma](https://www.probabilitycourse.com/chapter4/4_2_4_Gamma_distribution.php) | Sections 4 to 6, with memorylessness |
| Same book | [5.1.1 Joint PMF](https://www.probabilitycourse.com/chapter5/5_1_1_joint_pmf.php), [5.1.3 Conditioning and independence](https://www.probabilitycourse.com/chapter5/5_1_3_conditioning_independence.php), [5.2.0 Two continuous variables](https://www.probabilitycourse.com/chapter5/5_2_0_continuous_vars.php), [5.2.3 Conditioning and independence](https://www.probabilitycourse.com/chapter5/5_2_3_conditioning_independence.php) | Sections 8 to 10 |
| Same book | [5.3.2 Bivariate normal](https://www.probabilitycourse.com/chapter5/5_3_2_bivariate_normal_dist.php) and [11.1.2 The Poisson process](https://www.probabilitycourse.com/chapter11/11_1_2_basic_concepts_of_the_poisson_process.php) | Section 11, and the link between gaps and counts in section 4 |
| Wasserman, *All of Statistics* (Springer, 2004) *(library)* | Ch. 2: 2.3 and 2.4 (important discrete and continuous variables), 2.5 to 2.8 (bivariate, marginal, independent, conditional), 2.10 (two important multivariate distributions) | A compact version of the whole topic |
| Wackerly, Mendenhall & Scheaffer, *Mathematical Statistics with Applications*, 7th ed. *(library)* | 3.4 (binomial), 3.8 (Poisson), 4.4 to 4.7 (uniform, normal, gamma, beta), 5.2 to 5.4 (joint, marginal, conditional, independence), 5.10 (bivariate normal) | Slower, with many exercises |
| Deisenroth, Faisal & Ong, *Mathematics for Machine Learning* ([free PDF](https://mml-book.com)) | Ch. 6: 6.2 (discrete and continuous probabilities), 6.3 (sum and product rule), 6.4.5 (statistical independence), 6.5 (Gaussian distribution), 6.6 (opens with Bernoulli, binomial and beta examples) | The same ideas in machine learning notation |

## Watch

- MIT OpenCourseWare, *18.05 Introduction to Probability and Statistics*: <https://ocw.mit.edu/courses/18-05-introduction-to-probability-and-statistics-spring-2022/>. Class notes and problem sets on discrete and continuous distributions and joint distributions.
- MIT OpenCourseWare, *Introduction to Probability* (RES.6-012): <https://ocw.mit.edu/courses/res-6-012-introduction-to-probability-spring-2018/>. Short lecture videos, including joint distributions and the Poisson process.
- 3Blue1Brown, *Binomial distributions*: <https://www.3blue1brown.com/lessons/binomial-distributions>. A visual introduction to the binomial and to reasoning about an unknown rate.

## Try

- Brown University, *Seeing Theory*, the probability distributions chapter: <https://seeing-theory.brown.edu/probability-distributions/index.html>. Move a parameter and watch the shape change.
- SciPy documentation: the statistics tutorial <https://docs.scipy.org/doc/scipy/tutorial/stats.html> and the reference pages for [`bernoulli`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bernoulli.html), [`binom`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binom.html), [`poisson`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.poisson.html), [`uniform`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.uniform.html), [`expon`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.expon.html), [`norm`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.norm.html), [`gamma`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gamma.html), [`beta`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.beta.html) and [`multivariate_normal`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.multivariate_normal.html).
- NumPy documentation: the random `Generator` <https://numpy.org/doc/stable/reference/random/generator.html>, which draws the samples used in the notebook.

## Where this topic is used later

- [Expectation, variance and covariance](../expectation-variance-and-covariance/README.md)
- [Bayesian probability](../bayesian-probability/README.md)
- [Estimation and MLE](../estimation-and-mle/README.md)
- [Markov chains and sampling](../markov-chains-and-sampling/README.md)
- [Logistic regression and naive Bayes](../../../machine-learning/logistic-regression-and-naive-bayes/README.md)
- [Density estimation and GMMs](../../../machine-learning/density-estimation-and-gmm/README.md)
