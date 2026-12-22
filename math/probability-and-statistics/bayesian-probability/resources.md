# Resources: Bayesian Probability

Titles, authors, chapter pointers, and free links only. Items marked *(library)* are good books that are not free to download; borrow or buy them if you can.

Notation differs between sources. This topic writes $p(\theta \mid D)$ for a posterior and uses the **rate** form of the gamma distribution.

## Read

| Source | Where to look | Covers |
|---|---|---|
| Pishro-Nik, *Introduction to Probability, Statistics, and Random Processes* ([free online](https://www.probabilitycourse.com/)) | 1.4.2 [Total probability](https://www.probabilitycourse.com/chapter1/1_4_2_total_probability.php), 1.4.3 [Bayes' rule](https://www.probabilitycourse.com/chapter1/1_4_3_bayes_rule.php), 1.4.4 [Conditional independence](https://www.probabilitycourse.com/chapter1/1_4_4_conditional_independence.php) | Sections 1 to 3 |
| Same book | 9.1.0 [Bayesian inference](https://www.probabilitycourse.com/chapter9/9_1_0_bayesian_inference.php), 9.1.1 [Prior and posterior](https://www.probabilitycourse.com/chapter9/9_1_1_prior_and_posterior.php), 9.1.2 [MAP estimation](https://www.probabilitycourse.com/chapter9/9_1_2_MAP_estimation.php), 9.1.9 [Bayesian interval estimation](https://www.probabilitycourse.com/chapter9/9_1_9_bayesian_interval_estimation.php) | Sections 4 to 6 |
| Wasserman, *All of Statistics* (Springer, 2004) *(library)* | 1.7 (Bayes' theorem), Ch. 11 (Bayesian inference), Ch. 17 (directed graphs and conditional independence) | A compact and more formal version of the topic |
| Wackerly, Mendenhall & Scheaffer, *Mathematical Statistics with Applications*, 7th ed. *(library)* | 2.10 (total probability and Bayes' rule), 16.1 to 16.3 (priors, posteriors, credible intervals) | Slower, with many exercises |
| Deisenroth, Faisal & Ong, *Mathematics for Machine Learning* ([free PDF](https://mml-book.github.io/)) | 6.3 (sum rule, product rule, Bayes), 6.6.1 (conjugacy), 8.4 (probabilistic modelling), 8.5 (directed graphical models) | The same ideas in machine learning notation |
| Gelman and others, *Bayesian Data Analysis*, 3rd ed. ([authors' page, free PDF for non-commercial use](https://sites.stat.columbia.edu/gelman/book/)) | Ch. 1 and 2 (probability and single-parameter models) | A deeper next step |
| Jurafsky & Martin, *Speech and Language Processing* ([free draft](https://web.stanford.edu/~jurafsky/slp3/)) | Appendix B, on [naive Bayes and text classification](https://web.stanford.edu/~jurafsky/slp3/B.pdf) | The spam score in full, with smoothing |

## Watch

- 3Blue1Brown, *Bayes theorem, the geometry of changing beliefs*: <https://www.3blue1brown.com/lessons/bayes-theorem/>. A picture of why the prior matters.
- MIT OpenCourseWare, *18.05 Introduction to Probability and Statistics*: <https://ocw.mit.edu/courses/18-05-introduction-to-probability-and-statistics-spring-2022/>. Class notes and problem sets on Bayesian updating, conjugate priors and probability intervals.
- MIT OpenCourseWare, *Introduction to Probability* (RES.6-012): <https://ocw.mit.edu/courses/res-6-012-introduction-to-probability-spring-2018/>. Short lecture videos, including Bayesian inference.

## Try

- Brown University, *Seeing Theory*, the Bayesian inference chapter: <https://seeing-theory.brown.edu/bayesian-inference/index.html>. Change a beta prior and watch the posterior move.
- SciPy documentation for [`beta`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.beta.html), [`betabinom`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.betabinom.html) and [`gamma`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gamma.html).

## Where this topic is used later

- [Hypothesis testing and confidence intervals](../hypothesis-testing-and-confidence-intervals/README.md)
- [Estimation and MLE](../estimation-and-mle/README.md)
- [Markov chains and sampling](../markov-chains-and-sampling/README.md)
- [Logistic regression and naive Bayes](../../../machine-learning/logistic-regression-and-naive-bayes/README.md)
- [Regularization and hyperparameter tuning](../../../machine-learning/regularization-and-hyperparameter-tuning/README.md)
