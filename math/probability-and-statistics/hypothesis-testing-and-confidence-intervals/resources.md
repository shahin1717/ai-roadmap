# Resources: Hypothesis Testing and Confidence Intervals

Titles, authors, chapter pointers, and free links only. Items marked *(library)* are good books that are not free to download; borrow or buy them if you can.

## Read

| Source | Where to look | Covers |
|---|---|---|
| Pishro-Nik, *Introduction to Probability, Statistics, and Random Processes* ([free online](https://www.probabilitycourse.com/)) | 8.1.1 [Random sampling](https://www.probabilitycourse.com/chapter8/8_1_1_random_sampling.php) | Section 1 |
| Same book | [8.3 Interval estimation](https://www.probabilitycourse.com/chapter8/8_3_0_interval_estimation.php) and [8.3.3 Confidence intervals for normal samples](https://www.probabilitycourse.com/chapter8/8_3_3_confidence_intervals_for_norm_samples.php) | Section 6, with the chi-square and t distributions |
| Same book | [8.4.1](https://www.probabilitycourse.com/chapter8/8_4_1_intro.php) and [8.4.2 Setting and definitions](https://www.probabilitycourse.com/chapter8/8_4_2_general_setting_definitions.php), [8.4.3 Tests for the mean](https://www.probabilitycourse.com/chapter8/8_4_3_hypothesis_testing_for_mean.php), [8.4.4 P-values](https://www.probabilitycourse.com/chapter8/8_4_4_p_vals.php) | Sections 2 to 4 |
| Wasserman, *All of Statistics* (Springer, 2004) *(library)* | Ch. 8 (the bootstrap); Ch. 10: 10.1 (Wald test), 10.2 (p-values), 10.3 and 10.4 (chi-square), 10.5 (permutation test), 10.7 (multiple testing) | A compact, more mathematical account |
| Wackerly, Mendenhall & Scheaffer, *Mathematical Statistics with Applications*, 7th ed. *(library)* | 7.2 (sampling distributions), 8.5 to 8.8 (confidence intervals), 10.2 to 10.6 and 10.8 (tests), 13.2 to 13.4 and 13.12 (ANOVA), 14.2 to 14.4 (chi-square) | Slower, with many exercises |
| NIST/SEMATECH, *e-Handbook of Statistical Methods*, chapter 7 ([free](https://www.itl.nist.gov/div898/handbook/prc/prc.htm)) | One, two, and three or more processes | A practical reference for sections 4, 5, 7 and 8 |
| Sebastian Raschka, *Model Evaluation, Model Selection, and Algorithm Selection in Machine Learning* ([arXiv](https://arxiv.org/abs/1811.12808)) | The parts on confidence intervals, McNemar's test and comparing models | The AI/ML section of this topic, in more depth |

## Watch and study

- MIT OpenCourseWare, *18.05 Introduction to Probability and Statistics*: <https://ocw.mit.edu/courses/18-05-introduction-to-probability-and-statistics-spring-2022/>. Class notes and problem sets on significance tests and confidence intervals.

## Try

- Brown University, *Seeing Theory*, chapter 4, frequentist inference: <https://seeing-theory.brown.edu/frequentist-inference/index.html>. Interactive confidence intervals and the bootstrap.
- SciPy reference pages: [`binomtest`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html), [`ttest_1samp`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_1samp.html), [`ttest_ind`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_ind.html), [`ttest_rel`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_rel.html), [`chisquare`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.chisquare.html), [`chi2_contingency`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.chi2_contingency.html), [`f_oneway`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.f_oneway.html), [`tukey_hsd`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.tukey_hsd.html), [`permutation_test`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html) and [`bootstrap`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html).

## Where this topic is used later

- [Estimation and MLE](../estimation-and-mle/README.md)
- [KNN and model evaluation](../../../machine-learning/knn-and-model-evaluation/README.md)
- [Regularization and hyperparameter tuning](../../../machine-learning/regularization-and-hyperparameter-tuning/README.md)
