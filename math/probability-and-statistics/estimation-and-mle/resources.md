# Resources: Estimation and MLE

Titles, authors, chapter pointers, and free links only. Items marked *(library)* are good books that are not free to download; borrow or buy them if you can.

## Read

| Source | Where to look | Covers |
|---|---|---|
| Pishro-Nik, *Introduction to Probability, Statistics, and Random Processes* ([free online](https://www.probabilitycourse.com/)) | [8.2.1 Evaluating estimators](https://www.probabilitycourse.com/chapter8/8_2_1_evaluating_estimators.php), [8.2.2 Point estimators for mean and variance](https://www.probabilitycourse.com/chapter8/8_2_2_point_estimators_for_mean_and_var.php) | Sections 1 to 4 |
| Same book | [8.2.3 Maximum likelihood estimation](https://www.probabilitycourse.com/chapter8/8_2_3_max_likelihood_estimation.php), [8.2.4 Asymptotic properties of MLEs](https://www.probabilitycourse.com/chapter8/8_2_4_asymptotic_probs_of_MLE.php) | Sections 6 to 10 |
| Same book | [8.3 Interval estimation](https://www.probabilitycourse.com/chapter8/8_3_0_interval_estimation.php), [9.1.2 MAP estimation](https://www.probabilitycourse.com/chapter9/9_1_2_MAP_estimation.php) | Sections 11 and 12 |
| Wasserman, *All of Statistics* (Springer, 2004) *(library)* | 6.3 (point estimation and confidence sets); Ch. 8 (the bootstrap); 9.2 (method of moments), 9.3 to 9.8 (maximum likelihood, asymptotic normality), 9.10 (several parameters), 9.12 (checking assumptions) | A compact and precise version of the topic, with the conditions stated |
| Wackerly, Mendenhall & Scheaffer, *Mathematical Statistics with Applications*, 7th ed. *(library)* | 8.2 to 8.6 (bias, MSE, intervals); 9.2 and 9.3 (efficiency, consistency); 9.6 to 9.8 (moments and maximum likelihood) | Slower, with many exercises |
| Deisenroth, Faisal & Ong, *Mathematics for Machine Learning* ([free PDF](https://mml-book.com)) | 8.3 (Parameter Estimation); 9.2 (Parameter Estimation for linear regression) | Maximum likelihood and MAP in machine learning notation |
| Jurafsky and Martin, *Speech and Language Processing* ([free draft](https://web.stanford.edu/~jurafsky/slp3/)) | The chapter on n-gram language models | Maximum likelihood counts, zeros, smoothing and perplexity |

## Watch

- MIT OpenCourseWare, [*18.650 Statistics for Applications*](https://ocw.mit.edu/courses/18-650-statistics-for-applications-fall-2016/): the [lecture videos](https://ocw.mit.edu/courses/18-650-statistics-for-applications-fall-2016/video_galleries/lecture-videos/) on parametric inference, maximum likelihood and the method of moments (lectures 3 to 6). Pitched at a higher level than this page.
- MIT OpenCourseWare, [*18.05 Introduction to Probability and Statistics*](https://ocw.mit.edu/courses/18-05-introduction-to-probability-and-statistics-spring-2022/): class notes and problem sets on maximum likelihood and confidence intervals.

## Try

- Brown University, *Seeing Theory*: [frequentist inference](https://seeing-theory.brown.edu/frequentist-inference/index.html), with interactive point estimation and confidence intervals.
- SciPy documentation: [`optimize.minimize`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html) and [`rv_continuous.fit`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.rv_continuous.fit.html). Read what `floc` fixes before fitting a positive distribution.

## Where this topic is used later

- [Markov chains and sampling](../markov-chains-and-sampling/README.md)
- [Linear regression](../../../machine-learning/linear-regression/README.md)
- [Logistic regression and naive Bayes](../../../machine-learning/logistic-regression-and-naive-bayes/README.md)
- [Density estimation and GMM](../../../machine-learning/density-estimation-and-gmm/README.md)
- [Neural network basics](../../../deep-learning/neural-network-basics/README.md)
