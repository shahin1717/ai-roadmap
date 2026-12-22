# Resources: Random Variables

Titles, authors, chapter pointers, and free links only. Items marked *(library)* are good books that are not free to download; borrow or buy them if you can.

## Read

| Source | Where to look | Covers |
|---|---|---|
| Pishro-Nik, *Introduction to Probability, Statistics, and Random Processes* (free online) | [3.1.1 Random Variables](https://www.probabilitycourse.com/chapter3/3_1_1_random_variables.php), [3.1.3 Probability Mass Function](https://www.probabilitycourse.com/chapter3/3_1_3_pmf.php), [3.2.1 Cumulative Distribution Function](https://www.probabilitycourse.com/chapter3/3_2_1_cdf.php) | Sections 1 to 3 of this page |
| Same book (free online) | [4.1.0 Continuous Random Variables](https://www.probabilitycourse.com/chapter4/4_1_0_continuous_random_vars_distributions.php), [4.1.1 Probability Density Function](https://www.probabilitycourse.com/chapter4/4_1_1_pdf.php), [4.1.3 Functions of Continuous Random Variables](https://www.probabilitycourse.com/chapter4/4_1_3_functions_continuous_var.php), [4.3.1 Mixed Random Variables](https://www.probabilitycourse.com/chapter4/4_3_1_mixed.php) | Densities, the change of variables, and mixed variables |
| Deisenroth, Faisal & Ong, *Mathematics for Machine Learning* ([free PDF](https://mml-book.com)) | Ch. 6 (Probability and Distributions): 6.1 Construction of a Probability Space; 6.2 Discrete and Continuous Probabilities; 6.7 Change of Variables/Inverse Transform | Random variables, PMF and PDF, and transformations, with machine learning in mind |
| Wasserman, *All of Statistics* *(library)* | Ch. 2 (Random Variables): 2.1 Introduction; 2.2 Distribution Functions and Probability Functions; 2.11 Transformations of Random Variables | A compact and precise treatment of CDFs, quantiles and transformations |
| Wackerly, Mendenhall & Scheaffer, *Mathematical Statistics with Applications* *(library)* | 3.1 Basic Definition; 3.2 The Probability Distribution for a Discrete Random Variable; 4.2 The Probability Distribution for a Continuous Random Variable; 4.11 (mixed distributions); 6.1 to 6.4 (functions of random variables) | Many worked exercises on each idea |

## Courses and video

- MIT OpenCourseWare, *18.05 Introduction to Probability and Statistics*, [readings and class materials](https://ocw.mit.edu/courses/18-05-introduction-to-probability-and-statistics-spring-2022/pages/classes-reading-and-in-class-materials/): the classes on discrete random variables, continuous random variables, and manipulating random variables.
- 3Blue1Brown, [Why "probability of 0" does not mean "impossible"](https://www.3blue1brown.com/lessons/pdfs): a visual introduction to densities.

## Try

- Brown University, [Seeing Theory: probability distributions](https://seeing-theory.brown.edu/probability-distributions/index.html): interactive pictures of random variables, PMFs, densities and CDFs.
- SciPy documentation: [the `scipy.stats` tutorial](https://docs.scipy.org/doc/scipy/tutorial/stats.html), where `pdf`, `pmf`, `cdf` and `ppf` (the quantile function) match the objects in this topic, and [`scipy.stats.ecdf`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ecdf.html) for the empirical CDF.
- NumPy documentation: [`Generator.choice`](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.choice.html) for sampling from a PMF, [`searchsorted`](https://numpy.org/doc/stable/reference/generated/numpy.searchsorted.html) for the CDF lookup, and [`quantile`](https://numpy.org/doc/stable/reference/generated/numpy.quantile.html), with its list of quantile methods.

## Going further

- Holtzman, Buys, Du, Forbes and Choi, *The Curious Case of Neural Text Degeneration* ([arXiv:1904.09751](https://arxiv.org/abs/1904.09751)): how the way you sample tokens changes the text a language model writes.
- Papamakarios, Nalisnick, Rezende, Mohamed and Lakshminarayanan, *Normalizing Flows for Probabilistic Modeling and Inference* ([arXiv:1912.02762](https://arxiv.org/abs/1912.02762)): change of variables turned into a family of models.

## Where this topic is used later

- [Probability distributions](../probability-distributions/README.md)
- [Expectation, variance and covariance](../expectation-variance-and-covariance/README.md)
- [Estimation and MLE](../estimation-and-mle/README.md)
- [Markov chains and sampling](../markov-chains-and-sampling/README.md)
- [Generative models](../../../deep-learning/generative-models/README.md)
