# Resources: Markov Chains and Sampling

Titles, authors, chapter pointers, and free links only. Items marked *(library)* are good books that are not free to download; borrow or buy them if you can.

## Read

| Source | Where to look | Covers |
|---|---|---|
| Pishro-Nik, *Introduction to Probability, Statistics, and Random Processes* ([free online](https://www.probabilitycourse.com/)) | [11.2.1 Introduction](https://www.probabilitycourse.com/chapter11/11_2_1_introduction.php), [11.2.2 Transition matrix](https://www.probabilitycourse.com/chapter11/11_2_2_state_transition_matrix_and_diagram.php), [11.2.3 Probability distributions](https://www.probabilitycourse.com/chapter11/11_2_3_probability_distributions.php), [11.2.4 Classification of states](https://www.probabilitycourse.com/chapter11/11_2_4_classification_of_states.php), [11.2.6 Stationary and limiting distributions](https://www.probabilitycourse.com/chapter11/11_2_6_stationary_and_limiting_distributions.php) | Sections 1 to 3 |
| Same book | [5.3.2 Bivariate normal](https://www.probabilitycourse.com/chapter5/5_3_2_bivariate_normal_dist.php), [6.1.5 Random vectors](https://www.probabilitycourse.com/chapter6/6_1_5_random_vectors.php), [Chapter 14, simulation using Python](https://www.probabilitycourse.com/chapter14/chapter14.php) | Sections 5, 7 and 8 |
| Wasserman, *All of Statistics* (Springer, 2004) *(library)* | 2.10 (multinomial and multivariate normal), 14.3 and 14.4; 23.2 (Markov chains); Ch. 24 (Monte Carlo, importance sampling, Metropolis-Hastings, Gibbs) | A compact and precise version of the whole topic |
| Wackerly, Mendenhall & Scheaffer, *Mathematical Statistics with Applications*, 7th ed. *(library)* | 5.9 (multinomial), 5.10 (bivariate normal) | Section 6, with exercises |
| Deisenroth, Faisal & Ong, *Mathematics for Machine Learning* ([free PDF](https://mml-book.com)) | 6.5 (Gaussian: marginals, conditionals, sampling), 4.3 (Cholesky decomposition) | Section 7 |
| Art Owen, *Monte Carlo theory, methods and examples* ([free online](https://artowen.su.domains/mc/)) | Ch. 4 (inversion and rejection), Ch. 9 (importance sampling), Ch. 11 (MCMC), Ch. 12 (Gibbs) | Sections 8 to 12, in more depth |
| David MacKay, *Information Theory, Inference, and Learning Algorithms* ([free online](https://www.inference.org.uk/mackay/itila/)) | Ch. 29 (Monte Carlo methods), Ch. 30 (efficient Monte Carlo methods) | Intuition for why sampling gets hard in high dimensions |

## Watch

- MIT OpenCourseWare, [*Introduction to Probability* (RES.6-012)](https://ocw.mit.edu/courses/res-6-012-introduction-to-probability-spring-2018/): short lecture videos, including a unit on Markov chains.

## Try

- Setosa, [*Markov Chains explained visually*](https://setosa.io/ev/markov-chains/): watch a small chain hop between states.
- Chi Feng, [*The Markov-chain Monte Carlo Interactive Gallery*](https://chi-feng.github.io/mcmc-demo/): see random-walk Metropolis, Gibbs and gradient-based samplers explore two-dimensional targets.
- NumPy documentation: [`linalg.cholesky`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.cholesky.html). SciPy documentation: [`multinomial`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.multinomial.html) and [`multivariate_normal`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.multivariate_normal.html).

## Going further

- Stan Development Team, [*Posterior analysis*](https://mc-stan.org/docs/reference-manual/analysis.html): how R-hat and effective sample size are computed in practice.
- Vehtari, Gelman, Simpson, Carpenter and Bürkner, [*Rank-normalization, folding, and localization: an improved R-hat for assessing convergence of MCMC*](https://arxiv.org/abs/1903.08008) (2019).
- Michael Betancourt, [*A Conceptual Introduction to Hamiltonian Monte Carlo*](https://arxiv.org/abs/1701.02434) (2017): the gradient-based method behind modern samplers.
- Holtzman, Buys, Du, Forbes and Choi, [*The Curious Case of Neural Text Degeneration*](https://arxiv.org/abs/1904.09751) (2019): how the choice of sampling rule changes generated text.

## Where this topic is used later

- [Reinforcement learning intro](../../../machine-learning/reinforcement-learning-intro/README.md)
- [Density estimation and GMMs](../../../machine-learning/density-estimation-and-gmm/README.md)
- [Generative models](../../../deep-learning/generative-models/README.md)
