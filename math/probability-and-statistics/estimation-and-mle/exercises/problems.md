# Exercises: Estimation and MLE

Eleven problems, easy to harder. Do the first ten on paper (a calculator is fine, and the [notebook](../notebook.ipynb) only to check), then do the last one in code. Worked answers are in [solutions.md](solutions.md). Give each problem a real attempt before you open them.

Back to the [topic](../README.md).

## Judging estimators

**1. Three thermometer rules.** A sensor gives $n = 10$ independent readings $X_1, \dots, X_{10}$ with mean $\mu$ and standard deviation $2$. Consider three estimators of $\mu$: the average of all ten, $\bar X$; the shrunken average $`0.8\,\bar X`$; and the two-reading average $(X_1 + X_{10})/2$.

- (a) Find the bias, variance and MSE of each at $\mu = 1$ and at $\mu = 10$.
- (b) Imagine the number of readings growing. Which of the rules $\bar X_n$, $`0.8\,\bar X_n`$ and $(X_1 + X_n)/2$ are consistent for every $\mu$?

**2. Two sensors.** Two independent unbiased sensors measure the same length. Their variances are $4$ and $9$. You report $wA + (1-w)B$.

- (a) Show that this is unbiased for every $w$.
- (b) Find the $w$ with the smallest MSE, and that MSE. Why is it smaller than $4$?

**3. A retry counter.** A request needs $0$ retries with probability $2/3$ and $3$ retries with probability $1/3$. You observe $n = 2$ independent requests.

- (a) Find $\mu$ and $\sigma^2$.
- (b) List the possible samples with their probabilities, and compute the expected value of the sample variance $s^2$ and of $s$.

## Building estimators

**4. Moments that contradict the data.** Five values, $2, 3, 3, 4, 13$, are modelled as uniform on $[a, b]$ with both ends unknown.

- (a) Find the method of moments estimates of $a$ and $b$.
- (b) Find the MLEs. What is wrong with the answer in (a)?

**5. Upload attempts.** Each attempt to upload a file succeeds with probability $p$, independently. The number of attempts needed has PMF $(1-p)^{k-1}p$ for $k = 1, 2, \dots$. Six uploads needed $1, 3, 1, 2, 1, 4$ attempts.

- (a) Write the log-likelihood, find $\hat p$, and check that it is a maximum.
- (b) Find the MLE of the probability that an upload needs more than $3$ attempts.
- (c) Find the Fisher information in one upload and an approximate standard error for $\hat p$. (The expected number of attempts is $1/p$.)

**6. Support incidents.** Over $25$ days a team logged $100$ incidents. Model the daily counts as independent Poisson with parameter $\lambda$.

- (a) Find $\hat\lambda$, its standard error, a 95% Wald interval and a one-sided 95% upper bound.
- (b) Estimate the probability of a day with no incident, and turn your interval from (a) into an interval for it.

**7. No failures yet.** A new service ran for $30$ days and failed on none of them. Model each day as failing independently with probability $p$.

- (a) Find the MLE of $p$. Why is the usual Wald interval useless here?
- (b) Find the 95% likelihood-ratio interval.
- (c) Find the MAP estimate with a $\text{Beta}(2, 2)$ prior.

**8. A hidden offset.** A response time has density $e^{-(x - \tau)}$ for $x \ge \tau$, and $0$ below: a fixed network delay $\tau$ plus an exponential wait with rate $1$.

- (a) Show that the MLE of $\tau$ is the smallest of the $n$ observations. Why does setting a derivative to zero fail?
- (b) The smallest value minus $\tau$ is exponential with rate $n$. Find the bias and MSE of the MLE, and of the bias-corrected version.
- (c) Compare with the moment estimator $\bar X - 1$ for $n = 10$.

## Likelihood and loss

**9. A line through the origin.** Measurements $y_i = w x_i + \varepsilon_i$ have independent $N(0, \sigma^2)$ noise and fixed $x_i$. The data are $(x, y) = (1, 2.2), (2, 3.9), (3, 6.1)$.

- (a) Write the negative log-likelihood and derive the MLE of $w$. Then give the MLE of $\sigma^2$.
- (b) Assume $\sigma$ is known. Find the Fisher information about $w$ (the curvature of the NLL) and the standard error of $\hat w$.

**10. Intent classes.** A chatbot logs $100$ messages: $50$ ask about billing, $30$ about delivery and $20$ about other things.

- (a) The model gives the classes probabilities $p_1, p_2, p_3$ that sum to $1$. Find the MLE with a [Lagrange multiplier](../../../calculus-and-optimization/constrained-optimization-and-kkt/README.md).
- (b) Compute the average cross-entropy of this model on the data, and of a model that says $1/3$ for every class.
- (c) Show that the difference in (b) is $\sum \hat p_k \ln(\hat p_k / (1/3))$, a KL divergence.

## Code

**11. Customers who ordered at all.** A shop records orders per month only for customers who placed at least one. A Poisson count with the zeros removed has PMF

```math
P(K = k) = \frac{\lambda^k e^{-\lambda}}{k!\,(1 - e^{-\lambda})}, \qquad k = 1, 2, \dots
```

Among $100$ customers, $52$ ordered once, $31$ twice, $12$ three times, $4$ four times and $1$ five times.

- (a) Show that the score equation is $\lambda/(1 - e^{-\lambda}) = \bar k$. It has no solution by elementary algebra.
- (b) Find $\hat\lambda$ numerically in two ways: by minimising the NLL and by solving the equation with a root finder.
- (c) Get a standard error from the numerical curvature, and a 95% Wald interval.
- (d) Simulate $5000$ datasets with $\lambda = 1$ and $n = 100$. How often does the Wald interval contain $1$?
