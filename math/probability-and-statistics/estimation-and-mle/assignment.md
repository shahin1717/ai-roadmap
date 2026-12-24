# Assignment: When Should the Nozzles Be Replaced?

A small print farm runs identical 3D printers. A nozzle that clogs in the middle of a job ruins the print, so the owner wants to replace nozzles on a schedule. She asks: after how many printing hours has one nozzle in ten clogged, and how sure are you? It takes about 90 minutes and needs NumPy, SciPy and Matplotlib. Back to the [topic](README.md).

## The data

The data are invented. This function creates them. Run it and work from the array it returns. The numbers inside are the "truth", so try not to study them until you have finished.

```python
import numpy as np


def make_hours(seed=21, n=60):
    rng = np.random.default_rng(seed)
    return np.round(115.0 * rng.weibull(1.7, n), 1)


hours = make_hours()
```

Each value is the number of printing hours until one nozzle clogged. Every nozzle was run until it clogged, and nozzles do not affect one another.

## Two models to consider

Propose **two** families for a positive waiting time and say why each is plausible. One must have a maximum likelihood estimator that you can derive by hand. For the other, find it numerically. These are candidates.

| Family | Density for $x \gt 0$ | `scipy.stats` |
|---|---|---|
| Exponential, rate $\lambda$ | $\lambda e^{-\lambda x}$ | `expon(scale=1/lam)` |
| Gamma, shape $\alpha$, rate $\lambda$ | $\lambda^\alpha x^{\alpha-1} e^{-\lambda x}/\Gamma(\alpha)$ | `gamma(a=alpha, scale=1/lam)` |
| Weibull, shape $k$, scale $c$ | $(k/c)(x/c)^{k-1} e^{-(x/c)^k}$ | `weibull_min(c=k, scale=c)` |
| Lognormal | $\ln x$ is $N(\mu, \sigma^2)$ | `lognorm(s=sigma, scale=np.exp(mu))` |

The Weibull is new here. Its CDF is $1 - e^{-(x/c)^k}$. Shape $1$ gives the exponential, and a shape above $1$ means an old nozzle is more likely to clog in the next hour than a new one. In `scipy` the argument named `c` is the shape, not our scale $c$.

## Tasks

1. **Look.** Report the mean, median, standard deviation, minimum and maximum. Draw a histogram and the empirical CDF (the share of nozzles clogged by each time). Which features of the data should a model reproduce?
2. **By hand.** Write the log-likelihood of your first model, derive the MLE, check that it is a maximum, and compute it.
3. **By computer.** Write the negative log-likelihood of your second model, minimise it with `scipy.optimize.minimize`, and confirm the result with the `fit` method of the `scipy.stats` family (use `floc=0`).
4. **Compare.** Plot both fitted densities over the histogram and both fitted CDFs over the empirical CDF. Report both maximised log-likelihoods. If one family contains the other, is the gain from the extra parameter more than $1.92$, the threshold of the likelihood-ratio rule with one degree of freedom?
5. **Standard errors, two ways.** For every parameter of both models, compute a standard error (a) from the curvature (Fisher information by formula, or a numerical Hessian) and (b) by the [bootstrap](../hypothesis-testing-and-confidence-intervals/README.md#10-testing-by-simulation): resample the $60$ values with replacement at least $2000$ times and refit each time. Give 95% intervals both ways and comment on any difference.
6. **The owner's number.** For each model, find the time $t_{10}$ by which 10% of nozzles have clogged (solve $F(t_{10}) = 0.1$ and use invariance). Attach a bootstrap interval to each.
7. **Recommendation.** In one short paragraph, tell the owner which model you trust, when to replace, and what could make your answer wrong. Think about other filaments or temperatures, nozzles still working when the data are collected, and how much $60$ values can say about early failures.

## What to hand in

A short notebook or script that runs top to bottom, with the plots from tasks 1 and 4, a small table of estimates and intervals, and the paragraph from task 7.

## Stretch (optional)

- Simulate $1000$ new datasets from your fitted second model and refit each one (a **parametric bootstrap**). Compare its standard errors with those of task 5.
- Suppose the study had stopped at $150$ hours, with some nozzles still working. Each of those contributes $P(X \gt 150)$ to the likelihood, not a density. Refit your models this way, and then try the wrong approach of dropping those nozzles. What happens to the mean lifetime?
