# Assignment: How Far From the Router Can a Desk Be?

A small office keeps losing video calls. You have a record of calls made at different distances from the router and must say how far away a desk can be before the chance of a dropped call passes $`20\%`$. You will answer by writing your own Metropolis sampler and checking it against a grid. It takes about 90 to 120 minutes and needs NumPy, SciPy and Matplotlib. Back to the [topic](README.md).

## The data

The data are invented.

```python
import numpy as np

distance = np.array([2, 4, 6, 8, 10, 12, 14, 16])         # metres from the router
calls = np.array([30, 35, 40, 38, 30, 25, 20, 12])        # calls made at that distance
drops = np.array([0, 3, 6, 3, 7, 15, 15, 10])             # calls that dropped
```

## The model

At distance $d$ each call drops with probability $p(d)$, independently, where

```math
p(d) = \frac{1}{1 + e^{-(a + b d)}}.
```

So the number of drops at each distance is binomial. Before seeing the data, take $a \sim \mathcal{N}(0, 5^2)$ and $b \sim \mathcal{N}(0, 1^2)$, independent. The posterior of $(a, b)$ has no named form.

## Tasks

1. **The target.** Write a function that returns the logarithm of likelihood times prior at $(a, b)$, leaving out constants. Work with logarithms throughout: with $z = a + bd$, `np.logaddexp(0, -z)` equals $-\ln p(d)$ and `np.logaddexp(0, z)` equals $-\ln(1 - p(d))$.
2. **Grid answer.** Evaluate the target on a fine grid of $a$ and $b$ values, turn it into probabilities that add to $1$, and find the means, standard deviations and correlation of $a$ and $b$. Draw contours. Check that the probability on the edges of your grid is negligible.
3. **Sampler.** Write a random-walk Metropolis sampler for the pair. Propose independent normal steps for $a$ and $b$, with a step size for each, and return the chain and the acceptance rate. Do not use a sampling library.
4. **Tune.** Try at least three pairs of step sizes, one clearly too small and one clearly too large. For each, report the acceptance rate and draw trace plots. Choose one and say why.
5. **Several chains.** Run four chains from starts far apart. Plot them together, decide how much burn-in to discard and compare the four means. Compute R-hat for $a$ and for $b$: with $m$ chains of length $n$, let $W$ be the average of the variances within chains, $B$ be $n$ times the variance of the chain means, and $`\hat R = \sqrt{((n-1)W/n + B/n)/W}`$.
6. **Uncertainty of the estimates.** Compute the autocorrelations, the effective sample size of each parameter and the Monte Carlo standard error, $`\text{sd}/\sqrt{n_{\text{eff}}}`$. Do your means agree with the grid to within about three such errors?
7. **The answer.** The drop probability equals $0.2$ at $`d_{20} = (\ln 0.25 - a)/b`$. Compute it for every sample. Report the median, a $`95\%`$ interval and the probability that $`d_{20}`$ is at least $8$ metres. Also check how often $b$ is positive, since the formula only means "desks closer than this are fine" when it is.
8. **A better coordinate.** Replace $d$ by $d - 9$ in the model, so that the intercept describes a desk at $9$ metres (keep the same priors on the two new parameters, which changes the model a little). Re-tune, and compare the correlation of the parameters and the effective sample size with before. Explain the difference.
9. **Explain it.** In at most $150$ words, tell the office manager what you found, how sure you are and what you would measure next. Do not use the words "prior", "posterior" or "likelihood".

## What to hand in

A notebook or script that runs top to bottom with a fixed seed, with the contour plot, the trace plots and your answers to each task.

## Check your work

- The log target is finite at every point you evaluate, including extreme ones such as $a = -30$.
- A rejected proposal appears in the chain as a repeat of the previous point.
- Grid and sampler agree, and running the code twice gives the same numbers.
- You report intervals and Monte Carlo errors, and you do not claim that the diagnostics prove convergence.

## Stretch (optional)

- Replace the independent steps by correlated ones, using the Cholesky factor of a covariance matrix estimated from a pilot run. How does the effective sample size change?
- Write a sampler that updates one parameter at a time and compare.
