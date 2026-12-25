# Exercises: Density Estimation and GMM

Ten problems, easy to harder, set in an invented chocolate workshop. Do the first eight on paper, with a calculator. For the last two you need NumPy, SciPy and scikit-learn. Worked answers are in [solutions.md](solutions.md); give each problem a real attempt before you open them. Back to the [topic](../README.md).

For paper work: the standard normal density is $`K(u) = e^{-u^2/2} / \sqrt{2\pi}`$, with $K(0) = 0.3989$, $K(0.5) = 0.3521$, $K(1) = 0.2420$, $K(1.5) = 0.1295$, $K(2) = 0.0540$ and $K(3) = 0.0044$.

## Warm up

**1. A tall density.** The weight of a truffle from one machine is spread evenly between 11.8 g and 12.2 g.

1. What is the value of the density on that interval, per gram?
2. What share of truffles weigh between 11.9 g and 12.0 g?
3. What is the density value if you measure in kilograms?
4. Which of your answers would change if you changed the unit again?

**2. Two histograms.** Eight truffles weigh 10.2, 10.9, 11.1, 11.8, 12.0, 12.3, 13.7 and 14.1 g. Count them in bins of width 1 g, first with bins starting at 10 and then starting at 9.5. Give the density height of the tallest bin in each case, and say what each picture suggests about the number of groups.

**3. A kernel estimate.** Three truffles weigh 9, 10 and 13 g.

1. With a Gaussian kernel and $h = 1$, compute the estimate at 10 g.
2. Repeat with $h = 2$.
3. A larger batch has $n = 243$, standard deviation 2 and interquartile range 2.68. Compute Silverman's rule $`h = 0.9 \min(s, \text{IQR}/1.34)\, n^{-1/5}`$.

## Core

**4. Mahalanobis distance.** Diameter and height (mm) of good truffles have mean (10, 5) and

```math
\Sigma = \begin{pmatrix} 4 & 2 \\ 2 & 2 \end{pmatrix}.
```

1. Find $\Sigma^{-1}$, then $D^2$ for truffle P = (12, 6) and truffle Q = (12, 4).
2. Both are equally far from the mean on a ruler. How many times as dense is P as Q?
3. The ellipse that holds 90% of a two-dimensional Gaussian has $D^2 = 4.61$. Which truffles are inside it?

**5. Responsibilities.** A mixture of truffle weights has two components: component 1 with weight 0.8, mean 10 and standard deviation 1; component 2 with weight 0.2, mean 14 and standard deviation 2. Remember that a normal density with standard deviation $\sigma$ is $K((x - \mu)/\sigma) / \sigma$.

1. Compute $r_1$ and $r_2$ for a truffle of 12 g.
2. Repeat with both weights 0.5. What changed, and why?

**6. An M step.** Five measurements are 1, 2, 3, 7 and 8, with responsibilities for component 1 of 1.0, 0.9, 0.8, 0.1 and 0.0. Compute $N_1$, $N_2$, both weights, both means and the variance of component 1.

**7. Counting parameters.** A mixture has $K = 3$ components and $p = 4$ features.

1. How many free parameters does it have with `full`, `tied`, `diag` and `spherical` covariances?
2. On $n = 500$ examples the log-likelihood is $-2400$ for `full` and $-2450$ for `diag`. Compute BIC and AIC for both. Do they agree?

**8. Alarms.** A density model flags odd truffles. It catches 90% of the faulty ones and also flags 2% of the good ones.

1. In a batch of 10 000 with 0.5% faulty, how many flags are there, and what is the precision?
2. What is the precision if 5% are faulty?
3. A colleague picks the threshold that gives the best precision and recall on your labelled test set, then reports those numbers. What is wrong?

## Code

**9. Survive the far point.** Take the mixture of problem 5 (with weights 0.8 and 0.2).

1. Compute the responsibilities of $x = 100$ directly from the densities with `scipy.stats.norm`. What happens?
2. Write `responsibilities(x, w, mu, sd)` that works for any `x`, using `norm.logpdf` and `scipy.special.logsumexp`.
3. Which component wins at $x = 100$, and why is that not the one with the nearer mean?

**10. EM with diagonal covariances.** Make the data below. Write EM for two components with a variance for each feature and component, and no covariances. Start from weights (0.5, 0.5), means (11, 8) and (13, 9), and all variances 1. Run 200 iterations. Check your result against `GaussianMixture(covariance_type="diag")` given the same start through `weights_init`, `means_init` and `precisions_init` (a precision is 1 divided by a variance), with `tol=1e-10`.

```python
import numpy as np

rng = np.random.default_rng(4)
dark = rng.normal([11.0, 7.0], [0.6, 0.4], size=(200, 2))     # weight (g), height (mm)
milk = rng.normal([13.0, 9.5], [0.8, 0.9], size=(100, 2))
data = np.vstack([dark, milk])
```
