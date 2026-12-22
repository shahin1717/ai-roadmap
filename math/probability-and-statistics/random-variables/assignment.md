# Assignment: A Model of Session Length

You will turn a sketch of how long people stay in an app into a proper probability model: normalise it, derive its CDF and quantile function, sample from it, check the sampler, and change its scale. It takes about 60 to 90 minutes and needs NumPy, SciPy and Matplotlib. Back to the [topic](README.md).

## The model

The numbers are invented for this exercise. Let $T$ be the length of one app session in minutes. Very short sessions are rare, the density rises for two minutes, and then a long tail falls off. No session lasts longer than $30$ minutes.

```math
f(t) = \begin{cases}
c\,t & 0 \le t \le 2 \\
8c/t^2 & 2 < t \le 30 \\
0 & \text{otherwise.}
\end{cases}
```

## Tasks

1. **Normalise.** Check that the two pieces agree at $t = 2$. Find $c$ by hand, then confirm the total area with `scipy.integrate.quad`. Plot the density.
2. **CDF.** Derive $F(t)$ for every real $t$ by hand. Check that $F$ is continuous at $t = 2$ and equals $1$ at $t = 30$. Compute $P(1 < T \le 5)$ with $F$ and again by numerical integration.
3. **Quantiles.** Derive $Q(q)$ by hand. Report the median and the p95 in minutes. Check numerically that $F(Q(q)) = q$ for many values of $q$ with `np.allclose`.
4. **Sampler.** Write `sample(n)` using only `rng.random` from a seeded generator and your $Q$. Draw $100000$ sessions. Plot a histogram with `density=True` under your density curve.
5. **Check it.** Plot the empirical CDF against $F$ for $n = 100$ and $n = 100000$, and print the largest gap for each. Compare the sample median and p95 with your exact values.
6. **Seconds.** Let $S = 60T$. Write down $f_S$ with its units, and state the median and p95 of $S$ without new calculations. Confirm with a histogram.
7. **Log scale.** Let $Y = \ln T$, for $T > 0$. Derive $f_Y$ with the change-of-variables formula, giving the range of $y$ for each piece. Plot it over a histogram of the log samples. On the same axes, plot $f(e^y)$, the version with the Jacobian forgotten, and compute the area under each curve.
8. **Explain.** In 4 to 6 sentences: why do the two curves in task 7 differ, and why is the median of $Y$ just $\ln$ of the median of $T$ while the height of the density at matching points changes?

## What to hand in

A short notebook or script that runs top to bottom, with your plots, the hand derivations for tasks 1 to 3 and 6 to 7, and your answer to task 8.

## Stretch (optional)

Suppose a fraction $0.15$ of app opens close at once, so they have length exactly $0$, and the rest follow $f$. Write the CDF of this mixed variable, extend `sample(n)` to handle it, and find its median. Why is there no single density for it?
