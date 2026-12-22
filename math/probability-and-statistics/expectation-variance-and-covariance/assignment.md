# Assignment: Which Route Should the Parcels Take?

A small shop ships parcels every day and can use three delivery routes, A, B and C. You have two years of daily average delivery times and have to say which route, or which mix of routes, to use. It takes about 60 to 90 minutes and needs NumPy, SciPy and Matplotlib. Back to the [topic](README.md).

## The data

The data are invented. This function creates them. Run it and work from the arrays it returns. The numbers inside are the "truth", so try not to study them until you have finished.

```python
import numpy as np


def make_days(seed=7, n=730):
    rng = np.random.default_rng(seed)
    storm = (rng.random(n) < 0.15).astype(int)
    traffic = rng.standard_normal(n)
    extra = rng.poisson(np.where(storm == 1, 4.0, 0.3))
    a = 27 + 4 * traffic + 12 * storm - 1.0 * extra + rng.gamma(2.0, 2.0, n)
    b = 34 + 3 * traffic + 6 * storm - 0.8 * extra + rng.normal(0, 2.5, n)
    c = 36 - 2 * traffic + 3 * storm - 0.3 * extra + rng.normal(0, 3.5, n)
    times = np.column_stack([a, b, c])
    return times, storm, extra


times, storm, extra = make_days()
```

Each row is one day. `times` holds the average minutes per parcel on routes A, B and C, `storm` is $1$ on stormy days, and `extra` is the number of on-call couriers the manager brought in that day. In this simulation, days are independent of each other.

## Tasks

1. **One route at a time.** For each route compute the mean, median, standard deviation and skewness, and draw the three histograms on one axis scale. Which route would you pick by the mean alone? What does the mean hide?
2. **Moving together.** Compute the covariance matrix yourself from the centred data (subtract the column means, then use a matrix product and divide by $`n`$). Check it against `np.cov(..., bias=True)`. Then compute the correlation matrix. Which pairs tend to be slow on the same days, and which pair moves in opposite directions?
3. **A mix of routes.** Suppose a third of the parcels go by each route every day, so the day's average time is $(A + B + C)/3$. Find its mean and variance from the mean vector and covariance matrix, using $w^T \mu$ and $w^T \Sigma w$ with weights $w$. Confirm both from the daily series. What would you have reported had you ignored the covariances?
4. **Check on new days.** Generate $100000$ new days with `make_days(seed=1, n=100_000)` and compare the mean and variance of the same mix with your values from task 3.
5. **The steadiest mix.** Search all weights in steps of $0.01$ with $w_A, w_B, w_C \ge 0$ and sum $1$, and find the mix with the smallest variance. Compare with the formula $`w = \Sigma^{-1}\mathbf{1} / (\mathbf{1}^T \Sigma^{-1} \mathbf{1})`$, where $\mathbf{1}$ is a vector of ones (it ignores the $w \ge 0$ condition). Evaluate your mix on the new days. What do you give up in mean time to get this steadiness?
6. **Storm and calm.** For route A, compute the mean and variance within stormy and calm days. Verify the law of total variance: within plus between equals the overall variance (divide by $`n`$ everywhere). How much of route A's variance is due to the weather?
7. **A misleading number.** Compute the correlation between `extra` and route A's time over all days, then separately for calm days and for stormy days. The manager reads the first number and proposes to stop calling extra couriers. Explain what is going on and what you would tell the manager.
8. **How well do you know the mean?** The **standard error** of a mean is the standard deviation of that sample mean, $\sigma/\sqrt{n}$. Estimate it for route A. Then draw $10000$ samples of $k$ days (with replacement) for $k = 5, 30, 100$, plot the histogram of their averages with a normal curve, and compare the spread and skewness across $k$.

## What to hand in

A short notebook or script that runs top to bottom, with the plots from tasks 1 and 8, and two or three sentences per task stating what you found.

## Stretch (optional)

- Find the steadiest mix whose mean time is at most $33$ minutes. Plot the smallest variance against the allowed mean time.
- Real days are not independent: storms come in spells. Which of your results would you trust less, and why?
