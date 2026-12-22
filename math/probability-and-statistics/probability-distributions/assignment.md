# Assignment: Which Distribution Is in the Logs?

You run a small web service and have one day of its logs. For each quantity you will pick a family of distributions, check it against the data, and say where it breaks. Then you will build a joint table of page type and failure. It takes about 60 to 90 minutes and needs NumPy, SciPy and Matplotlib. Back to the [topic](README.md).

## The data

The logs are invented. This function creates them. Run it and work from the arrays it returns. The numbers inside the function are the "truth", so try not to study them until you have finished.

```python
import numpy as np


def make_logs(seed=2024):
    rng = np.random.default_rng(seed)
    times = np.cumsum(rng.exponential(1 / 6, size=12_000))     # minutes
    times = times[times < 1440]                                # one day
    n = times.size
    endpoint = rng.choice(3, size=n, p=[0.50, 0.35, 0.15])     # 0 home, 1 search, 2 upload
    failed = (rng.random(n) < np.array([0.01, 0.03, 0.12])[endpoint]).astype(int)
    size_kb = rng.gamma(2.0, 6.0, n)
    big = rng.random(n) < 0.02
    size_kb[big] = rng.uniform(100, 300, big.sum())
    return times, endpoint, failed, size_kb


times, endpoint, failed, size_kb = make_logs()
```

Each request has an arrival time (minutes since midnight), a page type (`endpoint`), a flag `failed` (1 if it failed) and a response size in kilobytes.

The team gives you these notes, which you should test:

- "We get about 6 requests a minute, at a steady rate."
- "Roughly 3% of requests fail."
- "A typical response is around 12 kB. We model sizes as gamma with shape 2 and scale 6 kB."

## Tasks

1. **Requests per minute.** Count the requests in each of the $1440$ minutes (include minutes with zero). Choose a family and write down its parameter. Plot the observed frequencies next to the PMF. Then compare the observed and model values of $P(\text{count} \ge 10)$.
2. **Gaps between requests.** Compute the gaps in **seconds**. Choose a family, convert the team's rate to seconds, and plot a density histogram with the PDF. Check memorylessness: compare the fraction of gaps over $10$ s with the fraction of gaps over $20$ s among those already over $10$ s. Explain how tasks 1 and 2 are two views of one process.
3. **Failures.** Split the requests, in order, into batches of $50$ and count the failures in each (drop the leftover). Choose a family with $p = 0.03$, plot it against the observed frequencies, and repeat with the observed failure fraction as $p$. State the assumptions you are making.
4. **Response sizes.** Draw a histogram with a logarithmic vertical axis. Overlay (a) the team's gamma and (b) a normal with the sample mean and standard deviation. For each model and for the data, find $P(\text{size} > 60)$. For the normal, also find the probability of a negative size. Say what each model gets wrong.
5. **Repair the size model.** Estimate the fraction $w$ of responses above $100$ kB. Model the sizes as a mixture: with probability $1 - w$ a gamma draw, and with probability $w$ a large file. Using the gamma for the first part and assuming every large file is above $60$ kB, compute $P(\text{size} > 60)$ under the mixture and compare with the data.
6. **A joint table.** Build the $3 \times 2$ table of relative frequencies for (endpoint, failed). Report both marginals, $P(\text{failed} \mid \text{endpoint})$ for each page type, and $P(\text{endpoint} \mid \text{failed} = 1)$. Explain the difference between those last two in one sentence each.
7. **Independence.** Compute the table that independence would predict from your marginals, and the largest absolute difference from your table. Real data never match exactly, so make a comparison: shuffle the `failed` column with `rng.permutation`, rebuild the table, and compute the same difference. Are endpoint and failure independent?

## What to hand in

A short notebook or script that runs top to bottom, with a plot for each of tasks 1 to 4, and two or three sentences per task saying which family you chose, how well it fits, and where it fails.

## Stretch (optional)

Change `6.0` in the gap rate to a rate that depends on the hour (busy by day, quiet at night) and redo task 1. Compare the variance of the counts (`counts.var()`) with their mean. A Poisson model expects them to be about equal. What happens now, and why does that break the story?
