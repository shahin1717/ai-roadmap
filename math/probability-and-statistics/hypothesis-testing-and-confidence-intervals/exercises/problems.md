# Exercises: Hypothesis Testing and Confidence Intervals

Eleven problems, easy to harder. Do the first ten on paper (a calculator is fine, and `scipy.stats` or the [notebook](../notebook.ipynb) only to check), then do the last one in code. For every test, write down the hypotheses first. Use $\alpha = 0.05$ and two-sided tests unless a problem says otherwise. Worked answers are in [solutions.md](solutions.md). Give each problem a real attempt before you open them.

Back to the [topic](../README.md).

## Basics

**1. Standard error.** Six page loads take $210, 250, 230, 260, 220, 240$ ms.

- (a) Find the mean, the sample standard deviation and the standard error of the mean.
- (b) In a sample of $100$ requests, $20$ hit the cache. Estimate the standard error of the hit fraction.

**2. True or false?** A test of "the new cache changes mean latency" gives $p = 0.03$, and a 95% confidence interval for the change is $0.4$ to $7.6$ ms. Say which statements are correct, and fix the others.

- (a) There is a 3% chance that the cache does nothing.
- (b) If the cache did nothing, a result at least this far from zero would appear about 3% of the time.
- (c) There is a 95% probability that the true change is between $0.4$ and $7.6$ ms.
- (d) The method that produced the interval captures the true value in about 95% of repeated studies.
- (e) Because $p < 0.05$, the change is large enough to matter.

## Tests and intervals

**3. An exact test.** Twelve users compare a new synthetic voice with the old one, and $10$ prefer the new voice.

- (a) Compute the two-sided p-value exactly. ($\binom{12}{10} = 66$, $\binom{12}{11} = 12$, $\binom{12}{12} = 1$.)
- (b) For which counts would you reject at $`0.05`$? What is the actual type I error rate of that rule? (Also, $\binom{12}{9} = 220$.)
- (c) If in truth 80% of users prefer the new voice, find the power. You may use $P(X \ge 10) = 0.5583$ and $P(X \le 2) \approx 0.0000$ for $X \sim \text{Binomial}(12, 0.8)$. What is the probability of a type II error?

**4. Sample size.** Load time has a known standard deviation of $2$ s. You want a two-sided test at $0.05$ to detect a change of $0.5$ s with power $0.9$.

- (a) How many page loads do you need? ($z_{0.025} = 1.960$, $z_{0.10} = 1.282$.)
- (b) Roughly how many if you want to detect $0.25$ s?

**5. One mean.** A service is advertised to answer in $200$ ms on average. Sixteen requests have mean $212$ ms and $s = 20$ ms. Test the claim and give a 95% confidence interval. (The t cut-off for $15$ df is $2.131$.) How are the two answers related?

**6. Paired data.** Five annotators label one batch without a helper tool and a similar batch with it. Minutes taken:

| Annotator | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| without | 40 | 55 | 32 | 61 | 47 |
| with | 36 | 50 | 31 | 54 | 44 |

Test whether the tool changes the mean time, and give a 95% interval for the saving. (The cut-off for $4$ df is $2.776$.) Why would a two-group test be the wrong choice? Name one problem with the design that no test can fix.

**7. Proportions.**

- (a) Old help page: $180$ of $400$ visitors click "solved". New page, shown to a different random group: $212$ of $400$. Test for a difference and give a 95% interval for it.
- (b) A new release has $0$ crashes in $25$ trial runs. Give the Wald interval and the Wilson interval for the crash probability, and say which you would report.

## Counts and several groups

**8. Goodness of fit.** A week of bug reports, Monday to Friday: $30, 18, 17, 15, 20$. Test whether reports are equally likely on each day. (The $0.95$ quantile of chi-square with $4$ df is $9.49$.) Would the test be trustworthy with only $15$ reports?

**9. ANOVA.** Three prompt templates each get three quality scores: A: $6, 7, 8$; B: $8, 9, 10$; C: $7, 8, 9$.

- (a) Compute the between and within sums of squares and $F$. (The $0.95$ quantile of F with $2$ and $6$ df is $5.14$.)
- (b) The mean scores differ by up to $2$ points. Why is the result not significant, and what would you do next?

**10. Many tests and two models.**

- (a) Eight metrics give p-values $0.001, 0.008, 0.012, 0.03, 0.04, 0.2, 0.5, 0.8$. Which are significant at $0.05$ with no correction, and which after Bonferroni? If all eight were independent true nulls, what is the chance of at least one p-value below $`0.05`$?
- (b) Models A and B are scored on the same $500$ examples: both right $430$, only A right $25$, only B right $15$, both wrong $30$. Give both accuracies and run McNemar's test. (For $X \sim \text{Binomial}(40, 0.5)$, $P(X \le 15) = 0.0769$.)

## Code

**11. Skewed response times.** Run this to create response times (ms) for two server versions.

```python
import numpy as np

rng = np.random.default_rng(5)
old = rng.lognormal(np.log(120), 0.5, 60)
new = rng.lognormal(np.log(100), 0.5, 60)
```

Times are skewed, so compare **medians**. Write your own code (do not call `scipy.stats.permutation_test` or `bootstrap`):

- (a) a permutation test of the difference of medians with $10{,}000$ shuffles;
- (b) a 95% bootstrap percentile interval for that difference, resampling each group separately;
- (c) a Welch t test on the means for comparison. Why can it disagree with (a)?
