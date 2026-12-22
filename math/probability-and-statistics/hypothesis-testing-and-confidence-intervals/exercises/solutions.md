# Solutions: Hypothesis Testing and Confidence Intervals

Worked answers to the [problems](problems.md). Back to the [topic](../README.md).

## 1. Standard error

(a) The mean is $1410/6 = 235$ ms. The squared deviations add to $1750$, so $s^2 = 1750/5 = 350$, $s = 18.71$ ms, and $\text{SE} = 18.71/\sqrt{6} = 7.64$ ms.

(b) $\sqrt{0.2 \times 0.8/100} = 0.04$, or $4$ percentage points.

## 2. True or false

- (a) False. The p-value is computed assuming the cache does nothing, so it is not the probability of that assumption.
- (b) True.
- (c) False as worded. The computed interval either contains the true change or not; the 95% belongs to the method.
- (d) True, when the assumptions of the method hold.
- (e) False. Significance says the data are hard to explain by no change. Whether $0.4$ to $7.6$ ms matters depends on the application.

## 3. An exact test

$H_0: p = 0.5$, $H_1: p \ne 0.5$.

(a) $P(X \ge 10) = (66 + 12 + 1)/4096 = 79/4096 = 0.0193$. Doubling for the other tail gives $p = 0.0386$, so reject $H_0$.

(b) Reject when $X \ge 10$ or $X \le 2$, with type I rate $0.0386$. Adding $9$ and $3$ would give $2 \times 299/4096 = 0.146$, which is too large.

(c) The power is about $0.558$, so the type II error probability is about $0.442$.

## 4. Sample size

(a) $n = \big((1.960 + 1.282) \times 2/0.5\big)^2 = 12.97^2 = 168.2$, so $169$ loads.

(b) Halving the effect multiplies $n$ by four: about $673$.

## 5. One mean

$H_0: \mu = 200$, $H_1: \mu \ne 200$. The SE is $20/4 = 5$, so $t = 12/5 = 2.4$ with $15$ df. Since $2.4 > 2.131$, reject ($`p = 0.030`$). The interval is $212 \pm 2.131 \times 5$, which is $201.3$ to $222.7$ ms. It excludes $200$, as it must when the two-sided test rejects at the matching level. The test assumes the requests are independent and, with $16$ values, not badly skewed.

## 6. Paired data

The savings (without minus with) are $4, 5, 1, 7, 3$, with mean $4$ and $s^2 = 5$. The SE is $\sqrt{5/5} = 1$, so $t = 4$ with $4$ df and $p = 0.016$. The interval is $4 \pm 2.776$, or $1.2$ to $6.8$ minutes.

A two-group test ignores that each annotator is compared with themselves. The differences between annotators are large, and Welch's test on these data gives $p = 0.57$.

Design problem: everyone used the tool second, so practice could explain the gain. Randomly choosing who uses the tool first would deal with this.

## 7. Proportions

(a) $H_0: p_{\text{old}} = p_{\text{new}}$. The pooled proportion is $392/800 = 0.49$, the SE is $\sqrt{0.49 \times 0.51 \times (2/400)} = 0.0353$, and $z = 0.08/0.0353 = 2.26$, so $p = 0.024$. For the interval use the separate proportions: $\text{SE} = \sqrt{0.45 \times 0.55/400 + 0.53 \times 0.47/400} = 0.0352$, giving $0.08 \pm 0.069$, or about $1.1$ to $14.9$ percentage points.

(b) With $\hat{p} = 0$ the Wald interval is $0$ to $0$, which claims certainty after $25$ runs. For $\hat{p} = 0$ Wilson runs from $0$ to $z^2/(n + z^2) = 3.84/28.84 = 0.133$. Report Wilson: the data still allow a crash rate of about 13%.

## 8. Goodness of fit

$H_0$: each day has probability $1/5$. Expected counts are $20$. The terms are $100/20 = 5$, $4/20 = 0.2$, $9/20 = 0.45$, $25/20 = 1.25$ and $0$, so $\chi^2 = 6.9$ with $4$ df. Since $6.9 \lt 9.49$ ($`p = 0.141`$), we fail to reject. Monday may still be busier; this week is too little to tell. With $15$ reports each expected count would be $3$, below the usual minimum of $5$.

## 9. ANOVA

$H_0$: the three mean scores are equal.

(a) The group means are $7, 9, 8$ and the overall mean is $8$. Between: $3 \times (1 + 1 + 0) = 6$, with $2$ df. Within: $2 + 2 + 2 = 6$, with $6$ df. So $F = (6/2)/(6/6) = 3$, below $5.14$ ($`p = 0.125`$).

(b) Three scores per template leave the means very uncertain. Collect more, after working out how many you need for the smallest difference you care about. For scale: if every score appeared four times ($12$ per template, same means), $F$ would be $16.5$ and $p$ about $0.00001$. Do not do that with copied data; it only shows the role of $n$.

## 10. Many tests and two models

(a) Without correction the first five are below $0.05$. Bonferroni compares with $0.05/8 = 0.00625$, so only $0.001$ survives. The chance of at least one false positive is $1 - 0.95^8 = 0.337$.

(b) A scores $`455/500 = 91.0\%`$ and B $`445/500 = 89.0\%`$. There are $40$ disagreements, $15$ of them in B's favour. $H_0$: a disagreement favours either model with probability $0.5$. The two-sided p-value is $2 \times 0.0769 = 0.154$. The chi-square version is $(25 - 15)^2/40 = 2.5$, $p = 0.114$. Either way, these data do not show that A is better. (The two versions differ a little because one is an approximation.)

## 11. Skewed response times

```python
import numpy as np
from scipy import stats

rng = np.random.default_rng(5)
old = rng.lognormal(np.log(120), 0.5, 60)
new = rng.lognormal(np.log(100), 0.5, 60)
observed = np.median(old) - np.median(new)

rng = np.random.default_rng(0)
pool = np.concatenate([old, new])
B = 10_000
shuffled = rng.permuted(np.tile(pool, (B, 1)), axis=1)          # each row is one relabelling
diffs = np.median(shuffled[:, :60], axis=1) - np.median(shuffled[:, 60:], axis=1)
p = ((np.abs(diffs) >= abs(observed)).sum() + 1) / (B + 1)

boot_old = np.median(rng.choice(old, (B, 60)), axis=1)
boot_new = np.median(rng.choice(new, (B, 60)), axis=1)
low, high = np.percentile(boot_old - boot_new, [2.5, 97.5])

print("medians:", round(np.median(old), 1), round(np.median(new), 1), " difference:", round(observed, 1))
print("permutation p:", round(p, 4))
print("bootstrap 95% interval:", round(low, 1), "to", round(high, 1))
print("Welch t test on means, p:", round(stats.ttest_ind(old, new, equal_var=False).pvalue, 4))
```

```text
medians: 105.8 87.7  difference: 18.1
permutation p: 0.0967
bootstrap 95% interval: -4.8 to 36.6
Welch t test on means, p: 0.057
```

The medians differ by $18$ ms, but neither method rules out zero: the interval is wide, so the study is too small to settle the question. The t test asks about **means** and the permutation test here about **medians**, which are different summaries of a skewed distribution, so their p-values need not match. Pick the one that matches what you care about before running anything.
