# Solutions: Bayesian Probability

## 1. Which room?

$P(\text{misheard}) = 0.7 \times 0.04 + 0.3 \times 0.15 = 0.028 + 0.045 = 0.073$. So $P(\text{car} \mid \text{misheard}) = 0.045 / 0.073 \approx 0.616$.

For a correct command, $P(\text{car} \mid \text{correct}) = 0.3 \times 0.85 / (1 - 0.073) = 0.255 / 0.927 \approx 0.275$, a little below the prior of 0.3.

## 2. Duplicate listings

| | Flagged | Not flagged | Total |
|---|---|---|---|
| Duplicate | 270 | 30 | 300 |
| Original | 388 | 9,312 | 9,700 |
| Total | 658 | 9,342 | 10,000 |

Precision is $270/658 \approx 0.410$. Among unflagged listings, $30/9342 \approx 0.0032$ are duplicates.

## 3. How specific must it be?

Let $f$ be the false alarm rate, $1 - \text{specificity}$. We need

```math
\frac{0.9 \times 0.03}{0.9 \times 0.03 + f \times 0.97} \ge 0.8.
```

So $`0.027 \ge 0.8\,(0.027 + 0.97 f)`$, which gives $0.0054 \ge 0.776 f$ and $f \le 0.00696$. The specificity must be at least about 99.31%, compared with 96% now.

## 4. Two clues about a leak

Prior odds are $0.02/0.98 = 1/49$.

1. The Bayes factors are $0.9/0.1 = 9$ and $0.7/0.05 = 14$. Posterior odds are $9 \times 14 / 49 = 18/7 \approx 2.571$, so the probability is $18/25 = 0.72$.
2. "No flow" has Bayes factor $0.3/0.95 \approx 0.316$. Posterior odds are $(1/49) \times 9 \times 0.316 \approx 0.058$, a probability of about 0.055.
3. For example, someone filling a bath at night could cause both meter flow and high humidity without any leak. Then the two clues are linked even among nights with no leak.

## 5. A grid for a chatbot

The likelihoods $`6\,\theta^5(1-\theta)`$ are about 0.0369, 0.1866 and 0.3932. The priors are equal, so divide by their sum, 0.6167. The posterior is about 0.060, 0.303 and 0.638.

The predictive probability is the posterior average of $\theta$: $0.4 \times 0.060 + 0.6 \times 0.303 + 0.8 \times 0.638 \approx 0.716$.

## 6. A likelihood is not a density

1. The likelihood is $\theta^2$, with integral $1/3$.
2. Posterior is proportional to $\theta^2 \times 1$. Dividing by $1/3$ gives $3\theta^2$, which is $\text{Beta}(3, 1)$.
3. The mean is $`\int_0^1 3\theta^3\,d\theta = 3/4`$. The density rises all the way, so the MAP is $1$. And $P(\theta > 0.5) = 1 - 0.5^3 = 7/8$.

The MAP says "every device will pass" after two trials. The mean and the probability are more cautious.

## 7. On-time deliveries

1. $`\text{Beta}(8 + 13,\; 2 + 7) = \text{Beta}(21, 9)`$.
2. The mean is $21/30 = 0.7$ and the MAP is $20/28 \approx 0.714$.
3. $w = 10/30 = 1/3$, and $\tfrac13 \times 0.8 + \tfrac23 \times 0.65 = 0.7$.
4. We need the posterior average of $(1-\theta)^2$. Since $1-\theta$ has the distribution $\text{Beta}(9, 21)$, the first late delivery has probability $9/30$. Having seen it, the posterior for the late rate is $\text{Beta}(10, 21)$, so the second has probability $10/31$. The product is $\frac{9}{30} \times \frac{10}{31} \approx 0.097$, more than $0.3^2 = 0.09$.

## 8. A sensor offset

1. Precisions add: $1/4 + 9/9 = 1.25$, so the posterior variance is $0.8$. The mean is $0.8 \times (0 + 9 \times 1.5/9) = 1.2$. The posterior is $N(1.2, 0.8)$, with standard deviation 0.894. The 95% interval is $1.2 \pm 1.96 \times 0.894$, about $-0.55$ to $2.95$.
2. A standard deviation of 0.5 means a precision of 4. Solve $1/4 + n/9 \ge 4$ to get $n \ge 33.75$, so 34 comparisons.

## 9. Bug reports per day

1. The shape is $2 + 3 + 5 + 4 = 14$ and the rate is $1 + 3 = 4$. The mean is $14/4 = 3.5$ reports per day.
2. Given $\lambda$, the probability of no reports is $e^{-\lambda}$. Averaging over the posterior gives $(4/5)^{14} \approx 0.044$.

## 10. Why is the phone offline?

1. $`p(f, n, o) = p(f)\,p(n)\,p(o \mid f, n)`$, with $1 + 1 + 4 = 6$ parameters. A full table needs $2^3 - 1 = 7$.
2. Enumerate:

| $F$, $N$ | $`P(f)\,P(n)`$ | $P(O=1 \mid f, n)$ | Product |
|---|---|---|---|
| 0, 0 | 0.76 | 0.01 | 0.0076 |
| 1, 0 | 0.04 | 0.90 | 0.0360 |
| 0, 1 | 0.19 | 0.70 | 0.1330 |
| 1, 1 | 0.01 | 0.95 | 0.0095 |

The total is $P(O=1) = 0.1861$, and $P(F=1 \mid O=1) = (0.036 + 0.0095)/0.1861 \approx 0.244$.

3. $P(F=1 \mid O=1, N=1) = 0.0095/(0.133 + 0.0095) \approx 0.067$, and $P(F=1 \mid O=1, N=0) = 0.036/(0.0076 + 0.036) \approx 0.826$. Missing signal explains the outage and pushes the battery back towards its prior. With the signal ruled out as a cause, a flat battery becomes the likely reason.

## 11. Coding: a prior with no formula

```python
import numpy as np
from scipy import stats

theta = np.linspace(0, 1, 100_001)
likelihood = stats.binom.pmf(9, 20, theta)

def summarise(prior):
    post = prior * likelihood
    post = post / post.sum()                     # probabilities on a fine grid
    cdf = np.cumsum(post)
    mean = np.sum(theta * post)
    lo, hi = theta[np.searchsorted(cdf, [0.025, 0.975])]
    above = post[theta > 0.5].sum()
    return f"mean {mean:.3f}  interval {lo:.3f} to {hi:.3f}  P(theta > 0.5) {above:.3f}"

triangle = np.where(theta < 0.2, theta / 0.2, (1 - theta) / 0.8)
print("triangle:", summarise(triangle))
print("flat:    ", summarise(np.ones_like(theta)))

exact = stats.beta(10, 12)
lo, hi = exact.ppf([0.025, 0.975])
print(f"exact:    mean {exact.mean():.3f}  interval {lo:.3f} to {hi:.3f}  P(theta > 0.5) {exact.sf(0.5):.3f}")
```

```text
triangle: mean 0.435  interval 0.245 to 0.636  P(theta > 0.5) 0.262
flat:     mean 0.455  interval 0.257 to 0.660  P(theta > 0.5) 0.332
exact:    mean 0.455  interval 0.257 to 0.660  P(theta > 0.5) 0.332
```

The prior's height does not need to be normalised, since the division by the sum handles it. The flat-prior run matches $\text{Beta}(10, 12)$. The triangle favours small rates, so it pulls the mean and $P(\theta > 0.5)$ down.
