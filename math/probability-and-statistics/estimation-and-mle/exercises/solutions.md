# Solutions: Estimation and MLE

Worked answers to the [problems](problems.md). Back to the [topic](../README.md).

## 1. Three thermometer rules

(a) $\mathrm{Var}(\bar X) = 4/10 = 0.4$, and the two-reading average has variance $4/2 = 2$. Both are unbiased, so their MSEs are $0.4$ and $2$ at every $\mu$. The shrunken rule has bias $0.8\mu - \mu = -0.2\mu$ and variance $0.64 \times 0.4 = 0.256$.

| $\mu$ | Bias of $0.8\bar X$ | MSE of $0.8\bar X$ | MSE of $\bar X$ | MSE of two readings |
|---|---|---|---|---|
| 1 | -0.2 | 0.296 | 0.4 | 2 |
| 10 | -2 | 4.256 | 0.4 | 2 |

Shrinking towards $0$ helps only when $\mu$ is near $0$.

(b) Only $\bar X_n$. The rule $0.8\bar X_n$ settles at $0.8\mu$, which is wrong unless $\mu = 0$. $(X_1 + X_n)/2$ keeps variance $2$ however large $n$ is.

## 2. Two sensors

(a) $E = w\mu + (1-w)\mu = \mu$.

(b) The MSE equals the variance, $4w^2 + 9(1-w)^2$. The derivative $8w - 18(1-w) = 0$ gives $w = 9/13$, and the MSE is $36/13 \approx 2.77$. It beats $4$ because the second sensor, although noisier, brings independent information. The best weights are proportional to $1/\text{variance}$.

## 3. A retry counter

(a) $\mu = 3 \times 1/3 = 1$, and $\sigma^2 = E[X^2] - 1 = 9/3 - 1 = 2$.

(b) With $n = 2$, $s^2$ is the sum of squares around the sample mean.

| Sample | Probability | $s^2$ | $s$ |
|---|---|---|---|
| $(0,0)$ | $4/9$ | 0 | 0 |
| $(0,3)$ or $(3,0)$ | $4/9$ | 4.5 | 2.121 |
| $(3,3)$ | $1/9$ | 0 | 0 |

$E[s^2] = 4.5 \times 4/9 = 2 = \sigma^2$, so $s^2$ is unbiased. $E[s] = 2.121 \times 4/9 \approx 0.943$, well below $\sigma \approx 1.414$.

## 4. Moments that contradict the data

(a) $\bar x = 5$ and the divide-by-$`n`$ variance is $v = (9 + 4 + 4 + 1 + 64)/5 = 16.4$. A uniform has mean $(a+b)/2$ and variance $(b-a)^2/12$. So $b - a = \sqrt{12v}$, and $a, b = \bar x \mp \sqrt{3v}$, which gives $\tilde a \approx -2.01$ and $\tilde b \approx 12.01$.

(b) The likelihood is $(b-a)^{-5}$ if every value lies in $[a, b]$, and $0$ otherwise. It is largest for the shortest such interval: $\hat a = 2$, $\hat b = 13$. The moment fit says the observed $13$ is impossible.

## 5. Upload attempts

(a) With $n = 6$ and $\sum k_i = 12$,

```math
\ell(p) = n\ln p + \Big(\sum k_i - n\Big)\ln(1-p) = 6\ln p + 6\ln(1-p).
```

$\ell'(p) = 6/p - 6/(1-p) = 0$ gives $\hat p = 0.5$, which is $n/\sum k_i$. $`\ell''(p) = -6/p^2 - 6/(1-p)^2 \lt 0`$, so it is a maximum.

(b) "More than $3$ attempts" means three failures in a row, with probability $(1-p)^3$. By invariance the MLE is $0.5^3 = 0.125$.

(c) For one upload, $-\frac{d^2}{dp^2}\ln f = 1/p^2 + (k-1)/(1-p)^2$. With $E[k - 1] = (1-p)/p$,

```math
I(p) = \frac{1}{p^2} + \frac{1}{p(1-p)} = \frac{1}{p^2(1-p)}.
```

So $\widehat{\text{SE}} = \sqrt{\hat p^2(1-\hat p)/6} = \sqrt{0.125/6} \approx 0.144$.

## 6. Support incidents

(a) $\hat\lambda = 100/25 = 4$. With $I(\lambda) = 1/\lambda$, $\widehat{\text{SE}} = \sqrt{4/25} = 0.4$. The Wald interval is $4 \pm 1.96 \times 0.4$, or $3.216$ to $4.784$. The one-sided upper bound is $4 + 1.645 \times 0.4 = 4.658$.

(b) $P(0) = e^{-\lambda}$, with MLE $e^{-4} = 0.0183$. The function is decreasing, so the ends swap: from $e^{-4.784} = 0.0084$ to $e^{-3.216} = 0.040$. Transforming the ends keeps the coverage and stays positive.

## 7. No failures yet

(a) The likelihood is $(1-p)^{30}$, largest at $\hat p = 0$, on the edge of the parameter space. The Wald standard error $\sqrt{\hat p(1-\hat p)/30}$ is $0$, so the interval is the single point $0$.

(b) Keep every $p$ with $\ell(\hat p) - \ell(p) \le 1.92$. Here $\ell(\hat p) = 0$, so $-30\ln(1-p) \le 1.92$, which gives $p \le 1 - e^{-1.92/30} \approx 0.062$. The interval is $0$ to $0.062$. Near the edge its coverage is only approximate.

(c) The posterior is $\text{Beta}(2, 32)$, whose mode is $1/32 \approx 0.031$.

## 8. A hidden offset

(a) The likelihood is $`e^{-\sum (x_i - \tau)} = e^{n\tau - \sum x_i}`$ when $\tau \le \min x_i$, and $0$ otherwise. It increases in $\tau$ up to the smallest observation and then drops to $0$, so $\hat\tau = \min x_i$. The derivative of $\ell$ is $n$, never zero.

(b) An exponential with rate $n$ has mean $1/n$ and variance $1/n^2$. So the bias is $1/n$ and the MSE is $1/n^2 + 1/n^2 = 2/n^2$. The corrected estimator $\hat\tau - 1/n$ is unbiased with MSE $1/n^2$.

(c) $\bar X - 1$ is unbiased with variance $1/n$. For $n = 10$ the MSEs are $0.02$ (MLE), $0.01$ (corrected) and $0.1$ (moments).

## 9. A line through the origin

(a)

```math
-\ell(w, \sigma^2) = \frac{n}{2}\ln(2\pi\sigma^2) + \frac{1}{2\sigma^2}\sum (y_i - w x_i)^2.
```

The derivative in $w$ is $-\frac{1}{\sigma^2}\sum x_i (y_i - w x_i) = 0$, so $`\hat w = \sum x_i y_i / \sum x_i^2 = 28.3/14 \approx 2.021`$. The residuals are about $0.179, -0.143, 0.036$, with squares adding to $0.0536$. So $`\hat\sigma^2 = 0.0536/3 \approx 0.0179`$.

(b) The second derivative of $-\ell$ in $w$ is $`\sum x_i^2/\sigma^2 = 14/\sigma^2`$, so the standard error is $\sigma/\sqrt{14}$. (With the estimate of $\sigma$ plugged in, about $0.036$, but three points are far too few to trust it.)

## 10. Intent classes

(a) Maximise $50\ln p_1 + 30\ln p_2 + 20\ln p_3 - \nu(p_1 + p_2 + p_3 - 1)$, where $\nu$ is the multiplier. The derivatives give $p_k = n_k/\nu$. The probabilities sum to $1$, so $\nu = 100$ and $\hat p = (0.5, 0.3, 0.2)$.

(b) Fitted model: $-(0.5\ln 0.5 + 0.3\ln 0.3 + 0.2\ln 0.2) \approx 1.030$. Uniform model: $\ln 3 \approx 1.099$.

(c) The averages are $-\sum \hat p_k \ln q_k$ for a model $q$. Subtracting the value at $q = \hat p$ from the value at $q_k = 1/3$ gives $`\sum \hat p_k \ln(\hat p_k/(1/3)) \approx 0.069`$. It cannot be negative, which is another way to see that $\hat p$ is the MLE.

## 11. Customers who ordered at all

(a) Dropping terms without $\lambda$, $`\ell(\lambda) = \sum k_i \ln\lambda - n\lambda - n\ln(1 - e^{-\lambda})`$. So

```math
\ell'(\lambda) = \frac{\sum k_i}{\lambda} - n - \frac{n e^{-\lambda}}{1 - e^{-\lambda}} = \frac{\sum k_i}{\lambda} - \frac{n}{1 - e^{-\lambda}} = 0,
```

which rearranges to $\lambda/(1 - e^{-\lambda}) = \bar k$.

(b) and (c)

```python
import numpy as np
from scipy import optimize, special

k = np.repeat([1, 2, 3, 4, 5], [52, 31, 12, 4, 1])

def nll(lam):
    return -np.sum(k * np.log(lam) - lam - special.gammaln(k + 1) - np.log(-np.expm1(-lam)))

best = optimize.minimize_scalar(nll, bounds=(1e-6, 20), method="bounded").x
root = optimize.brentq(lambda t: t / -np.expm1(-t) - k.mean(), 1e-8, 20)
h = 1e-4
curv = (nll(root + h) - 2 * nll(root) + nll(root - h)) / h**2
se = 1 / np.sqrt(curv)
print("mean:", float(k.mean()), " minimise:", round(float(best), 4), " root:", round(root, 4))
print("SE:", round(float(se), 4), " 95% interval:", np.round([root - 1.96 * se, root + 1.96 * se], 3))
```

```text
mean: 1.71  minimise: 1.1895  root: 1.1895
SE: 0.1314  95% interval: [0.932 1.447]
```

Note that $\hat\lambda$ is well below the mean order count of $1.71$, because customers with zero orders are missing from the data.

(d) The information in one observation is $`I(\lambda) = \frac{1}{\lambda(1 - e^{-\lambda})} - \frac{e^{-\lambda}}{(1 - e^{-\lambda})^2}`$.

```python
def info(lam):
    q = -np.expm1(-lam)                        # P(K > 0) = 1 - exp(-lam)
    return 1 / (lam * q) - np.exp(-lam) / q**2

rng = np.random.default_rng(3)
hats, hits = [], 0
for _ in range(5000):
    draws = rng.poisson(1.0, size=400)
    x = draws[draws > 0][:100]                 # keep the first 100 non-zero counts
    hat = optimize.brentq(lambda t: t / -np.expm1(-t) - x.mean(), 1e-8, 50)
    hats.append(hat)
    hits += abs(hat - 1.0) <= 1.96 / np.sqrt(100 * info(hat))
print("mean and SD of estimates:", round(float(np.mean(hats)), 3), round(float(np.std(hats)), 3))
print("theory SD:", round(float(1 / np.sqrt(100 * info(1.0))), 3), " coverage:", hits / 5000)
```

```text
mean and SD of estimates: 0.995 0.121
theory SD: 0.123  coverage: 0.9426
```

The estimates centre near the truth, their spread matches $1/\sqrt{nI}$, and the coverage is close to 95%.
