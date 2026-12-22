# Solutions: Expectation Variance and Covariance

Worked answers to the [problems](problems.md). Back to the [topic](../README.md).

## 1. A smart lock

(a) $E[X] = 0.25 + 0.30 + 0.30 = 0.85$. $E[X^2] = 0.25 + 0.60 + 0.90 = 1.75$. So $\mathrm{Var}(X) = 1.75 - 0.85^2 = 1.0275$ and $\sigma \approx 1.014$.

(b) $E[T] = 4(0.85) + 1 = 4.4$ s. The standard deviation is $4 \times 1.014 = 4.05$ s: the added second does not change it.

(c) $E[1/(1+X)] = 0.5 + 0.25/2 + 0.15/3 + 0.1/4 = 0.7$, while $1/(1 + 0.85) \approx 0.541$. The function $1/(1+x)$ is convex for $`x \ge 0`$, so Jensen says the first is at least the second.

## 2. A late bus

The density is non-negative on $[0, 10]$ and is a triangle of area $\tfrac12 \cdot 10 \cdot 0.2 = 1$.

```math
E[X] = \int_0^{10} \frac{10x - x^2}{50}\,dx = \frac{500 - 1000/3}{50} = \frac{10}{3}, \qquad E[X^2] = \int_0^{10} \frac{10x^2 - x^3}{50}\,dx = \frac{50}{3}.
```

So $`\mathrm{Var}(X) = 50/3 - 100/9 = 50/9`$ and $\sigma \approx 2.36$ minutes. $P(X > 10/3)$ is a smaller triangle: $(10 - 10/3)^2/100 = 4/9 \approx 0.444$. The mean is not the median. The long right tail pulls the mean above the middle of the probability.

## 3. Traffic

The average speed is $40$ km/h, which would take $45$ minutes. The actual times are $90$ and $30$ minutes, so the average time is $60$ minutes. The time $30/v$ is convex in the speed $v > 0$, so Jensen gives $E[30/V] \ge 30/E[V]$.

## 4. Sensor spikes

(a) The count is $\text{Binomial}(20, 0.1)$: mean $2$, variance $20 \times 0.1 \times 0.9 = 1.8$.

(b) Let $J_k = 1$ if readings $k$ and $k+1$ are both spikes, for $k = 1, \dots, 19$. Then $E[J_k] = 0.01$ and $E[B] = 19 \times 0.01 = 0.19$. Neighbouring indicators share a reading, so they are dependent. Linearity still applies.

(c) Each $J_k$ has variance $0.01 \times 0.99$. Two indicators that share a reading have $E[J_k J_{k+1}] = 0.1^3$ (three spikes in a row), so their covariance is $0.001 - 0.0001 = 0.0009$. There are $18$ such pairs, and pairs further apart are independent.

```math
\mathrm{Var}(B) = 19(0.0099) + 2 \cdot 18(0.0009) = 0.1881 + 0.0324 = 0.2205.
```

## 5. Skewed costs

The mean is $0.9 + 1.1 = 2$, so the deviations are $-1$ and $9$. The variance is $0.9(1) + 0.1(81) = 9$, so $\sigma = 3$. The third central moment is $0.9(-1) + 0.1(729) = 72$ and the fourth is $0.9(1) + 0.1(6561) = 657$. Skewness is $72/27 \approx 2.67$ and kurtosis $657/81 \approx 8.11$.

## 6. Moment generating functions

(a) $M'(t) = 0.6e^{2t} - 0.2e^{-t}$, so $E[X] = 0.4$. $M''(t) = 1.2e^{2t} + 0.2e^{-t}$, so $E[X^2] = 1.4$ and $\mathrm{Var}(X) = 1.4 - 0.16 = 1.24$. Since $M(t) = E[e^{tX}]$, each term reads as probability times $e^{t \cdot \text{value}}$. So $X$ is $0, 2, -1$ with probabilities $0.5, 0.3, 0.2$, and uniqueness says nothing else has this MGF.

(b) For Bernoulli, $M(t) = 1 - p + pe^t$. A binomial is a sum of $n$ independent copies, so $M(t) = (1 - p + pe^t)^n$. Then $M'(t) = n(1 - p + pe^t)^{n-1}pe^t$ and $M'(0) = np$.

(c) With equal $p$, the product is $(0.8 + 0.2e^t)^8$, so the sum is $\text{Binomial}(8, 0.2)$. With $p = 0.5$ for the second, $(0.8 + 0.2e^t)^3(0.5 + 0.5e^t)^5$ is not of the form $(1 - q + qe^t)^8$, so the sum is not binomial.

## 7. Notifications

(a) The margins are $p_X = (0.4, 0.6)$ and $p_Y = (0.3, 0.4, 0.3)$. So $E[X] = 0.6$, $E[Y] = 1$, and $E[XY] = 1(0.25) + 2(0.25) = 0.75$. Then $\mathrm{Cov} = 0.75 - 0.6 = 0.15$. With $\mathrm{Var}(X) = 0.24$ and $\mathrm{Var}(Y) = 0.6$, $\rho = 0.15/\sqrt{0.144} \approx 0.395$.

(b) Formula: $0.24 + 0.6 + 2(0.15) = 1.14$. Directly: $X + Y$ takes $0, 1, 2, 3$ with probabilities $0.20, 0.25, 0.30, 0.25$. The mean is $1.6$, the second moment $3.7$, and $3.7 - 2.56 = 1.14$.

(c) No. Keen users may both switch notifications on and visit more often. A test that switches them on for randomly chosen users could separate the two explanations.

(d) $E[X] = 2$, $E[Y] = 1/3$, and $XY$ is $2$ when $X = 2$ and $0$ otherwise, so $E[XY] = 2/3 = E[X]E[Y]$. The covariance is $0$, yet $Y$ is fixed by $X$: the relation rises and then falls, with no overall linear trend.

## 8. A covariance matrix

(a) $\rho = -3/(3 \times 2) = -0.5$.

(b) $4(9) + 9(4) + 2 \cdot 2 \cdot 3 \cdot (-3) = 36 + 36 - 36 = 36$.

(c) The sum has variance $9 + 4 - 6 = 7$, the difference $9 + 4 + 6 = 19$, and their covariance is $9 - 4 = 5$:

```math
A\,\Sigma A^T = \begin{pmatrix} 7 & 5 \\ 5 & 19 \end{pmatrix}.
```

(d) Solve $(9 - \lambda)(4 - \lambda) - 9 = 0$, that is $\lambda^2 - 13\lambda + 27 = 0$. The roots are $(13 \pm \sqrt{61})/2$, about $10.41$ and $2.59$. Both are positive, and they add to $13 = 9 + 4$.

(e) $`\mathrm{Var} = 9w^2 + 4(1-w)^2 - 6w(1-w) = 19w^2 - 14w + 4`$. The derivative $38w - 14$ is zero at $w = 7/19 \approx 0.368$, where the variance is $27/19 \approx 1.42$. This is below both $4$ and $9$.

## 9. Three kinds of user

$E[Y] = 0.7(4) + 0.25(12) + 0.05(30) = 7.3$ minutes. Within: $0.7(4) + 0.25(16) + 0.05(100) = 11.8$. Between: $0.7(3.3^2) + 0.25(4.7^2) + 0.05(22.7^2) = 7.62 + 5.52 + 25.76 = 38.91$. So $\mathrm{Var}(Y) = 50.71$ and $\sigma \approx 7.1$ minutes. Staff contribute most to the between part although they are only $`5\%`$ of sessions, because they are so far from the overall mean.

## 10. Downloads

(a) Mean $144 \times 8 = 1152$ MB. Standard deviation $\sqrt{144} \times 12 = 144$ MB.

(b) By the CLT, $z = (1400 - 1152)/144 = 1.72$, so the probability is about $1 - \Phi(1.72) = 0.043$. This relies on independence and on the sizes having the stated finite variance.

(c) At most $(144/248)^2 \approx 0.34$. It is guaranteed, and much looser than the normal estimate.

(d) $12/\sqrt{n} \le 0.5$ gives $\sqrt{n} \ge 24$, so $n \ge 576$.

(e) No. Sizes cannot be negative, and with a standard deviation larger than the mean a normal would put about a quarter of its probability below zero. The distribution must be skewed. Only the totals and averages are close to normal.

## 11. Averaging correlated models

(a) The mean is $0.5$ since every $Z$ has mean $0$. The variance is $\rho + (1 - \rho) = 1$ because the two parts are independent. For $i \ne j$ only the shared part covaries: $`\mathrm{Cov} = \sqrt{\rho}\sqrt{\rho}\,\mathrm{Var}(Z_0) = \rho`$.

(b) and (c):

```python
import numpy as np

rng = np.random.default_rng(0)
M, n, bias = 8, 200_000, 0.5

for rho in [0.0, 0.3, 0.8]:
    shared = rng.standard_normal((n, 1))
    own = rng.standard_normal((n, M))
    errors = bias + np.sqrt(rho) * shared + np.sqrt(1 - rho) * own
    avg = errors.mean(axis=1)
    formula = rho + (1 - rho) / M
    print(f"rho={rho}: corr {np.corrcoef(errors[:, 0], errors[:, 1])[0, 1]:.3f}  "
          f"var {avg.var():.3f} (formula {formula:.3f})  "
          f"mean {avg.mean():.3f}  mean squared error {np.mean(avg**2):.3f}")
```

```text
rho=0.0: corr -0.001  var 0.125 (formula 0.125)  mean 0.501  mean squared error 0.375
rho=0.3: corr 0.300  var 0.387 (formula 0.387)  mean 0.500  mean squared error 0.638
rho=0.8: corr 0.801  var 0.828 (formula 0.825)  mean 0.499  mean squared error 1.077
```

The mean stays at $0.5$: averaging cannot remove an error that all models share on average (a **bias**). The mean squared error is the variance plus $0.5^2 = 0.25$. It also cannot remove the shared noise, the $\rho$ part of the variance.
