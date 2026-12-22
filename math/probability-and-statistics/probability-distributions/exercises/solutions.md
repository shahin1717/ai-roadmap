# Solutions: Probability Distributions

Worked answers to the [problems](problems.md). The code outputs were produced by running the code. All blocks share one session, so imports and names carry over. Simulated values differ slightly from exact ones. Back to the [topic](../README.md).

## 1. Name the family

(a) $\text{Bernoulli}(0.97)$. (b) $\text{Binomial}(20, 0.1)$. (c) $\text{Poisson}(6)$. (d) Exponential with rate $6$ per hour. (e) Gamma with shape $4$ and rate $6$. (f) A beta distribution. Its shapes are not fixed by the story, since they express what you believe before seeing data.

## 2. Binomial

(a) $P(X = 0) = 0.95^{12} = 0.540$. (b) $P(X = 1) = 12 \times 0.05 \times 0.95^{11} = 0.341$, so $P(X \ge 2) = 1 - 0.540 - 0.341 = 0.118$. (c) If the server has an outage, many requests time out together, so they are not independent and $p$ is not constant.

```python
from scipy import stats
import numpy as np

print(stats.binom(12, 0.05).pmf(0), stats.binom(12, 0.05).sf(1))
```

```text
0.5403600876626371 0.11835985697148697
```

## 3. Poisson

(a) Half an hour has $\lambda = 2$, so $P(0) = e^{-2} = 0.135$. (b) With $\lambda = 4$: $P(X \ge 3) = 1 - e^{-4}(1 + 4 + 8) = 0.762$. (c) Here $\lambda = np = 2$, so $P(X \le 1) \approx e^{-2}(1 + 2) = 0.406$, against $0.405$ from the binomial.

```python
print(stats.poisson(2).pmf(0), stats.poisson(4).sf(2), stats.poisson(2).cdf(1), stats.binom(500, 0.004).cdf(1))
```

```text
0.1353352832366127 0.7618966944464556 0.40600584970983794 0.40546342299907445
```

## 4. Exponential

(a) The mean wait is $1/\lambda = 5$, so $\lambda = 0.2$ per minute. (b) $P(T > 10) = e^{-2} = 0.135$. (c) By memorylessness it equals $P(T > 5) = e^{-1} = 0.368$. (d) Solve $1 - e^{-0.2m} = 0.5$, giving $m = \ln 2 / 0.2 = 3.47$ minutes. The median is below the mean because a few long waits pull the average up.

```python
T = stats.expon(scale=5)
print(T.sf(10), T.sf(15) / T.sf(10), T.ppf(0.5))
```

```text
0.1353352832366127 0.3678794411714423 3.4657359027997265
```

## 5. Normal

(a) $z = (90 - 120)/15 = -2$, so $\Phi(-2) = 0.0228$. (b) The $z$ values are $-1$ and $2$: $\Phi(2) - \Phi(-1) = 0.9772 - 0.1587 = 0.8186$. (c) The $0.99$ quantile has $z = 2.326$, so $120 + 2.326 \times 15 = 154.9$ ms. (d) `stats.norm(loc=120, scale=15)`.

```python
X = stats.norm(loc=120, scale=15)
print(X.cdf(90), X.cdf(150) - X.cdf(105), X.ppf(0.99))
```

```text
0.022750131948179195 0.8185946141203637 154.8952181106126
```

## 6. Gamma and beta

(a) The second event takes more than $2$ days exactly when at most one arrives in $2$ days. The count there is $\text{Poisson}(4)$, so the probability is $e^{-4}(1 + 4) = 0.0916$.

(b) $`B(3, 1) = 2!\,0!/3! = 1/3`$, so $f(x) = 3x^2$ on $(0, 1)$. The area is $`\int_0^1 3x^2\,dx = 1`$, and $P(X > 0.8) = 1 - 0.8^3 = 0.488$.

```python
print(stats.gamma(a=2, scale=1/2).sf(2), stats.beta(3, 1).sf(0.8))
```

```text
0.0915781944436709 0.48799999999999993
```

## 7. A joint table

(a) The cells add to $1$, so $c = 1 - 0.91 = 0.09$. (b) $p_X = (0.30, 0.40, 0.30)$ and $p_Y = (0.80, 0.20)$. (c) $P(\text{late} \mid x)$ is $0.03/0.30 = 0.1$, $0.08/0.40 = 0.2$ and $0.09/0.30 = 0.3$. Also $P(\text{evening} \mid \text{late}) = 0.09/0.20 = 0.45$. (d) No. The afternoon cells do match the product ($0.4 \times 0.2 = 0.08$), but morning does not: $0.3 \times 0.2 = 0.06 \ne 0.03$. Independence needs every cell. Equivalently, the chance of being late changes with the time of day.

```python
joint = np.array([[0.27, 0.03], [0.32, 0.08], [0.21, 0.09]])
p_x, p_y = joint.sum(axis=1), joint.sum(axis=0)
print(np.isclose(joint.sum(), 1), p_x, p_y)
print(joint[:, 1] / p_x, joint[2, 1] / p_y[1])
print(np.isclose(joint, np.outer(p_x, p_y)))
```

```text
True [0.3 0.4 0.3] [0.8 0.2]
[0.1 0.2 0.3] 0.44999999999999996
[[False False]
 [ True  True]
 [False False]]
```

## 8. A joint density

(a) $`\int_0^1\int_0^y 8xy\,dx\,dy = \int_0^1 4y^3\,dy = 1`$.

(b) $`f_X(x) = \int_x^1 8xy\,dy = 4x(1 - x^2)`$ and $`f_Y(y) = \int_0^y 8xy\,dx = 4y^3`$, both on $(0, 1)$.

(c) $f_{X \mid Y}(x \mid y) = 8xy/4y^3 = 2x/y^2$ for $0 \lt x \lt y$.

(d) No. The support is a triangle, not a rectangle. You can also see that $f_{X \mid Y}$ depends on $y$.

(e) The region needs $x \lt y \lt 1 - x$, which forces $x \lt \frac12$:

```math
\int_0^{1/2}\int_x^{1-x} 8xy\,dy\,dx = \int_0^{1/2} 4x\big((1-x)^2 - x^2\big)\,dx = \int_0^{1/2} (4x - 8x^2)\,dx = \frac12 - \frac13 = \frac16.
```

```python
from scipy.integrate import dblquad

total, _ = dblquad(lambda x, y: 8 * x * y, 0, 1, 0, lambda y: y)   # outer y, inner x
region, _ = dblquad(lambda y, x: 8 * x * y, 0, 0.5, lambda x: x, lambda x: 1 - x)
print(total, region, 1 / 6)
```

```text
1.0 0.16666666666666669 0.16666666666666666
```

## 9. The first reply wins

(a) By independence, $`P(M > t) = P(T_1 > t)\,P(T_2 > t) = e^{-2t}e^{-3t} = e^{-5t}`$, so $M \sim \text{Exp}(5)$. In general the rates add.

(b) $e^{-2.5} = 0.0821$.

(c) The joint density is $2e^{-2t_1}\cdot 3e^{-3t_2}$. Integrate over $t_2 > t_1$:

```math
P(T_1 \lt T_2) = \int_0^\infty 2e^{-2t_1}\left(\int_{t_1}^\infty 3e^{-3t_2}\,dt_2\right)dt_1 = \int_0^\infty 2e^{-5t_1}\,dt_1 = \frac25.
```

```python
rng = np.random.default_rng(1)
t1, t2 = rng.exponential(1/2, 10**6), rng.exponential(1/3, 10**6)
m = np.minimum(t1, t2)
print(np.round((m > 0.5).mean(), 4), np.round(np.exp(-2.5), 4), np.round((t1 < t2).mean(), 4))
```

```text
0.0825 0.0821 0.4004
```

## 10. Build a bivariate normal

```python
rng = np.random.default_rng(7)
rho = 0.6
z1, z2 = rng.standard_normal((2, 10**6))
u, v = z1, rho * z1 + np.sqrt(1 - rho**2) * z2
print("(a)", round((v <= 1).mean(), 4), round(stats.norm.cdf(1), 4))
near = np.abs(u - 1) < 0.02
print("(b)", near.sum(), round((v[near] > 1).mean(), 3), round(stats.norm.sf((1 - rho * 1) / np.sqrt(1 - rho**2)), 3))
print("(c)", round(((u > 0) & (v > 0)).mean(), 4), "independent would give", 0.25)
```

```text
(a) 0.8413 0.8413
(b) 9585 0.317 0.309
(c) 0.3524 independent would give 0.25
```

(a) The two agree: $V$ alone is standard normal, whatever $\rho$ is. (b) Given $U = 1$, $V$ is normal with centre $0.6$ and spread $0.8$, so $P(V > 1) = 1 - \Phi(0.5) = 0.309$. The estimate uses only about $9600$ pairs, so a gap of $0.01$ is ordinary noise. (c) About $0.352$, well above $0.25$: positive $\rho$ makes the two tend to share a sign, so $U$ and $V$ are dependent.
