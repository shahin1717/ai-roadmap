# Solutions: Markov Chains and Sampling

Worked answers to the [problems](problems.md). Back to the [topic](../README.md).

## 1. A study habit

(a) With the order (practise, skip), from as rows:

```math
P = \begin{pmatrix} 0.7 & 0.3 \\ 0.2 & 0.8 \end{pmatrix}.
```

(b) Go through either state tomorrow: $0.7 \times 0.7 + 0.3 \times 0.2 = 0.55$.

(c) The practise column gives $`\pi_p = 0.7\pi_p + 0.2\pi_s`$, so $`0.3\pi_p = 0.2\pi_s`$. With $`\pi_p + \pi_s = 1`$, $\pi = (0.4, 0.6)$. She practises on $`40\%`$ of days.

(d) Yes. The equation in (c) is exactly $`\pi_p P_{ps} = \pi_s P_{sp}`$. A two-state chain always satisfies it when stationary.

## 2. A delivery robot

(a) The moves D to H, H to O and O to D are all possible, so every place can reach every other: irreducible. The robot can stay at the dock, so it is aperiodic.

(b) The office column gives $`\pi_O = 0.4\pi_H + 0.7\pi_O`$, so $`\pi_O = \tfrac43 \pi_H`$. The dock column gives $`0.8\pi_D = 0.1\pi_H + 0.3\pi_O = 0.5\pi_H`$, so $`\pi_D = \tfrac58 \pi_H`$. The three add to $1$, giving $\pi = (15, 24, 32)/71 \approx (0.211, 0.338, 0.451)$.

(c) No. $`\pi_O P_{OD} = 0.3 \times 32/71 > 0`$ while $`\pi_D P_{DO} = 0`$.

(d) This is the flow from O to D: $`\pi_O P_{OD} = 9.6/71 \approx 0.135`$ of all steps.

## 3. Classify three chains

(a) Irreducible, with period $3$. The only stationary distribution is $(1/3, 1/3, 1/3)$. From a single start, $`\mu_t`$ keeps cycling and does not converge.

(b) Reducible, since states 1 and 3 cannot be left. Those two have period $1$. State 2 is never revisited, so its period is not defined and a stationary distribution gives it probability $0$. Every $(a, 0, 1-a)$ with $0 \le a \le 1$ is stationary. $`\mu_t`$ does converge from every start, but the limit depends on the start: from state 2 it is $(0.5, 0, 0.5)$.

(c) Reducible, because state 2 never reaches state 1. The only stationary distribution is $(0, 1)$, and $`\mu_t`$ converges to it from every start: the chance of still being in state 1 is at most $0.5^t$. The conditions of the lesson are sufficient, not necessary.

## 4. Slow requests

(a) $\hat p = 300/2500 = 0.12$, with standard error $\sqrt{0.12 \times 0.88/2500} \approx 0.0065$.

(b) $0.12 \pm 1.96 \times 0.0065$, about $0.107$ to $0.133$.

(c) Solve $\sqrt{0.12 \times 0.88/n} \le 0.002$: $n \ge 26400$.

(d) The standard error is $\sqrt{0.001 \times 0.999/2500} \approx 0.00063$, which is $`63\%`$ of the probability itself. Rare events need far more samples, or importance sampling.

## 5. Right, wrong or abstain

(a) $0.8^{20} \approx 0.0115$.

(b) The wrong count is $\text{Binomial}(20, 0.15)$: mean $3$, variance $2.55$. The covariance with the correct count is $-20 \times 0.8 \times 0.15 = -2.4$.

(c) The mean is $20(0.8 - 0.15) = 13$. The variance is

```math
\mathrm{Var}(C) + \mathrm{Var}(W) - 2\,\mathrm{Cov}(C, W) = 3.2 + 2.55 + 4.8 = 10.55.
```

(d) The answers may be dependent or have different probabilities, for example if several questions use the same hard document.

## 6. Temperature and fan speed

(a) $\mu = (60, 2000)$. The covariance is $0.6 \times 5 \times 200 = 600$, so

```math
\Sigma = \begin{pmatrix} 25 & 600 \\ 600 & 40000 \end{pmatrix}.
```

(b) The mean is $2000 + (600/25) \times 10 = 2240$ and the variance $40000 - 600^2/25 = 25600$. So the speed is $\mathcal{N}(2240, 160^2)$.

(c) With the reading, $z = (2500 - 2240)/160 = 1.625$ and the probability is $0.052$. Without it, $z = 2.5$ and the probability is $0.0062$.

(d) The entries are $5$ and $0$, then $600/5 = 120$ and $\sqrt{40000 - 120^2} = 160$:

```math
L = \begin{pmatrix} 5 & 0 \\ 120 & 160 \end{pmatrix}, \qquad \mu + Lz = (60 + 5,\; 2000 + 120 - 80) = (65, 2040).
```

## 7. A sloping density

(a) The largest value of $f$ is $1.5$ at $x = 0$, so $M = 1.5$ and the acceptance rate is $2/3$.

(b) Each accepted value costs $M = 1.5$ proposals on average: about $900$.

(c) $f(0.6)/M = 0.64 \ge 0.5$, so keep it. $f(0.9)/M = 0.19 \lt 0.3$, so reject it.

(d) For $\text{Uniform}(0, 2)$, $q = 0.5$ and $M = 3$. The method is correct but keeps only $1/3$ of proposals. $\text{Uniform}(0, 0.5)$ does not cover the target: values above $0.5$ are never produced, so it is wrong for any $M$.

## 8. Retries

(a) The weight is $p(x)/0.25 = 4p(x)$: for the draws $3, 0, 3, 1, 2$ the weights are $0.08, 2.8, 0.08, 0.8, 0.32$.

(b) The weighted values $w x$ are $0.24, 0, 0.24, 0.8, 0.64$, with sum $1.92$. Plain: $1.92/5 = 0.384$. Self-normalised: the weights add to $4.08$, giving $1.92/4.08 \approx 0.471$.

(c) $4.08^2$ divided by the sum of squared weights, $8.595$, is about $1.94$. Five draws are worth about two.

(d) Plain: the indicator has variance $0.02 \times 0.98 = 0.0196$. Uniform proposal: the term is $0.08$ with probability $1/4$ and $0$ otherwise, so its variance is $0.25 \times 0.08^2 - 0.02^2 = 0.0012$. That is about $16$ times smaller, because the rare value is now drawn often.

## 9. Metropolis-Hastings on three states

(a) Use $\alpha(x, y) = \min(1, h(y) q(x \mid y) / (h(x) q(y \mid x)))$.

| Move | Ratio | $\alpha$ |
|---|---|---|
| $1 \to 2$ (clockwise) | $(2 \times 1/3)/(1 \times 2/3) = 1$ | $1$ |
| $2 \to 1$ | $(1 \times 2/3)/(2 \times 1/3) = 1$ | $1$ |
| $1 \to 3$ (anticlockwise) | $(3 \times 2/3)/(1 \times 1/3) = 6$ | $1$ |
| $3 \to 1$ | $(1 \times 1/3)/(3 \times 2/3) = 1/6$ | $1/6$ |
| $2 \to 3$ (clockwise) | $(3 \times 1/3)/(2 \times 2/3) = 3/4$ | $3/4$ |
| $3 \to 2$ | $(2 \times 2/3)/(3 \times 1/3) = 4/3$ | $1$ |

(b) Multiply each proposal probability by $\alpha$, and put what is left on the diagonal:

```math
P = \begin{pmatrix} 0 & 2/3 & 1/3 \\ 1/3 & 1/6 & 1/2 \\ 1/9 & 1/3 & 5/9 \end{pmatrix}.
```

(c) $`\pi_1 P_{12} = \pi_2 P_{21} = 1/9`$, $`\pi_1 P_{13} = \pi_3 P_{31} = 1/18`$ and $`\pi_2 P_{23} = \pi_3 P_{32} = 1/6`$.

(d) The friend accepts with $\min(1, h(y)/h(x))$. The rows of the chain become $(0, 2/3, 1/3)$, $(1/6, 1/6, 2/3)$ and $(2/9, 2/9, 5/9)$. Solving $\pi = \pi P$ gives $(12, 20, 39)/71 \approx (0.169, 0.282, 0.549)$, which is not the target $(0.167, 0.333, 0.5)$. The chain runs happily and gives the wrong answer.

## 10. Gibbs on a small table

(a) $P(X=1 \mid Y=0) = 0.2/0.5 = 0.4$ and $P(X=1 \mid Y=1) = 0.4/0.5 = 0.8$. $P(Y=1 \mid X=0) = 0.1/0.4 = 0.25$ and $P(Y=1 \mid X=1) = 0.4/0.6 = 2/3$.

(b) Average over the intermediate $Y$. From $X = 0$: $0.75 \times 0.4 + 0.25 \times 0.8 = 0.5$ to reach $1$. From $X = 1$: $(1/3)(0.4) + (2/3)(0.8) = 2/3$.

```math
P = \begin{pmatrix} 1/2 & 1/2 \\ 1/3 & 2/3 \end{pmatrix}.
```

(c) $`\pi_0 / 2 = \pi_1 / 3`$ gives $\pi = (0.4, 0.6)$, the marginal of $X$.

(d) Then $Y$ always copies $X$ and $X$ always copies $Y$. The chain never leaves its starting pair, so it is not irreducible and the other half of the probability is never seen.

## 11. A rare long wait

```python
import numpy as np
from scipy import stats

exact = stats.gamma(10).sf(25)
print(f"exact      {exact:.6f}")

rng = np.random.default_rng(0)
n = 100_000
plain = rng.exponential(1.0, (n, 10)).sum(axis=1) > 25
print(f"plain      {plain.mean():.6f}  se {np.sqrt(plain.mean() * (1 - plain.mean()) / n):.7f}  hits {plain.sum()}")

for rate in [0.4, 2.5]:
    S = rng.exponential(1 / rate, (n, 10)).sum(axis=1)
    terms = (S > 25) * rate ** -10 * np.exp(-(1 - rate) * S)     # indicator times weight
    print(f"rate {rate}   {terms.mean():.6f}  se {terms.std() / np.sqrt(n):.7f}  hits {(S > 25).sum()}")
```

```text
exact      0.000221
plain      0.000290  se 0.0000538  hits 29
rate 0.4   0.000224  se 0.0000017  hits 45772
rate 2.5   0.000000  se 0.0000000  hits 0
```

For (c), one job time has target density $e^{-x}$ and proposal density $0.4 e^{-0.4x}$, with ratio $0.4^{-1} e^{-0.6x}$. The ten independent ratios multiply to $0.4^{-10} e^{-0.6 S}$. The slower rate makes the rare event happen in almost half of the runs, and the standard error falls by a factor of about $30$.

(d) The proposal with rate $2.5$ has a lighter tail than the target and never reaches $25$. The estimate is $0$ with a reported standard error of $0$. Looking certain is no sign of being right.
