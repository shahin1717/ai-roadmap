# Markov Chains and Sampling

**Course:** [Probability and Statistics](../README.md) · **Hands-on:** [notebook.ipynb](notebook.ipynb) · **Practice:** [exercises](exercises/problems.md), [assignment](assignment.md)

Some quantities are too hard to calculate but easy to imitate: if a computer can produce random values that behave correctly, an average of those values answers the question. This topic is about producing such values. It starts with Markov chains, where each value depends on the one before, and ends with MCMC, which builds a chain on purpose to sample from a distribution you can only partly write down.

## Learning goals

By the end of this topic you can:

- write a transition matrix and get multi-step probabilities from its powers;
- solve for a stationary distribution and say when a chain converges to it;
- estimate an expectation by Monte Carlo and report its error;
- work with multinomial counts and the multivariate Gaussian, and sample from both;
- use rejection and importance sampling, checking that the proposal covers the target;
- write a Metropolis-Hastings or Gibbs sampler and judge how far to trust its output.

## Prerequisites

- Conditional probability and total probability from [Probability Basics](../probability-basics/README.md); CDFs and inverse transform sampling from [Random Variables](../random-variables/README.md).
- Named families, joint and conditional distributions from [Probability Distributions](../probability-distributions/README.md); variance, covariance matrices, the law of large numbers (LLN) and central limit theorem (CLT) from [Expectation, Variance and Covariance](../expectation-variance-and-covariance/README.md).
- Posteriors from [Bayesian Probability](../bayesian-probability/README.md).
- Matrix multiplication and [eigenvectors](../../linear-algebra/eigenvalues-and-eigenvectors/README.md), and [integrals](../../calculus-and-optimization/integrals/README.md).

## Outline

Chains: [transition matrices](#1-markov-chains-and-transition-matrices), [stationary distributions](#2-stationary-distributions), [long-run behaviour](#3-when-a-chain-settles-down), [detailed balance](#4-detailed-balance). Sampling tools: [Monte Carlo](#5-monte-carlo-estimation), [multinomial counts](#6-multinomial-counts), [multivariate Gaussian](#7-the-multivariate-gaussian), [rejection](#8-rejection-sampling), [importance sampling](#9-importance-sampling). MCMC: [Metropolis-Hastings](#10-metropolis-hastings), [running a sampler](#11-running-and-checking-a-sampler), [Gibbs](#12-gibbs-sampling).

> [!NOTE]
> **Concept ownership.** This topic teaches Markov chains, stationary distributions, Monte Carlo estimation, the multinomial and multivariate Gaussian distributions, rejection and importance sampling, and MCMC in full (see the [ownership map](../../../docs/design-notes.md)).

| Left for later | Where |
|---|---|
| Actions and rewards on top of a chain (Markov decision processes) | [Reinforcement learning intro](../../../machine-learning/reinforcement-learning-intro/README.md) |
| Fitting mixtures of Gaussians | [Density estimation and GMMs](../../../machine-learning/density-estimation-and-gmm/README.md) |
| Diffusion and other models that generate images or text | [Generative models](../../../deep-learning/generative-models/README.md) |
| Estimating transition probabilities or a covariance from data | [Estimation and MLE](../estimation-and-mle/README.md) |

## Key intuition

### Notation at a glance

| You see | It means |
|---|---|
| $`X_t`$ | the state at time $t = 0, 1, 2, \dots$ |
| $P$, $`P_{ij}`$ | transition matrix; probability of moving from state $i$ to state $j$ in one step |
| $`\mu_t`$ | row vector holding the distribution of $`X_t`$ |
| $\pi$ | a stationary distribution, or the target you want to sample from |
| $q$ | a proposal: a distribution you can sample directly |

### 1. Markov chains and transition matrices

A server is checked once a minute and found healthy (H), slow (S) or down (D). Suppose the next result depends on the current one, and knowing the earlier history would not change the odds. A **Markov chain** is a sequence $`X_0, X_1, X_2, \dots`$ of random variables, whose values are called **states**, with this **Markov property**:

```math
P(X_{t+1} = j \mid X_t = i,\; X_{t-1} = i_{t-1}, \dots, X_0 = i_0) = P(X_{t+1} = j \mid X_t = i),
```

for all states and times at which the condition on the left has positive probability. Given the present, the past adds nothing. The past still influences the future, but only through the present.

In this topic the probabilities do not change with time (the chain is **time-homogeneous**), so one **transition matrix** $P$, with $`P_{ij} = P(X_{t+1} = j \mid X_t = i)`$, describes every step. Row $i$ is the distribution of the next state from $i$, so entries are non-negative and **every row adds to 1**. For the server:

| from \ to | H | S | D |
|---|---|---|---|
| H | 0.9 | 0.1 | 0 |
| S | 0.5 | 0.3 | 0.2 |
| D | 0.6 | 0 | 0.4 |

Write the distribution at time $t$ as a **row vector** $`\mu_t`$. The [law of total probability](../probability-basics/README.md#6-the-law-of-total-probability) says $`\mu_{t+1}(j) = \sum_i \mu_t(i)\, P_{ij}`$, which is a vector times a matrix: $`\mu_{t+1} = \mu_t P`$, and therefore $`\mu_t = \mu_0 P^t`$.

The entry in row $i$, column $j$ of the matrix power $P^n$ is the probability of going from $i$ to $j$ in exactly $`n`$ steps.

*Example.* From healthy, the path "slow, then down" has probability $0.1 \times 0.2 = 0.02$. A server that is down now has $`\mu_0 = (0, 0, 1)`$, then $`\mu_1 = (0.6, 0, 0.4)`$ and $`\mu_2 = (0.78, 0.06, 0.16)`$.

**Check yourself:** (1) Starting healthy, what is the probability of healthy two minutes later? (2) Must the columns of $P$ add to $`1`$?

<details><summary>Answers</summary>

(1) Through H or S: $0.9 \times 0.9 + 0.1 \times 0.5 = 0.86$. (2) No. The H column above adds to $2.0$.
</details>

### 2. Stationary distributions

A **stationary distribution** is one that a step leaves unchanged: a row vector $\pi$ with non-negative entries adding to $1$ and $\pi = \pi P$. Start the chain from $\pi$ and it has distribution $\pi$ at every later time. The state keeps jumping around, while the probabilities of finding it in each place stay fixed.

*Solving by hand.* Each column of $P$ gives one equation. One is redundant, so add the condition $`\pi_H + \pi_S + \pi_D = 1`$. The S column says $`\pi_S = 0.1\pi_H + 0.3\pi_S`$ and the D column says $`\pi_D = 0.2\pi_S + 0.4\pi_D`$. So $`\pi_S = \pi_H/7`$ and then $`\pi_D = \pi_S/3 = \pi_H/21`$. Then $`\pi_H (1 + 1/7 + 1/21) = 1`$, so $\pi = (0.84, 0.12, 0.04)$.

[Eigenvalues and eigenvectors](../../linear-algebra/eigenvalues-and-eigenvectors/README.md) calls the long-run distribution an eigenvector with eigenvalue $1$ of the transition matrix. With rows adding to $1$, as here, $\pi P = \pi$ makes $\pi$ a **left** eigenvector. Transposing gives $`P^T \pi^T = \pi^T`$, an ordinary eigenvector of $`P^T`$. An ordinary eigenvector of $P$ itself for eigenvalue $1$ is the column of ones (because rows add to $`1`$), which is not $\pi$. The PageRank demo in that topic's notebook uses the transposed matrix, with columns adding to $1$.

**Check yourself:** (1) A network link goes from up to down with probability $0.1$ per step and from down to up with probability $0.3$. Find $\pi$. (2) Is every solution of $\pi = \pi P$ a distribution?

<details><summary>Answers</summary>

(1) Balance the up state: $`\pi_{\text{up}} \times 0.1 = \pi_{\text{down}} \times 0.3`$, so $\pi = (0.75, 0.25)$. (2) No. Any multiple of a solution also solves it, so you must add "non-negative, summing to $`1`$".
</details>

### 3. When a chain settles down

Two properties decide the long-run behaviour of a chain with finitely many states.

- **Irreducible:** every state can be reached from every state, in some number of steps. The server can go H, S, D and back to H, so it is.
- **Aperiodic:** the **period** of a state is the greatest common divisor of all step counts $n \ge 1$ with $`(P^n)_{ii} > 0`$, that is, all the times at which a return is possible. A chain is aperiodic when every period is $1$. In an irreducible chain all states share one period, and a single self-loop $`P_{ii} > 0`$ makes it $1$. The server can stay healthy, so it is aperiodic.

*Not irreducible.* Two states that are never left, $`P_{11} = P_{22} = 1`$. Every $(a, 1-a)$ is stationary, and where you end up depends on where you began.

*Periodic.* A chain that switches state at every step, $`P_{12} = P_{21} = 1`$. It is irreducible, and $\pi = (0.5, 0.5)$ is its only stationary distribution. Yet from state 1, $`\mu_t`$ alternates between $(1, 0)$ and $(0, 1)$ forever.

| A finite chain that is | has |
|---|---|
| anything | at least one stationary distribution |
| irreducible | exactly one, with every entry positive; the fraction of time in state $i$ tends to $`\pi_i`$ |
| irreducible and aperiodic | also $`\mu_0 P^t \to \pi`$ from every start |

These conditions are sufficient, and some chains outside them also behave well. The server meets both, and converges fast: see the code below.

Time averages need only irreducibility, so they work even for periodic chains. For an irreducible finite chain and any function $g$ of the state, $`\frac{1}{n}\sum_{t=1}^{n} g(X_t) \to \sum_i \pi_i\, g(i)`$ with probability $1$. The values are dependent, and the average still works. MCMC rests on this fact.

**Check yourself:** Four states form a ring, and each step moves one place clockwise or anticlockwise, with probability $0.5$ each. (1) Is it irreducible and aperiodic? (2) What changes if it may also stay put with probability $`0.1`$, the moves getting $0.45$ each?

<details><summary>Answers</summary>

(1) Irreducible, but of period $2$: a return needs an even number of steps. The uniform distribution is stationary, without convergence from a single start. (2) It becomes aperiodic, so it converges to uniform from any start.
</details>

### 4. Detailed balance

In the long run, the fraction of steps that go from $i$ to $j$ is $`\pi_i P_{ij}`$. A distribution satisfies **detailed balance** if the traffic matches in both directions for every pair:

```math
\pi_i P_{ij} = \pi_j P_{ji} \qquad \text{for all } i, j.
```

Such a $\pi$ is stationary. Sum over $i$: $`\sum_i \pi_i P_{ij} = \pi_j \sum_i P_{ji} = \pi_j`$, because row $j$ adds to $1$.

The converse fails. The server has $`\pi_D P_{DH} = 0.04 \times 0.6 = 0.024`$ but $`\pi_H P_{HD} = 0`$. Its traffic is stationary because it goes round a loop, H to S to D to H.

*Example where it holds.* A queue holds $0$, $1$ or $2$ jobs and changes by at most one per step, with rows $(0.7, 0.3, 0)$, $(0.2, 0.5, 0.3)$ and $(0, 0.4, 0.6)$. Detailed balance gives $`0.3\pi_0 = 0.2\pi_1`$ and $`0.3\pi_1 = 0.4\pi_2`$, so $\pi = (8, 12, 9)/29$ with no system to solve. A stationary chain with this property is **reversible**: played backwards, it has the same probabilities. Because the check involves one pair at a time, it can be used to design a chain with a chosen $\pi$ (section 10).

**Check yourself:** (1) Does the switching chain of section 3 satisfy detailed balance with $`\pi = (0.5, 0.5)`$? (2) If $`P_{ij} = P_{ji}`$ for all pairs, which $\pi$ works?

<details><summary>Answers</summary>

(1) Yes: $0.5 \times 1 = 0.5 \times 1$. So detailed balance does not give convergence. (2) The uniform distribution, since both sides are then equal.
</details>

### 5. Monte Carlo estimation

Many questions ask for an expectation $E[g(X)]$, a sum or [integral](../../calculus-and-optimization/integrals/README.md#monte-carlo-random-sampling-as-integration) of $g$ weighted by the distribution of $X$. If you can draw independent values $`X_1, \dots, X_n`$ from that distribution, average:

```math
\hat I_n = \frac{1}{n}\sum_{i=1}^{n} g(X_i).
```

This **Monte Carlo** estimate is right on average. If $`E[\lvert g(X)\rvert]`$ is finite, the [LLN](../expectation-variance-and-covariance/README.md#9-the-sample-mean-lln-and-clt) says it converges to $E[g(X)]$. If also $`\sigma^2 = \mathrm{Var}(g(X))`$ is finite, its **standard error** (typical distance from the truth) is $\sigma/\sqrt{n}$, and the CLT makes the error roughly normal for large $n$. Estimate $\sigma$ by the standard deviation of your values. A probability is the special case where $g$ is $1$ on the event and $0$ off it.

*Example.* A kitchen's preparation time is exponential with mean $8$ minutes, travel time is $\mathcal{N}(25, 4^2)$, and the two are independent. How often does an order take over $40$ minutes? In $10000$ simulated orders, $1688$ did. So the estimate is $0.169$, with standard error $\sqrt{0.169 \times 0.831/10000} = 0.0037$. (Numerical integration gives $0.174$.)

The rate $1/\sqrt{n}$ is slow: one more correct digit costs $100$ times the samples. The number of dimensions does not appear in it, although $\sigma$ may grow with the dimension.

**Check yourself:** (1) How many times more samples halve the standard error? (2) You have $400$ values with standard deviation $6$. What is the standard error of their mean?

<details><summary>Answers</summary>

(1) Four. (2) $6/\sqrt{400} = 0.3$.
</details>

### 6. Multinomial counts

A [categorical](../probability-distributions/README.md#2-bernoulli-categorical-and-binomial) variable picks one of $K$ labels with probabilities $`p_1, \dots, p_K`$. Make $n$ independent picks and let $`N_k`$ count label $k$. The vector of counts has the **multinomial** distribution: for non-negative whole numbers adding to $n$,

```math
P(N_1 = n_1, \dots, N_K = n_K) = \frac{n!}{n_1! \cdots n_K!}\; p_1^{n_1} \cdots p_K^{n_K}.
```

The powers give the probability of one particular order of picks, and the fraction counts the orders. With $K = 2$ this is the binomial. Each count alone is $`\text{Binomial}(n, p_k)`$, so $`E[N_k] = n p_k`$ and $`\mathrm{Var}(N_k) = n p_k (1 - p_k)`$. Different counts compete for the same $n$ picks, and for $j \ne k$ their covariance is $`\mathrm{Cov}(N_j, N_k) = -n\, p_j\, p_k`$.

*Why:* for one pick, let $`I_j`$ be $1$ if label $j$ came up. Two labels cannot both come up, so $`\mathrm{Cov}(I_j, I_k) = 0 - p_j p_k`$. Independent picks add their covariances.

*Example.* Support tickets are bugs, billing or other with probabilities $0.5$, $0.3$, $0.2$. For $10$ tickets, $`P(5, 3, 2) = 2520 \times 0.5^5 \times 0.3^3 \times 0.2^2 = 0.085`$. The means are $(5, 3, 2)$, the variances $(2.5, 2.1, 1.6)$, and the covariances are $-1.5$ (bug, billing), $-1.0$ (bug, other) and $-0.6$ (billing, other). Each row of the covariance matrix adds to $0$ because the total cannot vary. To sample, draw $n$ labels and count them (`rng.multinomial` does this).

**Check yourself:** (1) Find the variance of the number of bug and billing tickets together. (2) Find the correlation of the bug and billing counts.

<details><summary>Answers</summary>

(1) It is $10$ minus the "other" count, so $1.6$. From the variance rule, $2.5 + 2.1 - 3.0 = 1.6$. (2) $`-1.5/\sqrt{2.5 \times 2.1} = -0.65`$.
</details>

### 7. The multivariate Gaussian

The [bivariate normal](../probability-distributions/README.md#11-the-bivariate-normal) extends to $d$ variables. $`X \sim \mathcal{N}(\mu, \Sigma)`$ has mean vector $\mu$ and [covariance matrix](../expectation-variance-and-covariance/README.md#7-the-covariance-matrix) $\Sigma$. When $\Sigma$ is positive definite it has the density

```math
f(x) = \frac{1}{(2\pi)^{d/2}\sqrt{\det \Sigma}}\, \exp\left(-\tfrac12 (x - \mu)^T \Sigma^{-1} (x - \mu)\right).
```

(Here $\pi$ is the number $`3.14\ldots`$) The quantity $`D^2 = (x-\mu)^T \Sigma^{-1} (x-\mu)`$ is the squared **Mahalanobis distance**: distance from the mean measured in units of spread, allowing for tilt. Points with equal $D^2$ have equal density, so the **contours** are ellipses (ellipsoids) centred at $\mu$. Their axes lie along the eigenvectors of $\Sigma$, with lengths proportional to the square roots of the eigenvalues. A diagonal $\Sigma$ means independent coordinates.

*Example.* An order's packing and delivery times have $\mu = (10, 30)$ minutes, variances $4$ and $9$, and covariance $`\sigma_{12} = 3`$ (correlation $`0.5`$). The points $(14, 33)$ and $(14, 27)$ are equally many minutes from the two means, yet their $D^2$ values are $4$ and $9.33$. The first is $14$ times as dense.

**Marginals and conditionals** of a Gaussian are Gaussian. For two variables, $`X_1 \sim \mathcal{N}(\mu_1, \sigma_1^2)`$ and

```math
X_2 \mid X_1 = a \;\sim\; \mathcal{N}\left(\mu_2 + \frac{\sigma_{12}}{\sigma_1^2}(a - \mu_1),\;\; \sigma_2^2 - \frac{\sigma_{12}^2}{\sigma_1^2}\right).
```

If packing took $14$ minutes, delivery is $\mathcal{N}(33, 6.75)$, a standard deviation of $2.60$ in place of $3$.

**Sampling.** A positive definite $\Sigma$ has a **Cholesky factorization**, a symmetric relative of [LU decomposition](../../linear-algebra/matrix-operations-and-lu-decomposition/README.md), $`\Sigma = LL^T`$ with $L$ lower triangular and a positive diagonal. Let $z$ hold $d$ independent standard normal values. Then $x = \mu + Lz$ has mean $\mu$ and covariance $`L I L^T = \Sigma`$, and it is Gaussian because every weighted sum of independent normals is normal. For two variables the rows of $L$ are $`(\sigma_1, 0)`$ and $`(\sigma_{12}/\sigma_1,\ \sqrt{\sigma_2^2 - \sigma_{12}^2/\sigma_1^2})`$, here $(2, 0)$ and $(1.5, 2.598)$. So $z = (1, -1)$ becomes $x = (12, 28.90)$.

![Left: a round cloud of points with two circular contours. Right: the same points after the Cholesky map, a tilted cloud with elliptical contours centred at 10 and 30, with a square at 14, 33 on the outer ellipse and a diamond at 14, 27 well outside it.](assets/gaussian-cholesky.png)
*A shift and a lower-triangular matrix turn round noise into correlated data.*

**Check yourself:** (1) What is the distribution of the total time $`X_1 + X_2`$? (2) Why has $\Sigma$ with all four entries $1$ no density in the plane?

<details><summary>Answers</summary>

(1) Gaussian with mean $40$ and variance $4 + 9 + 2 \times 3 = 19$. (2) Its determinant is $0$: $`X_2 - X_1`$ is a constant, so all the probability lies on a line.
</details>

### 8. Rejection sampling

[Inverse transform sampling](../random-variables/README.md#8-inverse-transform-sampling) needs the inverse of the CDF. Often you can evaluate a density $f$ but cannot invert its CDF. **Rejection sampling** borrows a proposal density $q$ that you can sample, and a constant $M$ with $`f(x) \le M\, q(x)`$ for every $x$. The curve $M q$ is the **envelope**. Draw $X$ from $q$ and $U$ from $\text{Uniform}(0, 1)$, and keep $X$ if $`U \le f(X)/(M q(X))`$. Otherwise try again.

*Why it works:* the chance of proposing near $x$ and keeping it is proportional to $`q(x) \times f(x)/(M q(x)) = f(x)/M`$. So the kept values follow $f$, and integrating shows that each proposal is kept with probability $1/M$ (for normalised $f$ and $q$). The kept values are independent. (If you only know $h = c f$ for an unknown constant $c$, require $h \le Mq$ and keep $X$ if $`U \le h(X)/(M q(X))`$. The method still works, with acceptance rate $c/M$.)

*Example.* Messages reach a chat service at a time of day $X$, measured as a fraction of a day from midnight, with density $f(x) = 1 - 0.8\cos(2\pi x)$: quiet at night, busiest at noon. Its CDF, $x - 0.8\sin(2\pi x)/(2\pi)$, has no inverse formula. With a uniform proposal, $M$ is the peak $f(0.5) = 1.8$, so $`1/1.8 = 56\%`$ of proposals are kept. The pair $x = 0.4$, $u = 0.7$ is kept, since $f/M = 0.92$. The pair $x = 0.2$, $u = 0.7$ is rejected, since $f/M = 0.42$.

![A rectangle of random points under a flat dashed line. Points below the humped target curve are blue and kept; points above it are red crosses.](assets/rejection.png)
*Throw points evenly under the envelope and keep those under the target.*

The envelope condition forces $q > 0$ wherever $f > 0$. If $f/q$ grows without bound, as when $q$ has lighter tails than $f$, no finite $M$ exists. In high dimensions $M$ tends to explode: if each of $100$ independent coordinates needs a factor of $1.2$, together they need $M = 1.2^{100}$, about $8 \times 10^7$.

**Check yourself:** (1) Is the method still correct with $M = 4$ in the example? (2) What goes wrong with a proposal uniform on $`[0, 0.8]`$?

<details><summary>Answers</summary>

(1) Yes, but only $`25\%`$ of proposals are kept. (2) Values above $0.8$ are never proposed. No $M$ satisfies the condition, and the samples follow the wrong distribution.
</details>

### 9. Importance sampling

To estimate $`E_f[g(X)]`$ (the subscript names the density of $`X`$), you can keep every draw from $q$ and reweight it:

```math
E_f[g(X)] = \int g(x)\,\frac{f(x)}{q(x)}\, q(x)\,dx = E_q[g(X)\, w(X)], \qquad w(x) = \frac{f(x)}{q(x)}.
```

So average $`g(x_i)\,w(x_i)`$ over draws $`x_i`$ from $q$. The **importance weight** $w$ corrects for sampling from the wrong distribution. You need $q(x) > 0$ wherever $g(x) f(x) \ne 0$. For discrete variables, replace densities by PMFs.

*Example.* Requests are small, medium or large, and $g$ is their cost. The exact mean cost is $6.7$.

| Request | small | medium | large |
|---|---|---|---|
| target $p$ | 0.7 | 0.2 | 0.1 |
| cost $g$ | 1 | 5 | 50 |
| proposal $q$ | 1/3 | 1/3 | 1/3 |
| weight $p/q$ | 2.1 | 0.6 | 0.3 |

The variance of one term is $210.8$ with plain sampling ($`q = p`$) and $34.6$ with this even proposal, which sees the expensive requests more often. With $q = (0.9, 0.09, 0.01)$, which rarely sees them, it is $2467$. Put proposal mass where $`\lvert g\rvert f`$ is large.

**Unnormalised targets.** If you know only $h = c f$, set $`w_i = h(x_i)/q(x_i)`$ and use the **self-normalised** estimate $`\sum_i w_i\, g(x_i) / \sum_i w_i`$. The unknown $c$ cancels. Now $q$ must cover the whole support of $f$. The estimate is slightly biased for finite $n$, and the bias vanishes as $n$ grows.

**Effective sample size.** $`\text{ESS} = (\sum_i w_i)^2 / \sum_i w_i^2`$ equals $n$ for equal weights and nears $1$ when one weight dominates. Weights $2.1, 0.6, 0.3, 0.3$ give $10.89/4.95 = 2.2$. It is a rough warning light: it ignores $g$, and it says nothing about regions the proposal never visited.

A proposal with lighter tails than the target can fail badly. For target $\mathcal{N}(0, 1)$ and proposal $\mathcal{N}(0, 0.5^2)$, the weight is $`0.5\, e^{1.5x^2}`$: $0.5$ at $x = 0$ and about $200$ at $x = 2$. The weights have infinite variance. Estimates look steady for a while, then jump. Choose a proposal with tails at least as heavy as the target's.

**Check yourself:** (1) What is the ESS of the weights $`10, 0, 0, 0`$? (2) What happens when $`q = f`$?

<details><summary>Answers</summary>

(1) $100/100 = 1$. (2) All weights are $1$, and you have plain Monte Carlo.
</details>

### 10. Metropolis-Hastings

A [posterior](../bayesian-probability/README.md#4-updating-beliefs-about-an-unknown-number) is likelihood times prior divided by $p(D)$. The top is easy to evaluate. The bottom is an integral over all parameters, hopeless in high dimensions, where rejection and importance sampling also struggle. **Markov chain Monte Carlo** (MCMC) builds a chain whose stationary distribution is the target $\pi$ and averages along it. It needs only a function $h$ proportional to $\pi$.

The **Metropolis-Hastings** algorithm, at current state $x$:

1. Propose $y$ from a proposal $q(y \mid x)$.
2. Compute the acceptance probability

```math
\alpha(x, y) = \min\left(1,\; \frac{h(y)\, q(x \mid y)}{h(x)\, q(y \mid x)}\right).
```

3. With probability $\alpha$ move to $y$. Otherwise stay, and record $x$ **again**.

*Why it works:* for $x \ne y$ the flow from $x$ to $y$ is

```math
\pi(x)\, q(y \mid x)\, \alpha(x, y) = \min\big(\pi(x)\, q(y \mid x),\; \pi(y)\, q(x \mid y)\big).
```

Swapping $x$ and $y$ leaves the right side unchanged, so detailed balance holds (for densities as for probabilities). The unknown constant in $h$ cancels in $h(y)/h(x)$. To converge, the chain must also be able to reach the whole target and must not cycle. A Gaussian step on a density that is positive on an interval does both.

With a **symmetric** proposal, $q(y \mid x) = q(x \mid y)$, the ratio is just $h(y)/h(x)$. This is the **Metropolis** algorithm: always go uphill, sometimes go downhill. The usual choice is a **random walk**, $y = x + s z$ with $z$ standard normal and **step size** $s$.

*Example.* $7$ of $10$ testers found a new undo button. With a flat prior on the success rate $\theta$, $`h(\theta) = \theta^7 (1 - \theta)^3`$. At $0.5$ a proposal of $0.7$ has ratio $2.28$: accept. At $0.7$ a proposal of $0.9$ has ratio $0.215$: accept with that probability. A proposal of $1.05$ has $h = 0$: reject and stay, without redrawing. Here the exact posterior, $\text{Beta}(8, 4)$, is known, so you can check a sampler.

**Check yourself:** (1) The ratio is $0.25$ and your uniform draw is $0.4$. Do you move? (2) Why not delete rejected steps from the record?

<details><summary>Answers</summary>

(1) No, since $0.4 > 0.25$. (2) The repeats are how the chain spends more time where $\pi$ is high. Without them the sample follows the wrong distribution.
</details>

### 11. Running and checking a sampler

![Three trace plots of 1000 steps. With a tiny step the line drifts slowly upward from near zero. With a moderate step it jumps rapidly around two thirds. With a huge step it has long flat stretches.](assets/trace-plots.png)
*A **trace plot** shows the value against the step number. All three chains have the same target.*

**Step size.** Tiny steps are nearly always accepted and crawl. Huge steps are nearly always rejected and stick. For a random walk, accepting $20$ to $`50\%`$ of proposals is a reasonable rough aim.

**Burn-in.** The first values still reflect your arbitrary start, so discard them.

**Autocorrelation.** MCMC samples are **dependent**. Let $`\rho_k`$ be the correlation between values $k$ steps apart. For a long chain at stationarity, the average of $n$ values is about as precise as an average of

```math
n_{\text{eff}} = \frac{n}{1 + 2\sum_{k=1}^{\infty} \rho_k}
```

independent ones, so the standard error is about $`\sigma/\sqrt{n_{\text{eff}}}`$. If $`\rho_k = 0.9^k`$, the sum is $9$ and $10000$ samples are worth about $526$. This **effective sample size** shares its name and purpose with the one for weights in section 9, but is computed differently.

**Several chains.** Start them far apart and compare their traces and means. The **R-hat** statistic compares the spread between chains with the spread within them, and should be close to $1$. Such checks can reveal trouble. They can never prove convergence: if every chain misses a distant second peak, they all agree and are all wrong. Keeping only every tenth value (**thinning**) saves memory but adds no information.

**Check yourself:** (1) A random walk accepts $`99\%`$ of proposals. Good news? (2) Four chains agree. Is convergence proven?

<details><summary>Answers</summary>

(1) Usually not: the steps are probably too small. (2) No. It is evidence, especially with spread-out starts, but not proof.
</details>

### 12. Gibbs sampling

With several unknowns, update one at a time by drawing from its **full conditional**: its distribution given the current values of all the others. For two, draw $x$ from $p(x \mid y)$, then $y$ from $p(y \mid x)$ using the new $x$, and repeat (one **sweep**). Each update leaves $\pi$ unchanged, and is a Metropolis-Hastings step that is always accepted. There is no step size, but you must be able to sample the conditionals, and the moves must be able to reach everywhere.

*Example.* Take a bivariate Gaussian with means $0$, variances $1$ and correlation $\rho$. Section 7 gives $`X \mid Y = y \sim \mathcal{N}(\rho y,\, 1 - \rho^2)`$, and the same with the roles swapped. With $\rho = 0.9$ and $y = 2$, draw $x$ from $\mathcal{N}(1.8, 0.19)$. If you get $1.5$, draw the new $y$ from $\mathcal{N}(1.35, 0.19)$.

Strong correlation makes Gibbs sampling slow. Chaining the two draws shows that the new $x$ is $\rho^2$ times the old $x$ plus independent noise. So the autocorrelation of $x$ between sweeps is $`\rho_k = \rho^{2k}`$, and the effective fraction is $`(1 - \rho^2)/(1 + \rho^2)`$: $0.60$ for $\rho = 0.5$, $0.105$ for $0.9$ and $0.010$ for $0.99$. Updating correlated variables together, or changing variables to reduce the correlation, helps.

![Two Gibbs paths of 30 sweeps made of horizontal and vertical moves. With correlation 0.5 the path covers the ellipse; with 0.99 it stays in the lower left part of a very thin diagonal ellipse.](assets/gibbs-path.png)
*Moves are parallel to the axes, so a narrow diagonal shape allows only short ones.*

**Check yourself:** (1) What are the full conditionals when $\rho = 0$, and how correlated are successive sweeps? (2) For the order times of section 7, what is the full conditional of delivery given packing $`X_1 = a`$?

<details><summary>Answers</summary>

(1) Both are $\mathcal{N}(0, 1)$, and the sweeps are independent. (2) $`\mathcal{N}(30 + 0.75(a - 10),\, 6.75)`$.
</details>

## The same ideas in Python

The blocks share one session. First, the server's $\pi$ and a matrix power:

```python
import numpy as np

P = np.array([[0.9, 0.1, 0.0], [0.5, 0.3, 0.2], [0.6, 0.0, 0.4]])   # rows: from H, S, D
A = np.vstack([P.T - np.eye(3), np.ones(3)])          # pi P = pi, and the entries add to 1
print(np.round(np.linalg.lstsq(A, [0, 0, 0, 1], rcond=None)[0], 4))
print(np.round(np.linalg.matrix_power(P, 5)[2], 4))   # five steps from "down"
```

```text
[0.84 0.12 0.04]
[0.8405 0.1174 0.0422]
```

Gaussian samples by Cholesky.

```python
rng = np.random.default_rng(0)
mu, S = np.array([10.0, 30.0]), np.array([[4.0, 3.0], [3.0, 9.0]])
L = np.linalg.cholesky(S)                             # S = L L^T with L lower triangular
x = mu + rng.standard_normal((200_000, 2)) @ L.T      # each row is mu + L z
print(np.round(L, 3).tolist())
print(np.round(x.mean(axis=0), 2), np.round(np.cov(x, rowvar=False), 2).tolist())
```

```text
[[2.0, 0.0], [1.5, 2.598]]
[10. 30.] [[4.01, 2.99], [2.99, 8.99]]
```

Metropolis for the undo button, to compare with the exact mean $0.667$ and standard deviation $0.131$.

```python
def log_h(t):                                         # log of likelihood times flat prior
    return 7 * np.log(t) + 3 * np.log(1 - t) if 0 < t < 1 else -np.inf

t, chain = 0.5, []
for _ in range(50_000):
    y = t + 0.3 * rng.standard_normal()               # symmetric proposal
    if np.log(rng.random()) < log_h(y) - log_h(t):    # accept with probability min(1, ratio)
        t = y
    chain.append(t)                                   # after a rejection, t is recorded again
chain = np.array(chain[1_000:])                       # drop the burn-in
print("mean, sd:", round(float(chain.mean()), 3), round(float(chain.std()), 3))
```

```text
mean, sd: 0.667 0.13
```

## Common mistakes

- **Mixing up the direction of $P$.** Here rows are "from" and you multiply $`\mu P`$. With columns as "from" you would write $`P\mu`$.
- **Reading "has a stationary distribution" as "converges to it".** A periodic chain has one and keeps cycling.
- **Treating MCMC samples as independent,** and reporting $\sigma/\sqrt{n}$.
- **Dropping rejected proposals** instead of repeating the current state.
- **Using a proposal that misses part of the target,** or has lighter tails.

## Why this matters for AI/ML

### A bigram text model is a Markov chain

Take each word as a state. A **bigram model** predicts the next word from the current one alone, with $`P_{ij}`$ estimated as the share of times word $j$ followed word $i$ in some text ([estimation](../estimation-and-mle/README.md)). Generating text is running the chain.

### Temperature, top-k and long contexts

At each step a language model outputs a categorical distribution over tokens, and generation samples from it. [Temperature](../random-variables/README.md#temperature-and-sampling-a-token) sharpens or flattens it. **Top-k** sampling keeps the $k$ most likely tokens, rescales their probabilities to add to $1$ and draws from those.

The model conditions on a long context, so the current token alone is not a Markov state. The state is the whole window of the last $L$ tokens, and a step appends a token and drops the oldest. That is a Markov chain with up to $V^L$ states for a vocabulary of size $V$. Its matrix is never stored: the network computes one row when asked.

### Posteriors without the evidence term

Metropolis-Hastings needs likelihood times prior and nothing else, so MCMC is widely used for [Bayesian](../bayesian-probability/README.md) models. Libraries such as Stan and PyMC use a refined MCMC method that follows gradients to propose distant points.

### Ranking pages with a random surfer

A surfer on four invented pages follows a random link with probability $0.85$ and otherwise jumps to any page. Home links to Docs and Shop, Docs and Shop link to Home, and Blog links to Home and Docs. The jumps make every transition probability positive, so there is one stationary distribution and repeated multiplication (the [power method](../../linear-algebra/eigenvalues-and-eigenvectors/README.md#3-estimating-eigenvalues-the-power-method)) finds it: Home $0.471$, Docs $0.254$, Shop $0.238$, Blog $0.038$. Nothing links to Blog, so only jumps reach it. This is the idea of **PageRank**.

### Reweighting when the data mix has changed

A spam filter is tested on $`50\%`$ spam, but real mail has $`10\%`$. It errs on $`8\%`$ of spam and $`2\%`$ of normal mail. Weighting each spam example by $0.1/0.5 = 0.2$ and each normal one by $0.9/0.5 = 1.8$ estimates the real error rate, $0.026$, from the balanced set. This assumes that each class looks the same in both places. The same idea scores a new decision rule on logs from an old one, with weight $`\pi_{\text{new}}(a \mid x)/\pi_{\text{old}}(a \mid x)`$ for action $a$ in situation $x$. The old rule must give positive probability to every action the new one can take.

### Where reinforcement learning starts

Add an action that changes the transition probabilities, and a reward after each step, and a chain becomes a **Markov decision process**. Fix a rule for choosing actions and it is a Markov chain again ([reinforcement learning](../../../machine-learning/reinforcement-learning-intro/README.md)).

## Summary

- A Markov chain forgets the past given the present. With rows of $P$ adding to $1$, $`\mu_t = \mu_0 P^t`$.
- A stationary distribution solves $\pi = \pi P$. Irreducibility makes it unique and time averages converge; aperiodicity adds convergence of $`\mu_t`$.
- Detailed balance is sufficient for stationarity, not necessary.
- Monte Carlo error falls like $\sigma/\sqrt{n}$ for independent draws with finite variance. Rejection and importance sampling need a proposal that covers the target.
- Multinomial counts are negatively correlated. A Gaussian is sampled as $\mu + Lz$.
- Metropolis-Hastings and Gibbs need no normalising constant, but give dependent samples that no diagnostic can certify.

The [review and project](../review-and-project/README.md) topic comes next.

## Further reading

Chapter pointers and free links are in [resources.md](resources.md).

## Practice

- [Notebook](notebook.ipynb): each idea simulated and compared with exact answers.

  | Lesson section | Notebook sections |
  |---|---|
  | 1 to 4. Chains | 1. Visit fractions and matrix powers, 2. A chain that never converges |
  | 5 to 7. Monte Carlo and two distributions | 3. Error against sample size, 4. Multinomial covariances, 5. Gaussian by Cholesky |
  | 8 and 9. Rejection and importance | 6. Rejection sampling, 7. Good and bad proposals |
  | 10 to 12. MCMC | 8. Metropolis on a posterior, 9. Step size and diagnostics, 10. Gibbs |
  | Why this matters for AI/ML | 11. Bigram generator, 12. Temperature and top-k, 13. Random surfer |

- [Exercises](exercises/problems.md) (with [solutions](exercises/solutions.md)): eleven problems, easy to harder.
- [Assignment](assignment.md): write a Metropolis sampler for a two-parameter model of dropped video calls, check it against a grid and report the uncertainty.

---

[← Previous: Estimation and MLE](../estimation-and-mle/README.md) | [Next: Review and Project →](../review-and-project/README.md)
