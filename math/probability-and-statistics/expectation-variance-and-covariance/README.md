# Expectation Variance and Covariance

**Course:** [Probability and Statistics](../README.md) · **Hands-on:** [notebook.ipynb](notebook.ipynb) · **Practice:** [exercises](exercises/problems.md), [assignment](assignment.md)

A distribution says everything about a random quantity, which is often more than you can use. You want to know what a request costs on average, how far a typical one strays from that, and whether two quantities rise together. This topic gives you numbers that answer these questions and the rules for combining them. It ends with the reason averages of many samples are so predictable.

## Learning goals

By the end of this topic you can:

- compute expected values, variances and higher moments, and say when they fail to exist;
- use linearity, indicator variables and the rules for scaling and adding variances;
- get moments from a moment generating function;
- compute covariance, correlation and a covariance matrix, and say what they miss;
- split a mean and a variance by group with conditional expectation;
- explain what the law of large numbers and the central limit theorem promise, and under which conditions.

## Prerequisites

- PMF, density and CDF from [Random Variables](../random-variables/README.md); the named families and joint, marginal and conditional distributions from [Probability Distributions](../probability-distributions/README.md).
- [Integrals](../../calculus-and-optimization/integrals/README.md) and [Taylor series](../../calculus-and-optimization/derivatives-and-taylor-series/README.md).
- Matrix multiplication ([Vectors and matrices](../../linear-algebra/vectors-and-matrices/README.md)) for section 7.

## Outline

One variable: [expected value](#1-expected-value-the-balance-point), [functions and linearity](#2-functions-of-a-variable-and-linearity), [variance](#3-variance-and-standard-deviation), [higher moments](#4-higher-moments-skewness-and-kurtosis), [moment generating functions](#5-moment-generating-functions). Several variables: [covariance and correlation](#6-covariance-and-correlation), [covariance matrix](#7-the-covariance-matrix), [conditional expectation](#8-conditional-expectation-and-the-two-total-laws). Many samples: [sample mean, LLN and CLT](#9-the-sample-mean-lln-and-clt).

> [!NOTE]
> **Concept ownership.** This topic teaches expectation, variance, moments, MGFs, covariance, correlation, the covariance matrix, conditional expectation, the law of large numbers and the central limit theorem in full. Later topics recap them and link back (see the [ownership map](../../../docs/design-notes.md)).

| Left for later | Where |
|---|---|
| Estimators, their bias, and why some formulas divide by $n - 1$ | [Estimation and MLE](../estimation-and-mle/README.md) |
| Confidence intervals and tests | [Hypothesis testing](../hypothesis-testing-and-confidence-intervals/README.md) |
| Priors and posteriors | [Bayesian probability](../bayesian-probability/README.md) |
| Principal component analysis (PCA) | [Dimensionality reduction](../../../machine-learning/dimensionality-reduction/README.md) |

## Key intuition

### Notation at a glance

| You see | It means |
|---|---|
| $E[X]$, $\mu$ | expected value (mean) of $X$ |
| $\mathrm{Var}(X)$, $\sigma^2$ | variance; $\sigma$ is the standard deviation |
| $M_X(t)$ | moment generating function |
| $\mathrm{Cov}(X, Y)$, $\rho$ | covariance and correlation |
| $\Sigma$ | covariance matrix (capital sigma; not a sum sign here) |
| $E[Y \mid X]$ | conditional expectation of $Y$ given $X$ |
| $\bar X_n$ | the sample mean of $n$ values |

### 1. Expected value: the balance point

The [login variable](../random-variables/README.md) counts attempts, with values $1, 2, 3, 4$ and probabilities $0.4, 0.3, 0.2, 0.1$. Over many users about 40% need one attempt, 30% need two, and so on, so the average weights each value by its probability: $1 \times 0.4 + 2 \times 0.3 + 3 \times 0.2 + 4 \times 0.1 = 2$. This weighted average is the **expected value**, **expectation** or **mean**:

```math
E[X] = \sum_x x\,p(x) \quad \text{(discrete)}, \qquad E[X] = \int_{-\infty}^{\infty} x\,f(x)\,dx \quad \text{(continuous)}.
```

It is defined when the sum or integral **converges absolutely**: $`\sum_x \lvert x\rvert p(x)`$ or $`\int \lvert x\rvert f(x)\,dx`$ is finite. Without this, adding the terms in another order could give another answer.

Picture the probabilities as weights on a beam. The mean is where the beam balances, because the pulls on the two sides cancel: $(-1)(0.4) + (0)(0.3) + (1)(0.2) + (2)(0.1) = 0$.

![Left: stems of height 0.4, 0.3, 0.2 and 0.1 at 1 to 4 on a beam with a triangular support under the value 2. Right: the reply-time density shaded, with a support under 1.73.](assets/balance-point.png)
*The support sits where the distribution would balance.*

For the reply time $T$ from [Random Variables](../random-variables/README.md), with $f(t) = 0.4t$ on $[0, 1]$ and $0.4$ on $(1, 3]$:

```math
E[T] = \int_0^1 0.4t^2\,dt + \int_1^3 0.4t\,dt = \frac{0.4}{3} + 1.6 = \frac{26}{15} \approx 1.73 \text{ hours}.
```

**Some distributions have no mean.** The **Cauchy** distribution has density $`f(x) = \frac{1}{\pi(1 + x^2)}`$, a symmetric bell with very heavy tails. Far out, $`\lvert x\rvert f(x)`$ behaves like $`1/(\pi \lvert x\rvert)`$, whose area is infinite. So $E[X]$ does not exist, although the picture is centred at $0$. Section 9 shows what that does to averages.

**Check yourself:** (1) A game pays $10$ points with probability $0.3$ and nothing otherwise. What is the expected payout? (2) Is that a payout you can ever receive?

<details><summary>Answers</summary>

(1) $10 \times 0.3 + 0 \times 0.7 = 3$. (2) No. An expected value is a long-run average and need not be a possible value.

</details>

### 2. Functions of a variable, and linearity

Suppose the app makes you wait $2^X$ seconds in total after $X$ login attempts. What is the average wait? You could first find the distribution of $2^X$, but there is no need: weight each **result** by the probability of the **input** that produces it.

```math
E[g(X)] = \sum_x g(x)\,p(x) \qquad \text{or} \qquad E[g(X)] = \int g(x)\,f(x)\,dx,
```

provided the same expression with $`\lvert g(x)\rvert`$ is finite. Here $E[2^X] = 2(0.4) + 4(0.3) + 8(0.2) + 16(0.1) = 5.2$ seconds.

**The average of a function is usually not the function of the average.** $2^{E[X]} = 4$, not $5.2$. **Jensen's inequality** gives the direction when $g$ is [convex](../../calculus-and-optimization/constrained-optimization-and-kkt/README.md) (it curves upward, so it never drops below its tangent lines): $E[g(X)] \ge g(E[X])$, if both expectations exist. To see why, let $\mu = E[X]$. The tangent at $\mu$ gives $g(x) \ge g(\mu) + s(x - \mu)$ for a slope $s$, and averaging both sides makes the last term vanish. For a **concave** $g$ (curving downward), such as the logarithm, the inequality flips.

**Linearity** is the case where you may move the average inside. For any constants $a$, $b$, $c$ and any $X$, $Y$ with finite means:

```math
E[aX + bY + c] = a\,E[X] + b\,E[Y] + c.
```

No independence is needed. In the discrete case, $\sum_x \sum_y (x + y) p(x, y)$ splits into one sum with $x$ and one with $y$, and summing out the other variable leaves a marginal each time, so $E[X + Y] = E[X] + E[Y]$.

**Indicator variables.** For an event $A$, let $I_A$ be $1$ if $A$ happens and $0$ if not. Then $E[I_A] = 1 \times P(A) + 0 = P(A)$. To find an expected **count**, write the count as a sum of indicators and add their probabilities.

*Example.* A data loader picks $10$ images at random, with replacement, from a set of $10$. How many different images does it see on average? Let $I_k = 1$ if image $k$ is picked at least once. One pick misses it with probability $0.9$, so $E[I_k] = 1 - 0.9^{10} \approx 0.651$. The number of distinct images is $I_1 + \dots + I_{10}$, with mean $10 \times 0.651 = 6.51$. The indicators are dependent (if nine images are missed, the tenth must be picked), but linearity holds anyway.

**Check yourself:** (1) Each login attempt takes $5$ seconds, and a page load adds $2$. Find the mean of $5X + 2$. (2) Each of $30$ emails is spam with probability $0.2$, possibly in bursts. What is the expected number of spam emails?

<details><summary>Answers</summary>

(1) $5 \times 2 + 2 = 12$ seconds. (2) $30 \times 0.2 = 6$. Bursts make the emails dependent but leave the mean alone.

</details>

### 3. Variance and standard deviation

Two delivery services both average $30$ minutes. One takes $29$ to $31$, the other $10$ to $50$. To tell them apart, measure how far values fall from the mean. Plain deviations $X - \mu$ average to zero, so square them first. The **variance** and **standard deviation** are

```math
\mathrm{Var}(X) = E\big[(X - \mu)^2\big], \qquad \sigma = \sqrt{\mathrm{Var}(X)}, \qquad \mu = E[X].
```

They exist when $E[X^2]$ is finite. Variance is in squared units (minutes squared), and the square root brings $\sigma$ back to minutes. Expanding the square and using linearity gives a shortcut:

```math
E[X^2 - 2\mu X + \mu^2] = E[X^2] - 2\mu^2 + \mu^2, \qquad \text{so} \qquad \mathrm{Var}(X) = E[X^2] - (E[X])^2.
```

For the login variable, $E[X^2] = 1(0.4) + 4(0.3) + 9(0.2) + 16(0.1) = 5$, so $\mathrm{Var}(X) = 5 - 2^2 = 1$ and $\sigma = 1$ attempt.

**Shifting and scaling.** $aX + b$ has deviations $a(X - \mu)$, so $\mathrm{Var}(aX + b) = a^2 \mathrm{Var}(X)$ and its standard deviation is $`\lvert a\rvert \sigma`$. A shift moves every value together and leaves the spread alone. The wait $5X + 2$ has variance $25$.

**Bernoulli.** $X$ is $0$ or $1$, so $X^2 = X$ and $E[X^2] = E[X] = p$. Hence the mean is $p$ and the variance is $p - p^2 = p(1-p)$, largest when $p = 0.5$.

**Binomial.** Write the number of successes as $X = I_1 + \dots + I_n$, one indicator per trial. Linearity gives $E[X] = np$. For **independent** variables the variances also add (section 6 shows why), so $\mathrm{Var}(X) = np(1-p)$. No sum over binomial coefficients is needed.

**Uniform.** For $U$ uniform on $[0, 1]$, $`E[U] = \int_0^1 u\,du = 1/2`$ and $E[U^2] = 1/3$, so $\mathrm{Var}(U) = 1/3 - 1/4 = 1/12$. A uniform variable on $[a, b]$ is $a + (b - a)U$, so its mean is $(a+b)/2$ and its variance $(b-a)^2/12$. The other families are listed in [the comparison table](../probability-distributions/README.md#7-the-families-side-by-side).

**Check yourself:** (1) Find $\mathrm{Var}(3X - 1)$ for the login variable. (2) What is the standard deviation of a fair coin coded $0$ and $`1`$?

<details><summary>Answers</summary>

(1) $9 \times 1 = 9$. (2) $\sqrt{0.5 \times 0.5} = 0.5$.

</details>

### 4. Higher moments: skewness and kurtosis

The $`k`$-th **moment** (or raw moment) of $X$ is $E[X^k]$, and the $`k`$-th **central moment** is $E[(X - \mu)^k]$. They exist when $`E[\lvert X\rvert^k]`$ is finite. The mean is the first moment and the variance the second central moment.

To describe shape apart from location and spread, standardise first: $Z = (X - \mu)/\sigma$, with $\sigma > 0$.

- **Skewness** $E[Z^3]$ measures lopsidedness. Cubing keeps the sign, so a long right tail gives a positive value and a symmetric distribution gives $0$.
- **Kurtosis** $E[Z^4]$ measures how much of the spread comes from rare, large deviations: the weight of the tails. A normal has kurtosis $3$, and **excess kurtosis** means kurtosis minus $3$. Libraries differ in which one they report.

![Left: a density with a peak near 1 and a long tail to the right, with the mean line to the right of the median line. Right: a normal and a Laplace density on a log scale; the Laplace one stays much higher far from the centre.](assets/skew-and-kurtosis.png)
*Skewness is about the two sides differing. Kurtosis is about how slowly the tails fall.*

*Example.* For the login variable $X - \mu$ takes the values $-1, 0, 1, 2$. So $E[(X-\mu)^3] = -0.4 + 0 + 0.2 + 0.8 = 0.6$, and with $\sigma = 1$ the skewness is $0.6$: the tail points right.

**Check yourself:** (1) Times are converted from seconds to milliseconds. What happens to the mean, the variance and the skewness? (2) Two datasets have the same mean and variance. Must they look alike?

<details><summary>Answers</summary>

(1) The mean is multiplied by $1000$, the variance by $10^6$, and the skewness does not change, because $Z$ has no units. (2) No. Their skewness and tails can differ completely.

</details>

### 5. Moment generating functions

One function can store all the moments. The **moment generating function** (MGF) of $X$ is

```math
M_X(t) = E\big[e^{tX}\big].
```

We say it **exists** if it is finite for every $t$ in some open interval around $0$. The Cauchy has none. The name comes from the [Taylor series](../../calculus-and-optimization/derivatives-and-taylor-series/README.md) $e^{tX} = 1 + tX + t^2X^2/2! + \cdots$, which carries every power of $X$. When the MGF exists we may average term by term:

```math
M_X(t) = 1 + t\,E[X] + \frac{t^2}{2!}E[X^2] + \frac{t^3}{3!}E[X^3] + \cdots
```

Differentiating $k$ times and setting $t = 0$ removes every other term, so $`M_X^{(k)}(0) = E[X^k]`$.

*Example: exponential with rate $`\lambda`$.*

```math
M(t) = \int_0^\infty e^{tx}\,\lambda e^{-\lambda x}\,dx = \frac{\lambda}{\lambda - t} \qquad \text{for } t \lt \lambda.
```

Then $M'(t) = \lambda/(\lambda - t)^2$ and $M''(t) = 2\lambda/(\lambda - t)^3$. So $E[X] = 1/\lambda$, $E[X^2] = 2/\lambda^2$, and $\mathrm{Var}(X) = 1/\lambda^2$, as in the family table.

**Sums become products.** If $X$ and $Y$ are independent, $e^{t(X+Y)} = e^{tX}e^{tY}$ is a product of independent factors, so $M_{X+Y}(t) = M_X(t) M_Y(t)$.

**Uniqueness** (stated without proof): if two MGFs exist and are equal on an open interval around $0$, the two variables have the same distribution. So the sum of $k$ independent $\text{Exp}(\lambda)$ waits has MGF $(\lambda/(\lambda-t))^k$. Integrating $e^{tx}$ against the gamma density with shape $k$ and rate $\lambda$ gives the same function, so the sum has that gamma distribution, as the [waiting-time story](../probability-distributions/README.md#6-gamma-and-beta) said.

**Check yourself:** A Poisson variable with parameter $\lambda$ has $M(t) = e^{\lambda(e^t - 1)}$. (1) Find its mean from $M'(0)$. (2) What is the distribution of the sum of independent Poisson variables with parameters $2$ and $`5`$?

<details><summary>Answers</summary>

(1) $M'(t) = \lambda e^t M(t)$, so $M'(0) = \lambda$. (2) The product of the MGFs is $e^{7(e^t - 1)}$, so the sum is Poisson with parameter $7$.

</details>

### 6. Covariance and correlation

Do two quantities tend to be above their means at the same time? Multiply the two deviations and average. That is the **covariance**:

```math
\mathrm{Cov}(X, Y) = E\big[(X - \mu_X)(Y - \mu_Y)\big] = E[XY] - E[X]\,E[Y].
```

It is positive when the deviations usually share a sign and negative when they usually differ. From the definition: $\mathrm{Cov}(X, X) = \mathrm{Var}(X)$, it is symmetric, $\mathrm{Cov}(aX + b, cY + d) = ac \mathrm{Cov}(X, Y)$, and $\mathrm{Cov}(X + W, Y) = \mathrm{Cov}(X, Y) + \mathrm{Cov}(W, Y)$.

Covariance depends on the units. Dividing by both standard deviations (which must be positive) gives the unit-free **correlation**:

```math
\rho = \frac{\mathrm{Cov}(X, Y)}{\sigma_X\,\sigma_Y}, \qquad -1 \le \rho \le 1.
```

The bounds follow from standardised variables: $0 \le \mathrm{Var}(Z_X \pm Z_Y) = 2 \pm 2\rho$. The extremes $\rho = \pm 1$ occur exactly when $Y = aX + b$ with probability $1$. Correlation measures how close the relation is to a **straight line**.

*Example.* In the [shopping-session table](../probability-distributions/README.md#8-joint-distributions), $X$ is the device ($1$ for phone) and $Y$ the items bought. There $E[X] = 0.6$, $E[Y] = 0.38$ and $E[XY] = 0.12 + 2 \times 0.03 = 0.18$. So $\mathrm{Cov} = 0.18 - 0.6 \times 0.38 = -0.048$. With $\mathrm{Var}(X) = 0.24$ and $\mathrm{Var}(Y) = 0.3756$, $\rho \approx -0.16$: phone sessions buy slightly less.

**The variance of a sum** follows by squaring $(X - \mu_X) + (Y - \mu_Y)$:

```math
\mathrm{Var}(X + Y) = \mathrm{Var}(X) + \mathrm{Var}(Y) + 2\,\mathrm{Cov}(X, Y).
```

With many variables, add all the variances plus $2 \mathrm{Cov}$ for every pair.

**Independent implies uncorrelated.** For independent discrete variables $`\sum_x \sum_y xy\, p_X(x) p_Y(y)`$ factorises into $E[X] E[Y]$ (integrals do the same), so the covariance is $0$ and variances add.

**The converse is false.** A robot takes one step north, south, east or west, each with probability $1/4$. Let $X$ be its eastward and $Y$ its northward displacement. One of them is always $0$, so $XY = 0$, and both means are $0$: the covariance is $0$. Yet $P(X = 1, Y = 1) = 0$ while $P(X = 1) P(Y = 1) = 1/16$. Knowing that $X = 1$ tells you $Y = 0$.

![Four scatter plots: a tight rising cloud, a looser falling cloud, a round cloud, and a ring. The last two both have correlation near zero.](assets/correlation-gallery.png)
*A ring and a shapeless cloud can have the same correlation.*

> [!WARNING]
> **Correlation is not causation.** Support tickets and server load may rise together because both follow the number of active users. A hidden common cause, causation in the other direction, the way the data were selected, or chance can all produce correlation.

**Check yourself:** (1) In the table example, what are the covariance and correlation of $2X + 1$ and $`-Y`$? (2) When is $`\mathrm{Var}(X - Y) = \mathrm{Var}(X) + \mathrm{Var}(Y)`$?

<details><summary>Answers</summary>

(1) $\mathrm{Cov} = 2 \times (-1) \times (-0.048) = 0.096$ and the correlation is $+0.16$: only the sign can change under rescaling. (2) When the covariance is $0$, since in general $\mathrm{Var}(X - Y) = \mathrm{Var}(X) + \mathrm{Var}(Y) - 2 \mathrm{Cov}(X, Y)$.

</details>

### 7. The covariance matrix

With $d$ variables of finite variance, stack them in a vector $X = (X_1, \dots, X_d)$ with mean vector $\mu$. The **covariance matrix** $\Sigma$ has entry $`\mathrm{Cov}(X_i, X_j)`$ in row $i$, column $j$: variances on the diagonal, covariances off it. In one line, $`\Sigma = E\big[(X - \mu)(X - \mu)^T\big]`$.

For a matrix $A$ and a vector $b$, the new vector $AX + b$ has deviations $A(X - \mu)$, so by linearity

```math
\mathrm{Cov}(AX + b) = E\big[A(X-\mu)(X-\mu)^T A^T\big] = A\,\Sigma A^T.
```

This one rule contains the earlier ones. A single row $a^T$ gives $`\mathrm{Var}(a^T X) = a^T \Sigma a`$. A variance cannot be negative, so $a^T \Sigma a \ge 0$ for every $a$: $\Sigma$ is **symmetric positive semidefinite**. Its [eigenvalues](../../linear-algebra/eigenvalues-and-eigenvectors/README.md) are therefore not negative, and its eigenvectors can be chosen perpendicular. They point along the axes of an oval cloud, and each eigenvalue is the variance in that direction.

*Example.* Take two features with variances $4$ and $3$ and covariance $2$, and form their sum and difference:

```math
\Sigma = \begin{pmatrix} 4 & 2 \\ 2 & 3 \end{pmatrix}, \quad A = \begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix}, \quad A\,\Sigma A^T = \begin{pmatrix} 11 & 1 \\ 1 & 3 \end{pmatrix}.
```

So the sum has variance $4 + 3 + 2 \times 2 = 11$, the difference $4 + 3 - 2 \times 2 = 3$, and their covariance is $1$.

![Left: a tilted cloud of points with an ellipse and two perpendicular arrows along its axes. Right: the cloud after taking sum and difference, wider horizontally and less tilted.](assets/covariance-ellipse.png)
*A linear map turns the cloud and its ellipse together. Arrows are eigenvectors, two standard deviations long.*

**Check yourself:** (1) For this $\Sigma$, find $\mathrm{Var}(X_1 - 2X_2)$. (2) Why can a matrix with $1$ on the diagonal and $2$ off it not be a covariance matrix?

<details><summary>Answers</summary>

(1) $4 + 4 \times 3 - 4 \times 2 = 8$. (2) It would give $\mathrm{Var}(X_1 - X_2) = 1 + 1 - 4 = -2$. Put differently, the correlation would be $2$.

</details>

### 8. Conditional expectation and the two total laws

Fix $X = x$ and take the mean of the [conditional distribution](../probability-distributions/README.md#9-marginal-and-conditional-distributions) of $Y$. This is the **conditional expectation** $E[Y \mid X = x]$, and the variance of the same distribution is $\mathrm{Var}(Y \mid X = x)$. Before $X$ is known, $E[Y \mid X]$ is a random variable: a function of $X$.

Averaging the group means, weighted by group size, returns the overall mean. This is the **law of total expectation**, valid when $`E[\lvert Y\rvert]`$ is finite: $`E[Y] = E\big[E[Y \mid X]\big]`$. In the discrete case, $`\sum_x p_X(x) \sum_y y\, p_{Y \mid X}(y \mid x)`$ is a sum of $`y\, p(x, y)`$ over all pairs. The **law of total variance**, valid when $E[Y^2]$ is finite, splits the spread into a part **within** groups and a part **between** them:

```math
\mathrm{Var}(Y) = E\big[\mathrm{Var}(Y \mid X)\big] + \mathrm{Var}\big(E[Y \mid X]\big).
```

*Example.* A cache answers 80% of requests, with mean time $20$ ms and standard deviation $5$. The other 20% miss, with mean $120$ ms and standard deviation $30$. Then:

- $E[Y] = 0.8 \times 20 + 0.2 \times 120 = 40$ ms;
- within groups: $0.8 \times 25 + 0.2 \times 900 = 200$;
- between groups: $0.8 (20 - 40)^2 + 0.2 (120 - 40)^2 = 1600$.

So $\mathrm{Var}(Y) = 1800$ and $\sigma \approx 42$ ms. Most of the spread comes from **whether** a request hits the cache, which no amount of tuning inside each path would remove.

**Check yourself:** (1) The hit rate rises to 90%. What is the mean time? (2) When is the between-groups part zero?

<details><summary>Answers</summary>

(1) $0.9 \times 20 + 0.1 \times 120 = 30$ ms. (2) When every group has the same mean, so that $E[Y \mid X]$ is a constant.

</details>

### 9. The sample mean, LLN and CLT

Let $X_1, \dots, X_n$ be **independent and identically distributed** (iid): separate draws from one distribution, with mean $\mu$ and variance $\sigma^2$. Their **sample mean** $`\bar X_n = (X_1 + \dots + X_n)/n`$ is itself random. Linearity and the variance rules give

```math
E[\bar X_n] = \mu, \qquad \mathrm{Var}(\bar X_n) = \frac{n\sigma^2}{n^2} = \frac{\sigma^2}{n}.
```

The average is centred on the truth, and its typical distance from it is $\sigma/\sqrt{n}$. This settles a promise from [Probability Basics](../probability-basics/README.md#8-estimating-probabilities-by-simulation): a simulated frequency $\hat p$ is the sample mean of indicators with $\mu = p$ and $\sigma^2 = p(1-p)$, so its typical error is $\sqrt{p(1-p)/n}$. For $p = 0.19$ and $n = 100$ that is $0.039$.

**Chebyshev's inequality.** For any $Y$ with finite variance and any $\varepsilon > 0$,

```math
P\big(\lvert Y - E[Y]\rvert \ge \varepsilon\big) \le \frac{\mathrm{Var}(Y)}{\varepsilon^2}.
```

*Why:* if $I$ indicates the event on the left, then $\varepsilon^2 I \le (Y - E[Y])^2$ in every outcome. Average both sides.

**Law of large numbers (LLN).** Apply it to $\bar X_n$: the chance of missing $\mu$ by $\varepsilon$ or more is at most $\sigma^2/(n\varepsilon^2)$, which goes to $0$. So $\bar X_n$ concentrates on $\mu$. (This is the **weak** law. A finite mean is enough for it, and also for the **strong** law, which says that with probability $1$ the sequence of averages converges to $\mu$. Without a mean it can fail: the average of $n$ Cauchy draws is just as spread out as a single draw.)

**Central limit theorem (CLT).** The LLN says where the average goes. The CLT describes the shape of its remaining error. If the $X_i$ are iid with finite mean $\mu$ and finite variance $\sigma^2 > 0$, then for every $z$

```math
P\left(\frac{\bar X_n - \mu}{\sigma/\sqrt{n}} \le z\right) \to \Phi(z) \quad \text{as } n \to \infty.
```

So for large $n$, $\bar X_n$ is approximately $N(\mu, \sigma^2/n)$, whatever the shape of one draw. It is a statement about the **average**. The data themselves stay as skewed as they were, and the theorem does not say how large $n$ must be: the more skewed the data, the larger.

![Three histograms of averages of exponential values. For n = 1 the histogram is very skewed and far from the normal curve, for n = 5 it is closer, and for n = 36 they nearly coincide.](assets/clt.png)
*As more values are averaged, the histogram narrows and becomes a bell.*

*Example.* Waits are exponential with mean $2$ minutes, so $\sigma = 2$. For the average of $36$ waits, $\sigma/\sqrt{n} = 1/3$, and $`P(\bar X > 2.5) \approx 1 - \Phi(1.5) = 0.067`$. The exact gamma value is $0.074$. Chebyshev only promises that $`P(\lvert \bar X - 2\rvert \ge 0.5) \le 4/9`$, about $0.44$, where the CLT estimates $0.13$: a guarantee is looser than an approximation.

**Check yourself:** (1) By what factor does the typical error of an average shrink if you collect four times the data? (2) Does the CLT apply to averages of Cauchy draws?

<details><summary>Answers</summary>

(1) It halves. (2) No. There is no mean or variance, so the conditions fail.

</details>

## The same ideas in Python

The blocks share one session. First the login variable, exactly and by simulation.

```python
import numpy as np

x, p = np.array([1, 2, 3, 4]), np.array([0.4, 0.3, 0.2, 0.1])
mean = x @ p
var = (x - mean) ** 2 @ p
print("E[X] =", round(float(mean), 3), " Var =", round(float(var), 3))
print("E[2^X] =", round(float(2.0 ** x @ p), 3), " 2^E[X] =", round(float(2 ** mean), 3))

rng = np.random.default_rng(0)
s = rng.choice(x, size=1_000_000, p=p)
print("simulated:", round(float(s.mean()), 3), round(float(s.var()), 3))
```

```text
E[X] = 2.0  Var = 1.0
E[2^X] = 5.2  2^E[X] = 4.0
simulated: 2.001 1.001
```

`np.var` and `np.std` divide by $n$ by default. The `ddof=1` option divides by $n - 1$, which [estimation](../estimation-and-mle/README.md) explains. `np.cov` uses $n - 1$ by default and wants one variable per **row** unless you pass `rowvar=False`.

```python
S = np.array([[4.0, 2.0], [2.0, 3.0]])
A = np.array([[1.0, 1.0], [1.0, -1.0]])
print((A @ S @ A.T).tolist())

data = rng.multivariate_normal([0, 0], S, size=500_000)
print(np.round(np.cov(data @ A.T, rowvar=False), 2).tolist())
print(round(float(np.corrcoef(data, rowvar=False)[0, 1]), 3), round(float(2 / np.sqrt(12)), 3))
```

```text
[[11.0, 1.0], [1.0, 3.0]]
[[10.97, 0.99], [0.99, 3.0]]
0.577 0.577
```

Finally the waiting-time average: simulation, the normal approximation and the exact value.

```python
from scipy import stats

avg = rng.exponential(scale=2.0, size=(200_000, 36)).mean(axis=1)
print("mean, sd:", round(float(avg.mean()), 3), round(float(avg.std()), 3))
print("P(avg > 2.5) simulated:", round(float(np.mean(avg > 2.5)), 4))
print("normal approximation:  ", round(float(stats.norm(2, 1 / 3).sf(2.5)), 4))
print("exact gamma:           ", round(float(stats.gamma(a=36, scale=2).sf(36 * 2.5)), 4))
```

```text
mean, sd: 2.0 0.334
P(avg > 2.5) simulated: 0.0754
normal approximation:   0.0668
exact gamma:            0.0742
```

## Common mistakes

- **Writing $`E[g(X)] = g(E[X])`$.** It holds for $g(x) = ax + b$, and usually not otherwise. In particular $E[1/X]$ is not $1/E[X]$.
- **Writing $E[XY] = E[X] E[Y]$ or adding variances without checking.** Both need zero covariance. Adding means needs nothing.
- **Forgetting the square.** $\mathrm{Var}(-2X) = 4 \mathrm{Var}(X)$, and standard deviations of independent variables do not add.
- **Reading zero correlation as independence,** or any correlation as a cause.
- **Expecting the LLN to repay a streak.** After five heads a fair coin still lands heads with probability $0.5$. The streak is diluted, not cancelled.
- **Saying the CLT makes data normal.** It concerns averages and sums.

## Why this matters for AI/ML

### A training loss is a sample mean

The quantity a model should make small is the **expected loss** $`E[\ell]`$ over new examples. It cannot be computed, so we average the loss over $n$ examples. For a fixed model and iid examples, that average has mean $`E[\ell]`$ and standard deviation $`\sigma_\ell/\sqrt{n}`$. A model that was fitted to the same examples usually scores too well on them, which is why evaluation uses [held-out data](../../../machine-learning/knn-and-model-evaluation/README.md).

### Mini-batch gradients

[Mini-batch gradient descent](../../calculus-and-optimization/gradient-descent-and-its-variants/README.md) averages the gradients of $B$ examples. Draw them independently and uniformly from the training set, and each has the full-data gradient as its expected value. So the mini-batch gradient is **unbiased** (right on average), and the variance of each component falls like $1/B$. Four times the batch halves the noise.

### Standardising, batch normalisation and PCA

Replacing a feature by $(x - \text{mean})/\text{std}$ gives it mean $0$ and variance $1$, so that no feature dominates just because of its units. **Batch normalisation** does this to values inside a network, using each mini-batch's mean and variance, and then applies a learned scale and shift. **PCA** takes the covariance matrix of the data and keeps the eigenvectors with the largest eigenvalues, the directions of largest variance ([dimensionality reduction](../../../machine-learning/dimensionality-reduction/README.md)).

### Weight initialisation

A neuron computes $z = \sum_{i=1}^n w_i x_i$. Start with independent weights of mean $0$ and variance $s^2$, independent of the inputs. Each term has mean $0$, different terms have covariance $E[w_i] E[w_j] E[x_i x_j] = 0$, and so $\mathrm{Var}(z) = n s^2 E[x^2]$ when all inputs share the same $E[x^2]$. Choosing $s^2$ near $1/n$ keeps signals from growing or dying layer after layer; with ReLU activations $2/n$ is used ([neural network basics](../../../deep-learning/neural-network-basics/README.md)).

### Averaging models

Let $M$ models make errors with mean $0$, variance $\sigma^2$ each, and correlation $\rho$ between every pair. The variance of a sum, divided by $M^2$, gives the variance of the averaged error:

```math
\mathrm{Var}(\text{average}) = \rho\,\sigma^2 + \frac{(1 - \rho)\,\sigma^2}{M}.
```

Ten independent models cut the variance to $0.1\sigma^2$. With $\rho = 0.5$ they reach only $0.55\sigma^2$, and no number of models goes below $0.5\sigma^2$. This is why ensembles work best with members that make **different** mistakes.

## Summary

- The expected value is the probability-weighted average, and it exists only if the sum or integral converges absolutely.
- $E$ is linear for any variables. A function passes through it only if it is linear, and convex functions give $E[g(X)] \ge g(E[X])$.
- $\mathrm{Var}(X) = E[X^2] - E[X]^2$, and $\mathrm{Var}(aX + b) = a^2 \mathrm{Var}(X)$. Skewness and kurtosis describe shape.
- An MGF that exists near $0$ gives moments by differentiation, turns independent sums into products, and pins down the distribution.
- Covariance measures linear association, and $\mathrm{Cov}(AX) = A \Sigma A^T$.
- The total variance is the spread within groups plus the spread between them.
- An average of $n$ iid values has variance $\sigma^2/n$, converges to $\mu$, and is approximately normal for large $n$.

The next topic, [Bayesian probability](../bayesian-probability/README.md), turns conditional probabilities around to learn from data.

## Further reading

Chapter pointers and free links are in [resources.md](resources.md).

## Practice

- [Notebook](notebook.ipynb): every idea on this page, simulated and compared with exact answers.

  | Lesson section | Notebook section |
  |---|---|
  | 1 to 5. One variable | 1. Running averages, 2. A mean that never settles, 3. Function of the mean, 4. Linearity with dependence, 5. Shape, 6. Differentiating an MGF |
  | 6 to 8. Several variables | 7. Variance of sums, 8. Uncorrelated but dependent, 9. Covariance ellipses, 10. Total expectation by group |
  | 9 and AI/ML | 11. Histograms of averages, 12. Mini-batch gradients, 13. Ensembles |

- [Exercises](exercises/problems.md) (with [solutions](exercises/solutions.md)): eleven problems, easy to harder.
- [Assignment](assignment.md): compare invented delivery routes, find the least variable mix, and explain a misleading correlation.

---

[← Previous: Probability Distributions](../probability-distributions/README.md) | [Next: Bayesian Probability →](../bayesian-probability/README.md)
