# Probability Distributions

**Course:** [Probability and Statistics](../README.md) · **Hands-on:** [notebook.ipynb](notebook.ipynb) · **Practice:** [exercises](exercises/problems.md), [assignment](assignment.md)

How many requests will reach your server in the next minute? Will the next email be spam? Questions like these come back so often that their answers have names: Poisson, exponential, Bernoulli, normal and a few others. Each name is a ready-made random variable with one or two dials you can turn. This topic introduces the common ones, then shows how to describe two random quantities at once, which you need for predicting a label from features.

## Learning goals

By the end of this topic you can:

- choose a family of distributions from the story behind some data, and say what its parameters mean;
- compute probabilities for Bernoulli, binomial, Poisson, uniform, exponential, normal, gamma and beta variables, by hand and with `scipy.stats`, without mixing up parametrisations;
- derive the binomial formula by counting, and show how the Poisson and exponential distributions describe the same stream of events;
- read a joint table or joint density, and get marginal and conditional distributions from it;
- decide whether two random variables are independent;
- describe the bivariate normal distribution and what its parameter $\rho$ does.

## Prerequisites

- Conditional probability, independence of events, the law of total probability and counting from [Probability Basics](../probability-basics/README.md).
- PMF, PDF, CDF, quantiles and inverse transform sampling from [Random Variables](../random-variables/README.md).
- Integrals from [Integrals](../../calculus-and-optimization/integrals/README.md), and double integrals from [Multivariable Calculus](../../calculus-and-optimization/multivariable-calculus/README.md).
- Basic NumPy from [Python Basics](../../../getting-started/python-basics/README.md), for the code.

## Outline

Sections 1 to 7 cover one variable at a time: [families](#1-families-parameters-and-stories), [yes/no and counts](#2-bernoulli-categorical-and-binomial), [Poisson](#3-poisson-counts-at-a-steady-rate), [waiting times](#4-uniform-and-exponential), [normal](#5-the-normal-distribution), [gamma and beta](#6-gamma-and-beta) and a [comparison table](#7-the-families-side-by-side). Sections 8 to 11 cover two variables: [joint](#8-joint-distributions), [marginal and conditional](#9-marginal-and-conditional-distributions), [independence](#10-independent-random-variables) and the [bivariate normal](#11-the-bivariate-normal).

> [!NOTE]
> **Concept ownership.** This topic teaches the named families, joint, marginal and conditional distributions, and independence of random variables in full. Later topics recap them and link back (see the [ownership map](../../../docs/design-notes.md)).

**What this topic leaves for later.**

| Question | Where it is answered |
|---|---|
| What are expectation, variance, covariance and correlation? | [Expectation, variance and covariance](../expectation-variance-and-covariance/README.md) |
| How does evidence update a belief about a parameter (Bayes' theorem, priors, conjugacy)? | [Bayesian probability](../bayesian-probability/README.md) |
| How do you find the parameters from data? | [Estimation and MLE](../estimation-and-mle/README.md) |
| Multinomial, multivariate Gaussian in depth, sampling methods | [Markov chains and sampling](../markov-chains-and-sampling/README.md) |

## Key intuition

### Notation at a glance

| You see | It means |
|---|---|
| $X \sim \text{Poisson}(3)$ | "$`X`$ has (is distributed as) a Poisson distribution with parameter $`3`$" |
| $p_X(x)$, $f_X(x)$ | the PMF (discrete) or PDF (continuous) of $X$ |
| $\Phi(z)$ | the CDF of the standard normal distribution |
| $p_{X,Y}(x, y)$, $f_{X,Y}(x, y)$ | the joint PMF or PDF of the pair $(X, Y)$ |
| $p_{Y \mid X}(y \mid x)$, $f_{Y \mid X}(y \mid x)$ | the conditional PMF or PDF of $Y$ when $X = x$ |
| $\rho$ | "rho", the tilt parameter of the bivariate normal |

### 1. Families, parameters, and stories

A **family** of distributions is a formula with blanks in it. The blanks are **parameters**: numbers you fix to pick one member of the family. "A message is spam with probability $`p`$" is a family. Setting $p = 0.3$ picks one distribution from it.

You rarely invent a PMF or PDF from scratch. You listen to the story behind the data and ask what kind of quantity it is. A yes/no result, a count, a waiting time, a measurement that scatters around a typical value and an unknown proportion each point to a different family. The family is an assumption about the world, so afterwards you check it against the data (a histogram is the first test).

**Check yourself**
1. Which family would you try first for the number of typos in a page of text?
2. In $X \sim \text{Bernoulli}(0.3)$, what is the family and what is the parameter?

<details><summary>Answers</summary>

1. Poisson: a count of events in a fixed amount of space, with no natural upper limit.
2. The family is Bernoulli and the parameter is $p = 0.3$.
</details>

### 2. Bernoulli, categorical, and binomial

A **Bernoulli** variable records one trial with two outcomes, coded $1$ ("success") and $0$ ("failure"). With $p$ the probability of success, $0 \le p \le 1$:

$$P(X = x) = p^x (1-p)^{1-x}, \qquad x = 0 \text{ or } 1.$$

The exponents are a switch: $x = 1$ leaves $p$, and $x = 0$ leaves $1-p$. If a spam filter flags a message with probability $0.3$, then $P(X=0) = 0.7$. "Success" is only a label for whatever you count.

A **categorical** variable has $K$ possible outcomes with probabilities $p_1, \dots, p_K$ that add to $1$, such as cat $0.7$, dog $0.2$, other $0.1$. Bernoulli is the case $K = 2$. Now repeat the trial. The **binomial** distribution, written $\text{Binomial}(n, p)$, counts the successes $X$ in $n$ trials, under three conditions: $n$ is fixed in advance, the trials are independent, and each succeeds with the same probability $p$.

To find $P(X = k)$, take one particular sequence with $k$ successes, such as success, success, failure, ..., failure. Independence lets you multiply, giving $p^k (1-p)^{n-k}$. Every other sequence with $k$ successes has the same probability, and there are $\binom{n}{k}$ of them, one for each choice of which trials succeed. Adding them gives

$$P(X = k) = \binom{n}{k} p^k (1-p)^{n-k}, \qquad k = 0, 1, \dots, n.$$

*Example.* An app sends $8$ notifications, each opened with probability $0.25$, independently, so the number opened is $X \sim \text{Binomial}(8, 0.25)$. (If they all arrive while one person is on holiday, independence fails.) The chance that exactly $2$ are opened is

$$P(X = 2) = \binom{8}{2}(0.25)^2(0.75)^6 = 28 \times 0.0625 \times 0.1780 = 0.311.$$

**Check yourself**
1. For the $8$ notifications, what is $P(X = 0)$?
2. You draw $5$ cards from a deck without putting them back and count the hearts. Is that binomial?

<details><summary>Answers</summary>

1. $0.75^8 \approx 0.100$.
2. No. Each draw changes the deck, so the trials are not independent.
</details>

### 3. Poisson: counts at a steady rate

A help chat receives $3$ messages per minute on average. How many arrive in the next minute? There is no fixed number of trials, only events spread over time. The **Poisson** distribution fits when events happen one at a time, independently of each other, at a constant average rate. With $\lambda$ ("lambda", $\lambda > 0$) the average number of events in the window:

```math
P(X = k) = e^{-\lambda}\,\frac{\lambda^k}{k!}, \qquad k = 0, 1, 2, \dots
```

For $\lambda = 3$: $P(X = 0) = e^{-3} = 0.0498$ and $P(X = 2) = e^{-3}\cdot 9/2 = 0.224$. The parameter depends on the window. At $3$ per minute, a $5$-minute window has $\lambda = 15$.

**Where the formula comes from.** Cut the minute into $n$ tiny slots. Each slot holds a message with probability $3/n$ (and at most one, if slots are tiny), independently. The count is then $\text{Binomial}(n, 3/n)$. Watch $P(X=2)$ as the slots shrink:

| $n$ | $10$ | $30$ | $100$ | $1000$ | Poisson |
|---|---|---|---|---|---|
| $P(X = 2)$ | $0.2335$ | $0.2277$ | $0.2252$ | $0.2242$ | $0.2240$ |

For general $\lambda$ and $k$, rearrange the binomial formula with $p = \lambda / n$:

$$\binom{n}{k}\left(\frac{\lambda}{n}\right)^k\left(1 - \frac{\lambda}{n}\right)^{n-k} = \frac{\lambda^k}{k!}\cdot\frac{n(n-1)\cdots(n-k+1)}{n^k}\cdot\left(1 - \frac{\lambda}{n}\right)^{n}\left(1 - \frac{\lambda}{n}\right)^{-k}.$$

As $n \to \infty$ with $k$ fixed, the second and fourth factors go to $1$ and the third goes to $e^{-\lambda}$ (a [limit](../../calculus-and-optimization/limits-and-continuity/README.md) you may know as the definition of $e$). So Poisson approximates a binomial with many trials and small $p$, using $\lambda = np$.

**Check yourself**
1. Messages arrive at $3$ per minute. What is $P(\text{no message in } 2 \text{ minutes})$?
2. Would you use Poisson for the number of people entering a cinema in a minute, when they arrive in families?

<details><summary>Answers</summary>

1. $\lambda = 6$, so $e^{-6} \approx 0.0025$.
2. Not without care. People arriving in groups break "one at a time, independently".
</details>

### 4. Uniform and exponential

**Uniform (recap).** $X \sim \text{Uniform}(a, b)$ has the flat density $f(x) = \frac{1}{b-a}$ on $[a, b]$ and $0$ elsewhere, so probability is proportional to length. If a sync starts at a uniform moment in the next $30$ seconds, $P(X < 10) = 10/30$.

**Exponential.** Now ask how long you wait for the next message. The **exponential** distribution with **rate** $\lambda > 0$ has

$$f(x) = \lambda e^{-\lambda x}, \qquad F(x) = 1 - e^{-\lambda x}, \qquad x \ge 0.$$

Short waits are the most likely and long ones become rarer at a steady rate. At $3$ messages per minute, $P(\text{wait} > 0.5 \text{ min}) = e^{-1.5} = 0.223$.

> [!IMPORTANT]
> Some books and `scipy` describe the exponential by its **scale** $\beta = 1/\lambda$, the typical wait, so that $f(x) = \frac1\beta e^{-x/\beta}$. A rate of $3$ per minute is a scale of $1/3$ minute.

**The same stream, seen two ways.** "The wait $T$ is longer than $`t`$" is the same event as "zero messages in the first $t$ minutes". The count in that window is Poisson with parameter $\lambda t$, so $P(T > t) = e^{-\lambda t}$, which is the exponential formula. A stream with independent $\text{Exp}(\lambda)$ gaps is called a **Poisson process** of rate $\lambda$. Its counts in separate windows are independent, and a window of length $t$ holds a $\text{Poisson}(\lambda t)$ number of events.

![Top: a timeline with dots marking event times over ten minutes, with the gap between two neighbouring events labelled. Bottom: bars showing the number of events in each one-minute window.](assets/poisson-process.png)
*One stream of events gives both the gaps (exponential) and the counts per window (Poisson).*

**Memorylessness.** You have already waited $s$ minutes with no message. The chance of waiting at least $t$ more is

$$P(T > s + t \mid T > s) = \frac{e^{-\lambda(s+t)}}{e^{-\lambda s}} = e^{-\lambda t} = P(T > t).$$

This is realistic for arrivals from many independent users, and unrealistic for a battery that wears out.

**Check yourself**
1. With rate $\lambda = 0.2$ per minute, find $P(T > 10)$.
2. In the same setting you have waited $20$ minutes. What is $P(T > 30 \mid T > 20)$?

<details><summary>Answers</summary>

1. $e^{-2} \approx 0.135$.
2. The same, $0.135$, by memorylessness.
</details>

### 5. The normal distribution

Add up many small independent effects (measurement jitter, tiny delays) and the total often has a bell-shaped histogram. The **normal** or **Gaussian** distribution $X \sim N(\mu, \sigma^2)$ has

$$f(x) = \frac{1}{\sigma\sqrt{2\pi}}\exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right).$$

$\mu$ ("mu") is the **centre** of the bell. $\sigma > 0$ ("sigma") is its **spread**, called the standard deviation; $\sigma^2$ is the variance. The notation $N(\mu, \sigma^2)$ lists the variance, while `scipy.stats.norm` takes $\sigma$ itself as `scale`. The [Gaussian integral](../../calculus-and-optimization/multivariable-calculus/README.md) explains the $\sqrt{2\pi}$, which makes the area $1$.

**Standardising.** The variable $Z = (X - \mu)/\sigma$ is $N(0, 1)$, the **standard normal**: subtracting moves the centre to $0$ and dividing rescales the spread to $1$. So one CDF, $\Phi(z) = P(Z \le z)$, serves every normal: $P(X \le x) = \Phi\big((x - \mu)/\sigma\big)$. The density has no elementary antiderivative, so $\Phi$ is computed numerically (`scipy.stats.norm.cdf`). By symmetry $\Phi(-z) = 1 - \Phi(z)$.

*Example.* Delivery times are $N(32, 4^2)$ minutes. Then $P(X > 40) = 1 - \Phi\big((40-32)/4\big) = 1 - \Phi(2) = 0.0228$. The reverse question, "within what time do $`90\%`$ arrive?", is a [quantile](../random-variables/README.md): $z = 1.2816$, so $x = 32 + 1.2816 \times 4 = 37.1$ minutes. (The model also gives a negligible chance to negative times, a reminder that it is an approximation.)

**The 68-95-99.7 rule.** A normal value lands within $1$, $2$, $3$ standard deviations of $\mu$ with probability about $0.683$, $0.954$, $0.997$.

![A bell curve with three nested shaded bands marking one, two and three standard deviations either side of the mean, labelled 68, 95 and 99.7 percent.](assets/normal-rule.png)
*Almost everything is within three standard deviations of the centre.*

**Check yourself**
1. Heights in a made-up game are $N(100, 15^2)$. About what fraction lies between $70$ and $130$?
2. For the delivery times, find $P(28 \le X \le 36)$.

<details><summary>Answers</summary>

1. That is $\mu \pm 2\sigma$, so about $`95\%`$.
2. $\mu \pm \sigma$, so about $0.683$.
</details>

### 6. Gamma and beta

**Gamma: waiting for several events.** The wait for the $k$-th message is the sum of $k$ independent $\text{Exp}(\lambda)$ gaps. It exceeds $x$ exactly when fewer than $k$ messages arrive in $[0, x]$, so for $k = 2$:

$$P(T_2 > x) = P(0 \text{ or } 1 \text{ arrivals}) = e^{-\lambda x}(1 + \lambda x).$$

Differentiating $1 - P(T_2 > x)$ gives the density $\lambda^2 x e^{-\lambda x}$. The pattern for whole $k$ is $f(x) = \lambda^k x^{k-1}e^{-\lambda x}/(k-1)!$. The **gamma** distribution allows any **shape** $\alpha > 0$ (rate $\lambda > 0$, $x > 0$):

```math
f(x) = \frac{\lambda^\alpha}{\Gamma(\alpha)}\, x^{\alpha - 1} e^{-\lambda x}, \qquad \Gamma(\alpha) = \int_0^\infty u^{\alpha-1}e^{-u}\,du.
```

The **gamma function** $\Gamma$ extends the factorial, with $\Gamma(k) = (k-1)!$. Shape $1$ is the exponential. In `scipy` this is `gamma(a=alpha, scale=1/lam)`. Some books write the scale $\beta = 1/\lambda$ instead. At $3$ messages per minute, the chance that the third takes more than a minute is $e^{-3}(1 + 3 + 9/2) = 0.423$.

**Beta: a distribution over a proportion.** A click-through rate is a number between $0$ and $1$ that you may not know. The **beta** distribution with shapes $a > 0$, $b > 0$ describes such a number:

```math
f(x) = \frac{x^{a-1}(1-x)^{b-1}}{B(a, b)}, \qquad 0 \lt x \lt 1, \qquad B(a, b) = \frac{\Gamma(a)\,\Gamma(b)}{\Gamma(a+b)}.
```

$B(a, b)$ makes the area $1$. Larger $a$ pushes mass toward $1$, larger $b$ toward $0$, and larger $a + b$ narrows the hump. *Example.* For $\text{Beta}(2, 4)$, $`B = 1!\,3!/5! = 1/20`$, so $f(x) = 20x(1-x)^3$ and $`P(X \lt 0.5) = \int_0^{0.5} 20x(1-x)^3\,dx = 0.8125`$. Using a beta to update a belief about a rate from data belongs to [Bayesian probability](../bayesian-probability/README.md).

![Left: gamma densities for shapes 1, 2 and 5, moving right and becoming more symmetric as the shape grows. Right: beta densities on 0 to 1, including a flat one, a U shape, a centred hump and two lopsided humps.](assets/gamma-beta-shapes.png)
*Gamma lives on positive numbers. Beta lives between 0 and 1 and can take very different shapes.*

**Check yourself**
1. Which beta distribution is the same as $\text{Uniform}(0, 1)$?
2. What is the name of a gamma with shape $1$ and rate $4$?

<details><summary>Answers</summary>

1. $\text{Beta}(1, 1)$: both powers are $0$, so the density is constant.
2. $\text{Exp}(4)$.
</details>

### 7. The families side by side

The last three columns give the long-run average, the spread (variance) and the `scipy.stats` object. Average and spread are explained in [the next topic](../expectation-variance-and-covariance/README.md).

| Family | Values | Typical story (parameters) | Average | Spread | `scipy.stats` |
|---|---|---|---|---|---|
| Bernoulli | $0, 1$ | one yes/no ($p$) | $p$ | $p(1-p)$ | `bernoulli(p)` |
| Categorical | $K$ labels | one label ($p_1, \dots, p_K$) | none | none | use `rng.choice` |
| Binomial | $0$ to $n$ | successes in $n$ tries ($n$, $p$) | $np$ | $np(1-p)$ | `binom(n, p)` |
| Poisson | $0, 1, 2, \dots$ | events in a window ($\lambda$) | $\lambda$ | $\lambda$ | `poisson(lam)` |
| Uniform | $[a, b]$ | no value preferred ($a$, $b$) | $(a+b)/2$ | $(b-a)^2/12$ | `uniform(a, b-a)` |
| Exponential | $x \ge 0$ | wait for one event (rate $\lambda$) | $1/\lambda$ | $1/\lambda^2$ | `expon(scale=1/lam)` |
| Gamma | $x \gt 0$ | wait for several events (shape $\alpha$, rate $\lambda$) | $\alpha/\lambda$ | $\alpha/\lambda^2$ | `gamma(alpha, scale=1/lam)` |
| Normal | all reals | many small effects ($\mu$, $\sigma^2$) | $\mu$ | $\sigma^2$ | `norm(mu, sigma)` |
| Beta | $(0, 1)$ | unknown proportion ($a$, $b$) | $a/(a+b)$ | $\dfrac{ab}{(a+b)^2(a+b+1)}$ | `beta(a, b)` |

For discrete families `scipy` offers `.pmf`, for continuous ones `.pdf`, and both have `.cdf`, `.sf` (which is $1 - F$), `.ppf` (quantile) and `.rvs` (random samples). Categorical labels are not numbers, so they have no average.

**Check yourself**
1. `expon(3)` in `scipy`: is $3$ the rate?
2. Which `scipy` call gives $N(10, 25)$?

<details><summary>Answers</summary>

1. No. The first argument of `expon` is `loc`, a shift. For rate $3$ write `expon(scale=1/3)`.
2. `norm(loc=10, scale=5)`, because $25$ is the variance.
</details>

### 8. Joint distributions

Real data comes in bundles: a device type and a purchase count, a sensor's temperature and its humidity. The **joint distribution** of $X$ and $Y$ says how likely each *pair* of values is.

**Discrete.** The **joint PMF** is $p_{X,Y}(x, y) = P(X = x \text{ and } Y = y)$. Its values are non-negative and add to $1$. For two variables it is a table. Here $X$ is the device in a shopping session ($0$ desktop, $1$ phone) and $Y$ the number of items bought:

| | $Y=0$ | $Y=1$ | $Y=2$ | row total |
|---|---|---|---|---|
| $X=0$ | $0.24$ | $0.12$ | $0.04$ | $0.40$ |
| $X=1$ | $0.45$ | $0.12$ | $0.03$ | $0.60$ |
| column total | $0.69$ | $0.24$ | $0.07$ | $1.00$ |

The probability of an event is the sum of its cells: $P(Y \ge 1) = 0.12 + 0.04 + 0.12 + 0.03 = 0.31$.

**Continuous.** The **joint PDF** $f_{X,Y}(x, y) \ge 0$ is a surface over the plane with total volume $1$, and the probability of a region $R$ is the volume above it, a [double integral](../../calculus-and-optimization/multivariable-calculus/README.md):

```math
P\big((X, Y) \in R\big) = \iint_R f_{X,Y}(x, y)\,dA.
```

*Example.* Let $X$ be the fraction of a video that loads and $Y$ the fraction watched, so $0 \le Y \le X \le 1$, with density $f(x, y) = 3x$ on that triangle and $0$ outside. It integrates to $1$, since $`\int_0^1\int_0^x 3x\,dy\,dx = \int_0^1 3x^2\,dx = 1`$. The chance that more than half of the loaded part is watched is $`\int_0^1\int_{x/2}^x 3x\,dy\,dx = \int_0^1 \frac32 x^2\,dx = \frac12`$.

![Left: a shaded triangle below the line y equals x, darker toward the right, with a vertical dashed slice at x equals 0.6. Middle: the marginal density of X, rising as three x squared. Right: the flat conditional density of Y on the slice, from 0 to 0.6.](assets/joint-triangle.png)
*The joint density on a triangle, a marginal, and a conditional slice.*

A density is not a probability: it can exceed $1$ (here it reaches $3$), and single points and lines have probability $0$.

**Check yourself**
1. From the table, find $P(X = 1, Y = 0)$ and $P(Y = 2)$.
2. For $f(x, y) = 3x$ on the triangle, what is $P(X \le 0.5)$?

<details><summary>Answers</summary>

1. $0.45$ and $0.07$.
2. $`\int_0^{0.5} 3x^2\,dx = 0.125`$.
</details>

### 9. Marginal and conditional distributions

**Marginal** distributions describe one variable while ignoring the other. Add, or integrate, over every value of the unwanted one:

```math
p_X(x) = \sum_y p_{X,Y}(x, y), \qquad f_X(x) = \int_{-\infty}^{\infty} f_{X,Y}(x, y)\,dy.
```

In the table they are the row and column totals, written in the margins, hence the name. This is the law of total probability from [Probability Basics](../probability-basics/README.md). For the video density, $`f_X(x) = \int_0^x 3x\,dy = 3x^2`$ and $`f_Y(y) = \int_y^1 3x\,dx = \frac32(1 - y^2)`$, both on $[0, 1]$.

**Conditional** distributions describe $Y$ once you know $X = x$. Take the slice of the joint at $x$ and divide by its total so it adds to $1$ again:

$$p_{Y \mid X}(y \mid x) = \frac{p_{X,Y}(x, y)}{p_X(x)}, \qquad f_{Y \mid X}(y \mid x) = \frac{f_{X,Y}(x, y)}{f_X(x)},$$

defined when $p_X(x) > 0$ (or $f_X(x) > 0$). In the continuous case $P(X = x) = 0$, and this ratio is how conditioning on $X = x$ is defined. It is the limit of conditioning on a thin strip around $x$.

*Table.* Among phone sessions, divide the $X=1$ row by $0.60$: $0.75$, $0.20$, $0.05$. Among desktop sessions it is $0.60$, $0.30$, $0.10$. The direction matters: $P(Y=0 \mid X=1) = 0.75$, but $P(X=1 \mid Y=0) = 0.45/0.69 = 0.65$. Turning one into the other is [Bayes' theorem](../bayesian-probability/README.md). *For the density,* $f_{Y \mid X}(y \mid x) = 3x/3x^2 = 1/x$ for $0 \le y \le x$: given $x$, the watched fraction is uniform on $[0, x]$.

Rearranged, **joint = conditional times marginal**: $`f_{X,Y}(x, y) = f_{Y \mid X}(y \mid x)\,f_X(x)`$. You can build a joint distribution in two steps, first draw $X$, then draw $Y$ given it.

**Check yourself**
1. From the table, what is the distribution of $X$ given $Y = 2$?
2. For the video density, what is $P(Y \le 0.3 \mid X = 0.6)$?

<details><summary>Answers</summary>

1. Divide the $Y=2$ column by $0.07$: desktop $4/7$, phone $3/7$.
2. $Y \mid X=0.6$ is uniform on $[0, 0.6]$, so $0.3/0.6 = 0.5$.
</details>

### 10. Independent random variables

$X$ and $Y$ are **independent** when learning one tells you nothing about the other. The precise statement is that the joint factorises for **every** pair $(x, y)$:

```math
p_{X,Y}(x, y) = p_X(x)\,p_Y(y) \quad\text{or}\quad f_{X,Y}(x, y) = f_X(x)\,f_Y(y).
```

(For densities, a few isolated points or lines may differ, since they carry no probability.) It follows that $`P(X \in A, Y \in B) = P(X \in A)\,P(Y \in B)`$ for any sets $A$ and $B$, and that every conditional equals the marginal.

*The table is dependent.* $P(X=0, Y=0) = 0.24$, but $0.40 \times 0.69 = 0.276$. An independent table with the same margins would hold $0.276$ there. So the margins alone do not determine the joint.

*A shortcut to dependence.* The possible values of an independent pair form a "rectangle": every value of $X$ can occur with every value of $Y$. In the video example they form a triangle ($X = 0.2$ rules out $Y = 0.5$), so the variables are dependent.

*A rectangle is not enough.* Take $f(x, y) = x + y$ on the unit square. The marginals are $x + \frac12$ and $y + \frac12$, and their product $(x + \frac12)(y + \frac12)$ is not $x + y$ (at $(0, 0)$ it is $\frac14$ against $0$). By contrast $f(x, y) = 4xy$ on the square equals $(2x)(2y)$, so those two are independent.

**Check yourself**
1. $f(x, y) = e^{-x-y}$ for $x, y \ge 0$. Independent?
2. A uniform point in a disc has coordinates $X$, $Y$. Independent?

<details><summary>Answers</summary>

1. Yes: it is $e^{-x}\cdot e^{-y}$ on a rectangle (a quarter plane), two independent $\text{Exp}(1)$ variables.
2. No. The disc is not a rectangle: if $X$ is near the edge, $Y$ must be near $0$.
</details>

### 11. The bivariate normal

Two temperature sensors on one server rack each read about $40$ degrees with spread $2$, and they tend to be high or low together. The **bivariate normal** is the two-variable bell. It has two centres $\mu_X, \mu_Y$, two spreads $\sigma_X, \sigma_Y > 0$, and one number $\rho$ with $-1 \lt \rho \lt 1$ that sets the **tilt** of its oval contour lines.

![Three contour plots of a bivariate normal. With rho equal to minus 0.8 the ovals tilt downward, with rho equal to 0 they are circles, and with rho equal to 0.8 they tilt upward, with a vertical dashed line marking a slice.](assets/bivariate-normal.png)
*In standardised units, $`\rho`$ tilts and narrows the ovals. The dot is the centre of the dashed slice.*

With $u = (x-\mu_X)/\sigma_X$ and $v = (y-\mu_Y)/\sigma_Y$:

$$f(x, y) = \frac{1}{2\pi\sigma_X\sigma_Y\sqrt{1-\rho^2}}\exp\left(-\frac{u^2 - 2\rho uv + v^2}{2(1-\rho^2)}\right).$$

It has three useful properties. Each marginal is normal, $X \sim N(\mu_X, \sigma_X^2)$, whatever $\rho$ is. Each slice is normal too:

```math
Y \mid X = x \;\sim\; N\left(\mu_Y + \rho\,\sigma_Y\frac{x - \mu_X}{\sigma_X},\;\; \sigma_Y^2(1-\rho^2)\right).
```

And for this family, $\rho = 0$ exactly when $X$ and $Y$ are independent. The formal name of $\rho$ is [correlation](../expectation-variance-and-covariance/README.md).

*Example.* Take $\rho = 0.8$. Sensor X reads $43$, which is $1.5$ spreads high. Sensor Y given that is normal with centre $40 + 0.8 \times 2 \times 1.5 = 42.4$ and spread $2\sqrt{1 - 0.64} = 1.2$. So $P(Y > 44 \mid X = 43) = 1 - \Phi(1.333) = 0.091$, four times the unconditional $P(Y > 44) = 0.023$.

**Check yourself**
1. In the example, what are the centre and spread of $Y$ given $X = 38$?
2. What happens to the spread of the slice as $\rho$ approaches $1$?

<details><summary>Answers</summary>

1. $X$ is one spread low, so the centre is $40 - 0.8 \times 2 = 38.4$ and the spread is still $1.2$.
2. It shrinks toward $0$: $X$ almost determines $Y$.
</details>

## The same ideas in Python

`scipy.stats` objects carry the parameters, so check the parametrisation when you create one.

```python
from scipy import stats

print(stats.binom(8, 0.25).pmf(2))            # section 2
print(stats.poisson(3).pmf(2))                # section 3
print(stats.expon(scale=1/3).sf(0.5))         # rate 3, P(wait > 0.5)
print(stats.gamma(a=3, scale=1/3).sf(1))      # third event after 1 minute
print(stats.norm(loc=32, scale=4).sf(40))     # N(32, 4^2), P(X > 40)
print(stats.beta(2, 4).cdf(0.5))              # Beta(2, 4)
```

```text
0.31146240234375
0.22404180765538775
0.22313016014842982
0.42319008112684364
0.022750131948179195
0.8125
```

Simulation is a good check. Here exponential gaps at rate $3$ are turned back into counts per minute, and compared with the Poisson PMF.

```python
import numpy as np

rng = np.random.default_rng(0)
arrivals = np.cumsum(rng.exponential(scale=1/3, size=400_000))
minutes = int(arrivals[-1])
counts = np.bincount(arrivals[arrivals < minutes].astype(int), minlength=minutes)
print(np.round([(counts == k).mean() for k in range(5)], 3))
print(np.round(stats.poisson(3).pmf(range(5)), 3))
```

```text
[0.051 0.149 0.223 0.221 0.169]
[0.05  0.149 0.224 0.224 0.168]
```

For tables, marginals are sums along an axis and conditionals are divisions.

```python
joint = np.array([[0.24, 0.12, 0.04], [0.45, 0.12, 0.03]])   # rows: X, columns: Y
p_x, p_y = joint.sum(axis=1), joint.sum(axis=0)
print(p_x, p_y)
print(joint / p_x[:, None])                                   # each row: Y given X
print(np.allclose(joint, np.outer(p_x, p_y)))                 # independent?
```

```text
[0.4 0.6] [0.69 0.24 0.07]
[[0.6  0.3  0.1 ]
 [0.75 0.2  0.05]]
False
```

## Common mistakes

- **Mixing up rate and scale.** `expon(scale=1/lam)`, not `expon(lam)`. Say which one you mean.
- **Passing the variance to `norm`.** $N(32, 16)$ is `norm(32, 4)`.
- **Reading a density as a probability.** $f(x) = 3$ is allowed. Probabilities are areas and volumes.
- **Using binomial when trials influence each other** or when $p$ changes between them.
- **Swapping $P(Y \mid X)$ and $P(X \mid Y)$.** In the table they are $0.75$ and $0.65$.
- **Calling variables independent after checking one cell,** or after looking only at the marginals.
- **Assuming memorylessness for anything that waits.** Among continuous waiting times, only the exponential has it.

## Why this matters for AI/ML

### Classifiers and joint distributions

A binary classifier such as [logistic regression](../../../machine-learning/logistic-regression-and-naive-bayes/README.md) outputs one number $p$, the parameter of a Bernoulli distribution for the label. A multi-class network ends in a softmax, which outputs $p_1, \dots, p_K$, a categorical distribution.

Think of a dataset as samples from a joint distribution $p(x, y)$ of features $x$ and label $y$. A classifier such as logistic regression models only the conditional $p(y \mid x)$. One such as naive Bayes also models how $x$ is distributed, through $`p(x \mid y)\,p(y)`$, the two-step factorisation of section 9.

### Noise, weights, and counts

Linear regression is usually read as $y = wx + b + \varepsilon$ with noise $\varepsilon \sim N(0, \sigma^2)$, so that $y \mid x \sim N(wx + b, \sigma^2)$. Neural networks often start training with weights drawn from a normal distribution with a small, carefully chosen $\sigma$ (see [neural network basics](../../../deep-learning/neural-network-basics/README.md)).

**Counts.** Requests per minute, clicks per hour and defects per batch are first modelled as Poisson. When the counts vary much more than $\lambda$ (bursts, daily cycles), the constant-rate assumption is broken and you need a richer model.

### Mixtures of Gaussians

One bell cannot describe data with two clusters, say short and long sessions. A **mixture** first picks a component $j$ with probability $w_j$ (a categorical choice), then draws from $N(\mu_j, \sigma_j^2)$. Its density is $\sum_j w_j f_j(x)$, a weighted sum of bells. Fitting the parameters is the subject of [density estimation and GMMs](../../../machine-learning/density-estimation-and-gmm/README.md).

![A histogram with two humps, a solid curve following it, and two dashed bell curves showing the weighted components that add up to the solid curve.](assets/gaussian-mixture.png)
*Two weighted Gaussians add up to a two-humped density.*

### When the family is a bad match

Suppose response-time errors are standard normal $`99\%`$ of the time, but $`1\%`$ of the time come from a much wider $N(0, 10^2)$. The chance of an error larger than $4$ in size is $0.0070$. A single $N(0,1)$ model says $0.000063$, over $100$ times too small, so an alarm built on it fires far more often than promised. Data with such **heavy tails** needs a different family.

## Summary

- A family is a formula with parameters. Pick one from the story (yes/no, count, wait, scatter, proportion), then check it against data.
- Binomial counts successes in $n$ independent trials. Poisson counts events at a steady rate and is the many-trials, small-$`p`$ limit of binomial. Exponential gaps and Poisson counts describe one process, and the exponential is memoryless.
- Normal: standardise with $z = (x-\mu)/\sigma$ and use $\Phi$. Gamma adds exponential waits. Beta describes a proportion.
- For two variables, the joint gives everything. Sum or integrate out for marginals, renormalise a slice for conditionals.
- Independent means the joint factorises everywhere. The bivariate normal has normal marginals and slices, with tilt $\rho$.

## Further reading

Chapter pointers and free links are in [resources.md](resources.md).

## Practice

- [Notebook](notebook.ipynb): each family against a simulation, binomial to Poisson, gaps and counts, memorylessness, the normal rule, beta shapes, a joint table, a density on a triangle, bivariate normal slices, a mixture, and matching data to families. It follows the order of this page.
- [Exercises](exercises/problems.md) (with [solutions](exercises/solutions.md)): ten problems, easy to harder.
- [Assignment](assignment.md): choose and check distributions for the logs of an invented web service, then build its joint table.

---

[← Previous: Random Variables](../random-variables/README.md) | [Next: Expectation Variance and Covariance →](../expectation-variance-and-covariance/README.md)
