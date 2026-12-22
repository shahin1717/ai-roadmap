# Random Variables

**Course:** [Probability and Statistics](../README.md) · **Hands-on:** [notebook.ipynb](notebook.ipynb) · **Practice:** [exercises](exercises/problems.md), [assignment](assignment.md)

An outcome can be anything: a sequence of coin flips, an email, a user's visit to an app. To calculate with outcomes you turn them into numbers, such as the number of heads, a spam score, or minutes spent. A **random variable** is that rule for reading a number off an outcome. Once you have one, you can ask how likely each value is, draw the answer as a graph, transform it, and make a computer produce fresh values with the same behaviour.

## Learning goals

By the end of this topic you can:

- turn outcomes of an experiment into a random variable and write events such as $`\{X \le x\}`$;
- build a probability mass function or a density, check that it is valid, and normalise it;
- read, build and use a cumulative distribution function, including the difference between $<$ and $\le$;
- compute quantiles and medians from a CDF;
- find the distribution of a function of a random variable, including the factor $\lvert dx/dy\rvert$;
- generate samples from a distribution you choose, using only uniform random numbers.

## Prerequisites

- Sample spaces, events, the probability axioms, conditional probability and independence from [Probability Basics](../probability-basics/README.md).
- Areas, antiderivatives and the fundamental theorem of calculus from [Integrals](../../calculus-and-optimization/integrals/README.md), and the chain rule from [Derivatives and Taylor series](../../calculus-and-optimization/derivatives-and-taylor-series/README.md).
- Basic Python and NumPy from [Python Basics](../../../getting-started/python-basics/README.md).

## Outline

- [1. From outcomes to numbers](#1-from-outcomes-to-numbers)
- [2. Discrete random variables and the PMF](#2-discrete-random-variables-and-the-pmf)
- [3. The cumulative distribution function](#3-the-cumulative-distribution-function)
- [4. Continuous random variables and densities](#4-continuous-random-variables-and-densities)
- [5. From density to CDF and back](#5-from-density-to-cdf-and-back)
- [6. Quantiles and the median](#6-quantiles-and-the-median)
- [7. Functions of a random variable](#7-functions-of-a-random-variable)
- [8. Inverse transform sampling](#8-inverse-transform-sampling)
- [The same ideas in Python](#the-same-ideas-in-python)
- [Common mistakes](#common-mistakes)
- [Why this matters for AI/ML](#why-this-matters-for-aiml)

> [!NOTE]
> **Concept ownership.** This topic teaches random variables, support, the PMF, the density (PDF), the CDF, quantiles, transformations of one variable and inverse transform sampling. Later topics recap them and link back (see the [ownership map](../../../docs/design-notes.md)).

**What this topic leaves for later.**

| Question | Where it is answered |
|---|---|
| Which named distributions come up again and again (Bernoulli, normal and others), and how do several variables behave together? | [Probability distributions](../probability-distributions/README.md) |
| What is the average value of a random variable, and how spread out is it? | [Expectation, variance and covariance](../expectation-variance-and-covariance/README.md) |
| How do you sample when the CDF cannot be inverted? | [Markov chains and sampling](../markov-chains-and-sampling/README.md) |

## Key intuition

### Notation at a glance

| You see | It means |
|---|---|
| $X$, $Y$, $T$ (capitals) | a random variable: a number that depends on the outcome |
| $x$, $y$, $t$ (small letters) | an ordinary number, a value the variable might take |
| $p_X(x)$ | the probability mass function, $P(X = x)$ |
| $f_X(x)$ | the probability density function: probability per unit of $x$ |
| $F_X(x)$ | the cumulative distribution function, $P(X \le x)$ |
| $Q(q)$, also written $F^{-1}(q)$ | the quantile function |
| $X \sim \text{Uniform}(a, b)$ | "$`X`$ has the uniform distribution on the interval from $a$ to $`b`$" |

The subscript in $p_X$, $f_X$ and $F_X$ says which variable is meant. It is dropped when only one is around.

### 1. From outcomes to numbers

A data centre has two independent temperature sensors. Sensor A fails on a given day with probability $0.1$ and sensor B with probability $0.2$. The sample space has four outcomes, and you care about one number: how many sensors failed.

| Outcome (A, B) | Probability | $X$ = number of failures |
|---|---|---|
| (works, works) | $0.9 \times 0.8 = 0.72$ | 0 |
| (fails, works) | $0.1 \times 0.8 = 0.08$ | 1 |
| (works, fails) | $0.9 \times 0.2 = 0.18$ | 1 |
| (fails, fails) | $0.1 \times 0.2 = 0.02$ | 2 |

A **random variable** is a function $X : \Omega \to \mathbb{R}$, which gives every outcome $\omega$ in the sample space $\Omega$ a real number $X(\omega)$. (Advanced books add a technical condition called measurability, which never causes trouble in this course.) The name is misleading: the function itself is a fixed rule. The randomness comes from which outcome happens.

Keep the capital and the small letter apart. $X$ is the rule "count the failures". The letter $x$ stands for a particular number such as $1$. The expression $`\{X = x\}`$ is an **event**, the set of all outcomes that $X$ sends to $x$, so it has a probability: $P(X = 1) = 0.08 + 0.18 = 0.26$. In the same way $`\{X \le 1\}`$ is the set of outcomes with at most one failure, and $P(X \le 1) = 0.72 + 0.26 = 0.98$. One sample space can carry many random variables. "1 if sensor A failed, else 0" is another one on the same four outcomes.

**Check yourself:** (1) Let $Y = 1$ if at least one sensor failed and $Y = 0$ otherwise. What is $P(Y = 1)$? (2) Which outcomes make up the event $`\{X \ge 1\}`$?

<details>
<summary>Answers</summary>

(1) $Y = 1$ on the last three rows, so $P(Y = 1) = 0.08 + 0.18 + 0.02 = 0.28$, which is also $1 - 0.72$. (2) (fails, works), (works, fails) and (fails, fails): the same event as $`\{Y = 1\}`$.

</details>

### 2. Discrete random variables and the PMF

A random variable is **discrete** if its possible values can be listed one by one, either a finite list or an endless one such as $1, 2, 3, \dots$. Its **probability mass function** (PMF) gives the probability of each value:

$$p_X(x) = P(X = x).$$

Picture one unit of probability "mass" cut into lumps and placed on the number line. A list of values and probabilities is a valid PMF exactly when

1. $p(x) \ge 0$ for every $x$, and
2. the probabilities over all possible values add up to $1$.

The set of values with $p(x) > 0$ is the **support** of $X$.

**Building one by hand.** A user needs $X$ attempts to log in, where a fourth attempt, through a reset link, always succeeds. Suppose the chances fall off in a straight line: $p(x) = c (5 - x)$ for $x = 1, 2, 3, 4$. Condition 2 fixes the unknown constant: $c (4 + 3 + 2 + 1) = 1$, so $c = 0.1$.

| $x$ | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| $p(x)$ | 0.4 | 0.3 | 0.2 | 0.1 |

**Ranges.** Different values are disjoint events, so add their masses and watch the endpoints. $P(2 \le X \le 3) = 0.3 + 0.2 = 0.5$ and $P(X > 1) = 1 - p(1) = 0.6$, while $P(1 < X < 4) = 0.5$ leaves out both $1$ and $4$.

**Check yourself:** (1) Is $p(k) = k/10$ for $k = 0, 1, 2, 3, 4$ a valid PMF? What is its support? (2) For the login variable, find $P(X \ge 3)$.

<details>
<summary>Answers</summary>

(1) Yes: no value is negative and $(0 + 1 + 2 + 3 + 4)/10 = 1$. The support is $`\{1, 2, 3, 4\}`$, because $p(0) = 0$. (2) $p(3) + p(4) = 0.2 + 0.1 = 0.3$.

</details>

### 3. The cumulative distribution function

The **cumulative distribution function** (CDF) answers "how likely is a value of at most $x$?":

$$F_X(x) = P(X \le x), \qquad \text{for every real number } x.$$

It exists for every random variable, discrete or not. For the login variable you keep a running total of the masses, and remember that $x$ can be any number:

| $x$ | below $1$ | $[1, 2)$ | $[2, 3)$ | $[3, 4)$ | $4$ and above |
|---|---|---|---|---|---|
| $F(x)$ | 0 | 0.4 | 0.7 | 0.9 | 1 |

So $F(2.5) = 0.7$: the chance of at most $2.5$ attempts is the chance of $1$ or $2$.

![Left: four vertical stems of heights 0.4, 0.3, 0.2 and 0.1 at the values 1 to 4. Right: a staircase that jumps by those same heights, with a filled dot on the upper end of each jump and an open dot on the lower end.](assets/pmf-and-cdf.png)
*Each jump of the staircase has the height of one PMF stem. The filled dot shows that the value at a jump is the upper one.*

Every CDF has three properties:

- it **never decreases**, since a larger $x$ allows more outcomes;
- it tends to $0$ as $x \to -\infty$ and to $1$ as $x \to \infty$;
- it is **right-continuous**: approaching a point from the right gives the value at the point. At a jump the point belongs to the upper step, because $\le$ includes it.

**Ranges from a CDF.** For $a < b$, the event $`\{X \le b\}`$ splits into $`\{X \le a\}`$ and $`\{a < X \le b\}`$, so

$$P(a < X \le b) = F(b) - F(a).$$

The left endpoint is excluded and the right one included. For other combinations you need $F(a^-)$, the level just before $a$: $P(X < a) = F(a^-)$ and $P(X = a) = F(a) - F(a^-)$, the size of the jump at $a$.

*Example.* $P(1 < X \le 3) = F(3) - F(1) = 0.9 - 0.4 = 0.5$. Including the endpoint gives $P(1 \le X \le 3) = F(3) - F(1^-) = 0.9 - 0 = 0.9$, larger by $p(1) = 0.4$.

**Check yourself:** (1) Find $P(X < 3)$ and $P(X > 3)$ from $F$. (2) Can a CDF equal $0.8$ at $x = 1$ and $0.6$ at $x = 2$?

<details>
<summary>Answers</summary>

(1) $P(X < 3) = F(3^-) = 0.7$ and $P(X > 3) = 1 - F(3) = 0.1$. (2) No. That would make $P(1 < X \le 2) = -0.2$.

</details>

### 4. Continuous random variables and densities

Now let $T$ be the time, in hours, until a support ticket gets its first reply. It can be $1.3$ or $1.30001$ or anything in between, so there is no list of values to give masses to. Start from data. Sort many reply times into bins and draw each bar with

$$\text{height} = \frac{\text{fraction of values in the bin}}{\text{width of the bin}},$$

so that the *area* of a bar is the fraction in that bin and all the areas add to $1$. With more data and narrower bins, the tops of the bars settle towards a curve.

![Three histograms of reply times, with 100, 2000 and 100000 values, each using narrower bins than the one before, all approaching a curve that rises for one hour and then stays flat until three hours.](assets/histogram-to-density.png)
*More data and narrower bins: the histogram closes in on the curve.*

That curve is a **probability density function** (PDF or density). A random variable is **continuous** here if there is a function $f \ge 0$ such that probability is area under it:

$$P(a \le X \le b) = \int_a^b f(x) dx \quad \text{for all } a \le b.$$

The whole area must be $\int_{-\infty}^{\infty} f(x) dx = 1$. These two conditions, $f \ge 0$ and total area $1$, make a function a valid density (see also [probability as area](../../calculus-and-optimization/integrals/README.md)). The support is where $f(x) > 0$.

The curve in the figure, our running example, rises as $f(t) = 0.4t$ for $0 \le t \le 1$, stays at $f(t) = 0.4$ for $1 < t \le 3$, and is $0$ everywhere else. It is a triangle of area $0.2$ and a rectangle of area $0.8$. The chance of a reply between half an hour and two hours is $\int_{0.5}^{1} 0.4t dt + 0.4 \times 1 = 0.15 + 0.4 = 0.55$.

**Single points have probability zero.** $P(T = 2) = \int_2^2 f = 0$, since a line has no width. This does not make $2$ impossible: some value happens, and each particular one had probability zero. So for a continuous variable $<$ and $\le$ give the same answer. A short interval around a point still has probability, about $f(x)$ times its width: $P(2 \le T \le 2.01) = 0.4 \times 0.01 = 0.004$.

**A density is not a probability.** It is probability per unit of $x$, here "per hour", and it can exceed $1$. The **uniform distribution** on $[a, b]$ spreads probability evenly: $f(x) = 1/(b - a)$ on the interval and $0$ outside. If a network delay is uniform on $0$ to $0.2$ seconds, then $f = 5$ per second on that interval, and the area is still $5 \times 0.2 = 1$. Measured in milliseconds, the same delay has $f = 1/200 = 0.005$ per millisecond.

**Normalising.** Often you know the shape of a density but not its height. Suppose $g(x) = c/x^2$ on $[1, 5]$ and $0$ elsewhere. Then $\int_1^5 c/x^2 dx = \tfrac45 c$, which equals $1$ when $c = \tfrac54$. Dividing a non-negative function by its total area (when that area is positive and finite) turns it into a density.

**Check yourself:** (1) For the reply-time density, find $P(T \le 1)$ and $P(T > 2.5)$. (2) Find $c$ so that $f(x) = c\sqrt{x}$ on $[0, 4]$ is a density.

<details>
<summary>Answers</summary>

(1) $P(T \le 1)$ is the triangle, $0.2$. $P(T > 2.5) = 0.4 \times 0.5 = 0.2$. (2) $\int_0^4 \sqrt{x} dx = \tfrac23 \cdot 4^{3/2} = \tfrac{16}{3}$, so $c = \tfrac{3}{16}$.

</details>

### 5. From density to CDF and back

For a continuous variable the CDF is the area to the left of $x$:

$$F(x) = P(X \le x) = \int_{-\infty}^{x} f(u) du.$$

The [fundamental theorem of calculus](../../calculus-and-optimization/integrals/README.md) runs this backwards: $F'(x) = f(x)$ at every point where $f$ is continuous. So the density is the slope of the CDF, and

$$P(a < X \le b) = F(b) - F(a) = \int_a^b f(x) dx.$$

**Worked example.** Build the CDF of the reply time piece by piece, carrying the area collected so far into the next piece.

- For $t < 0$ nothing has been collected: $F(t) = 0$.
- For $0 \le t \le 1$: $F(t) = \int_0^t 0.4u du = 0.2t^2$, which reaches $F(1) = 0.2$.
- For $1 < t \le 3$: $F(t) = 0.2 + \int_1^t 0.4 du = 0.4t - 0.2$, which reaches $F(3) = 1$.
- For $t > 3$: $F(t) = 1$.

Then $P(0.5 < T \le 2) = F(2) - F(0.5) = 0.6 - 0.05 = 0.55$, the area from section 4. Differentiating the pieces gives back $0.4t$ and $0.4$.

![Left: the reply-time density with the area from 0.5 to 2 shaded and labelled 0.55. Right: its smooth CDF, with the rise between t = 0.5 and t = 2 marked as 0.55.](assets/area-and-cdf.png)
*An area under the density is a difference of heights on the CDF.*

This CDF has no jumps, in line with $P(T = t) = 0$. For $X \sim \text{Uniform}(a, b)$ the same method gives a straight ramp, $F(x) = (x - a)/(b - a)$ for $a \le x \le b$.

**Check yourself:** (1) Find $P(1 < T \le 3)$ from $F$. (2) A variable has $F(x) = x^3/8$ on $[0, 2]$ (with $0$ before and $1$ after). What is its density?

<details>
<summary>Answers</summary>

(1) $F(3) - F(1) = 1 - 0.2 = 0.8$. (2) $f(x) = F'(x) = 3x^2/8$ on $[0, 2]$ and $0$ outside.

</details>

### 6. Quantiles and the median

The CDF takes a value and returns a probability. A **quantile** goes the other way: below which value does a fraction $q$ of the probability lie? For $0 < q < 1$, the **quantile function** is

$$Q(q) = \text{the smallest } x \text{ with } F(x) \ge q.$$

When $F$ is continuous and strictly increasing on the support, this is just the solution of $F(x) = q$, which is why $Q$ is also called the **inverse CDF**, $F^{-1}$. The "smallest $`x`$" wording covers staircases, where $F(x) = q$ may have no solution or many. The **median** is $Q(0.5)$, and the $0.95$ quantile is also called the 95th **percentile**.

*Continuous example.* Invert the reply-time CDF one piece at a time. The pieces meet at height $0.2$, so $Q(q) = \sqrt{5q}$ for $q \le 0.2$ and $Q(q) = 2.5q + 0.5$ for $q > 0.2$. The median is $2.5 \times 0.5 + 0.5 = 1.75$ hours, and $Q(0.95) = 2.875$ means that 95% of tickets get a reply within $2.875$ hours.

*Discrete example.* For the login variable, $F$ first reaches $0.5$ at $x = 2$, so the median is $2$. Also $Q(0.7) = 2$, while $Q(0.75) = 3$. Libraries use several conventions for quantiles of data, so their answers can differ a little. NumPy's `np.quantile(..., method="inverted_cdf")` follows the definition above.

**Check yourself:** (1) Find $Q(0.05)$ for the reply time. (2) Find $Q(0.25)$ for $X \sim \text{Uniform}(10, 30)$.

<details>
<summary>Answers</summary>

(1) $0.05 \le 0.2$, so $Q = \sqrt{0.25} = 0.5$ hours. (2) Solve $(x - 10)/20 = 0.25$, giving $x = 15$.

</details>

### 7. Functions of a random variable

If $X$ is a random variable, so is $Y = g(X)$: first read off $X$, then apply $g$. What is the distribution of $Y$?

**Discrete case: group the values.** Add up the masses of all $x$ that lead to the same $y$:

$$p_Y(y) = \sum_{x : g(x) = y} p_X(x).$$

A review has a star rating $X$ from $1$ to $5$ with probabilities $0.10, 0.05, 0.15, 0.30, 0.40$. A sentiment label $Y$ is $-1$ for one or two stars, $0$ for three and $1$ for four or five. Then $p_Y(-1) = 0.15$, $p_Y(0) = 0.15$ and $p_Y(1) = 0.70$.

**Continuous case: go through the CDF.** A robot drives a $20$ metre track at a speed $X \sim \text{Uniform}(2, 5)$ metres per second. The time it takes is $Y = 20/X$, between $4$ and $10$ seconds. Write $P(Y \le y)$ as a statement about $X$. A short time means a high speed, so the inequality flips:

$$F_Y(y) = P\left(\frac{20}{X} \le y\right) = P\left(X \ge \frac{20}{y}\right) = 1 - \frac{20/y - 2}{3} = \frac{5 - 20/y}{3}.$$

Differentiating gives $f_Y(y) = \dfrac{20}{3y^2}$ on $[4, 10]$. The speed had a flat density and the time does not.

![Left: a flat density for speed cut into three equal slices of probability one third. Right: the density of time, where the same three slices have different widths, tall and narrow for short times and low and wide for long times.](assets/change-of-variables.png)
*Each slice keeps its probability. Where the function squeezes a slice, the density must rise, and where it stretches one, the density falls.*

**Change of variables.** The picture gives a shortcut. Suppose $X$ has density $f_X$, and $g$ is **strictly monotonic** (always increasing or always decreasing) and differentiable, with $g'(x) \ne 0$, on an interval containing the support of $X$. Write $x = h(y)$ for the inverse of $g$. Then, for $y$ among the values $g$ takes on that interval,

$$f_Y(y) = f_X\big(h(y)\big) \left\lvert \frac{dx}{dy} \right\rvert, \qquad \frac{dx}{dy} = h'(y),$$

and $f_Y(y) = 0$ elsewhere. *Why:* if $g$ increases, $F_Y(y) = P(X \le h(y)) = F_X(h(y))$, and the chain rule gives $f_X(h(y)) h'(y)$. If $g$ decreases, $F_Y(y) = 1 - F_X(h(y))$, and the derivative has a minus sign that cancels the negative $h'$. The absolute value covers both cases.

*Check on the robot.* $h(y) = 20/y$ and $\lvert h'(y)\rvert = 20/y^2$, so $f_Y(y) = \tfrac13 \cdot 20/y^2$. Same answer.

The factor $\lvert dx/dy\rvert$ is the one-variable **Jacobian** ([multivariable calculus](../../calculus-and-optimization/multivariable-calculus/README.md)). A change of units shows it plainly: if $Y = 1000X$ converts seconds to milliseconds, then $f_Y(y) = f_X(y/1000)/1000$. When $g$ is not monotonic, as with $\lvert X\rvert$ on both sides of zero, go back to the CDF method.

**Quantiles are easier.** If $g$ is continuous and strictly increasing, the order of values is preserved, so $Q_Y(q) = g(Q_X(q))$ with no Jacobian.

**Check yourself:** (1) $X \sim \text{Uniform}(0, 1)$ and $Y = 3X + 2$. Find $f_Y$. (2) In the robot example, what is the median time?

<details>
<summary>Answers</summary>

(1) $h(y) = (y - 2)/3$ and $\lvert h'\rvert = 1/3$, so $f_Y(y) = 1/3$ on $[2, 5]$: $Y$ is uniform again. (2) $F_Y(y) = 0.5$ gives $5 - 20/y = 1.5$, so $y = 40/7 \approx 5.71$ seconds. This is $20$ divided by the median speed $3.5$.

</details>

### 8. Inverse transform sampling

A computer's random number generator gives you $U \sim \text{Uniform}(0, 1)$. How do you get reply times with the density of section 4? Feed $U$ into the quantile function: $X = Q(U)$.

**Why it works.** For any CDF and any $u$ between $0$ and $1$, $Q(u) \le x$ holds exactly when $u \le F(x)$: the smallest point where $F$ reaches $u$ lies at or before $x$ precisely when $F(x)$ has already reached $u$. For $U \sim \text{Uniform}(0, 1)$ we have $P(U \le p) = p$ for $p$ in $[0, 1]$. Therefore

$$P(X \le x) = P\big(Q(U) \le x\big) = P\big(U \le F(x)\big) = F(x).$$

So $X$ has exactly the CDF $F$.

*Worked example.* Three uniform numbers $0.1$, $0.45$ and $0.8$ become reply times $\sqrt{0.5} \approx 0.707$, $2.5 \times 0.45 + 0.5 = 1.625$ and $2.5$ hours.

![The reply-time CDF with three horizontal arrows starting at heights 0.1, 0.45 and 0.8 on the vertical axis, each meeting the curve and dropping down to the time axis.](assets/inverse-transform.png)
*Uniform heights go in on the vertical axis and samples come out on the horizontal one. Steep parts of the CDF catch more arrows, so values there appear more often.*

The same recipe works for discrete variables: with $u = 0.75$, the login variable gives $3$, the first value where $F \ge 0.75$.

To check a sampler, compare $F$ with the **empirical CDF** $F_n(x)$, the fraction of your $n$ samples that are at most $x$. As $n$ grows, $F_n$ gets close to $F$.

**Neither discrete nor continuous.** Let $X$ be the minutes of video a user uploads in a day. With probability $0.7$ they upload nothing, and otherwise the length is uniform on $(0, 20]$. This **mixed** random variable is called **zero-inflated**. Its CDF jumps to $0.7$ at $x = 0$ and then climbs as $0.7 + 0.3x/20$ up to $x = 20$. A PMF alone misses the slope and a density alone misses the jump, while the CDF describes both: $P(X = 0) = 0.7$ and $P(X \le 10) = 0.85$.

**Check yourself:** (1) With $u = 0.2$ and $u = 0.6$, what reply times do you get? (2) For the upload variable, what value does the recipe give for $u = 0.5$, and for $u = 0.85$?

<details>
<summary>Answers</summary>

(1) $Q(0.2) = 1$ and $Q(0.6) = 2$ hours. (2) $F(0) = 0.7 \ge 0.5$, so $0$. For $u = 0.85$, solve $0.7 + 0.015x = 0.85$, giving $10$ minutes.

</details>

## The same ideas in Python

The first block builds the login PMF and CDF and compares the PMF with a simulation.

```python
import numpy as np

values = np.array([1, 2, 3, 4])                    # login attempts needed
pmf = 0.1 * (5 - values)                           # p(x) = c(5 - x) with c = 0.1
cdf = np.cumsum(pmf)                               # running totals
print("pmf:", np.round(pmf, 3), " total:", round(float(pmf.sum()), 3))
print("cdf:", np.round(cdf, 3))
print("P(1 < X <= 3) =", round(float(cdf[2] - cdf[0]), 3))

rng = np.random.default_rng(0)
draws = rng.choice(values, size=100_000, p=pmf)    # simulate 100,000 users
freq = np.array([np.mean(draws == v) for v in values])
print("simulated pmf:", np.round(freq, 3))
```

```text
pmf: [0.4 0.3 0.2 0.1]  total: 1.0
cdf: [0.4 0.7 0.9 1. ]
P(1 < X <= 3) = 0.5
simulated pmf: [0.399 0.302 0.2   0.099]
```

Next, the reply-time density. `quad` computes areas numerically, and `Q` turns uniform numbers into samples. The code continues from the first block.

```python
from scipy.integrate import quad

def f(t):                                          # density of the reply time, in hours
    return 0.4 * t if 0 <= t <= 1 else 0.4 if 1 < t <= 3 else 0.0

def F(t):                                          # its CDF, from section 5
    t = np.clip(t, 0, 3)
    return np.where(t <= 1, 0.2 * t**2, 0.4 * t - 0.2)

def Q(u):                                          # its quantile function, from section 6
    return np.where(u <= 0.2, np.sqrt(5 * u), 2.5 * u + 0.5)

total, _ = quad(f, 0, 3, points=[1])
area, _ = quad(f, 0.5, 2, points=[1])
print("total area:", round(total, 6))
print("P(0.5 <= T <= 2): area", round(area, 6), "  F(2) - F(0.5) =", round(float(F(2) - F(0.5)), 6))

samples = Q(rng.random(100_000))                   # inverse transform sampling
for x in [0.5, 1.0, 2.0]:
    print(f"t = {x}: fraction of samples <= t is {np.mean(samples <= x):.3f}, F(t) = {float(F(x)):.3f}")
print("sample median:", round(float(np.median(samples)), 3), "  Q(0.5) =", float(Q(0.5)))
```

```text
total area: 1.0
P(0.5 <= T <= 2): area 0.55   F(2) - F(0.5) = 0.55
t = 0.5: fraction of samples <= t is 0.049, F(t) = 0.050
t = 1.0: fraction of samples <= t is 0.199, F(t) = 0.200
t = 2.0: fraction of samples <= t is 0.602, F(t) = 0.600
sample median: 1.744   Q(0.5) = 1.75
```

Last, a softmax PMF over three tokens at three temperatures, sampled with its CDF (explained under [Why this matters](#why-this-matters-for-aiml)).

```python
logits = np.array([2.0, 1.0, 0.0])                 # scores from a model

def softmax(z, T=1.0):
    w = np.exp((z - z.max()) / T)                  # subtracting the max avoids overflow
    return w / w.sum()

for T in [0.5, 1.0, 2.0]:
    p = softmax(logits, T)
    cdf = np.cumsum(p)
    cdf[-1] = 1.0                                  # guard against rounding
    u = rng.random(100_000)
    picks = np.searchsorted(cdf, u)                # first index with cdf >= u
    share = np.bincount(picks, minlength=3) / len(u)
    print(f"T={T}: pmf {np.round(p, 3)}, sampled {np.round(share, 3)}")
```

```text
T=0.5: pmf [0.867 0.117 0.016], sampled [0.867 0.117 0.016]
T=1.0: pmf [0.665 0.245 0.09 ], sampled [0.663 0.246 0.092]
T=2.0: pmf [0.506 0.307 0.186], sampled [0.505 0.308 0.187]
```

## Common mistakes

- **Reading a density as a probability.** $f(2) = 0.4$ does not mean a 40% chance of exactly $2$ hours; that chance is $0$. A density above $1$ is not an error either.
- **Treating $<$ and $\le$ alike for a discrete variable.** They differ by the whole jump at the endpoint.
- **Giving the CDF only at the possible values.** $F$ is defined for every real number, with $0$ far to the left and $1$ far to the right.
- **Restarting a piecewise CDF at zero in each piece.** Add the area already collected.
- **Writing $f_Y(y) = f_X(h(y))$.** The factor $\lvert dx/dy\rvert$ is missing. Use the formula only for a monotonic $g$, and say where $Y$ lives.

## Why this matters for AI/ML

### A softmax output is a PMF

A classifier or a language model produces one score per class or token, called a **logit**. The **softmax** function turns scores $z_1, \dots, z_K$ into

$$p_i = \frac{e^{z_i}}{\sum_{j=1}^{K} e^{z_j}}.$$

Every $p_i$ is positive and they add to $1$, so this is a PMF over the labels (number them $1$ to $K$ to make them values of a random variable). For logits $(2, 1, 0)$ over the tokens "cat", "dog", "car" the PMF is about $(0.665, 0.245, 0.090)$, so the running totals are $0.665$, $0.910$ and $1$, and a uniform draw of $u = 0.8$ picks "dog".

### Temperature and sampling a token

A language model often picks the next token at random from this PMF, using the recipe of section 8: draw $u$ and take the first token whose running total reaches it. A **temperature** $T > 0$ divides the logits first. $T < 1$ moves mass to the favourite, and $T > 1$ flattens the PMF towards uniform (the third code block above).

### Models that output a density

A regression model can predict a whole density for the target, say a delivery time, instead of one number. Training then scores the model by the density at the observed value, called the **likelihood** ([estimation and MLE](../estimation-and-mle/README.md)). A confident model has a narrow, tall density, so likelihoods above $1$ are normal, and a loss equal to minus the log of the likelihood can be negative. Changing the target's units rescales the density and shifts that loss by a constant.

### Quantiles: latency and prediction intervals

Services report the p50, p95 and p99 of response times, which are $Q(0.5)$, $Q(0.95)$ and $Q(0.99)$ estimated from logs. The high ones show what the slowest requests feel like. A model that predicts quantiles can give a 90% **prediction interval** from $Q(0.05)$ to $Q(0.95)$. For the reply time that is $0.5$ to $2.875$ hours.

### Change of variables and normalizing flows

A **normalizing flow** starts with a simple random variable $Z$ and passes it through an invertible, learned function $g$. The density of $X = g(Z)$ follows from section 7:

$$\log f_X(x) = \log f_Z\big(g^{-1}(x)\big) + \log\left\lvert \frac{d}{dx} g^{-1}(x) \right\rvert.$$

With many dimensions the derivative becomes a Jacobian determinant. See [generative models](../../../deep-learning/generative-models/README.md).

### Transforming features

Taking the logarithm of a positive, long-tailed feature is a change of variables. It keeps the order of the data but reshapes the density: a feature with density $\tfrac54 x^{-2}$ on $[1, 5]$ has most of its mass near $1$, while $Y = \ln X$ has density $\tfrac54 e^{-y}$ on $[0, \ln 5]$, which falls much less steeply.

## Summary

- A random variable is a function from outcomes to numbers, and $`\{X = x\}`$ and $`\{X \le x\}`$ are events.
- Discrete variables have a PMF whose masses add to $1$. Continuous ones have a density whose area is $1$, and probabilities are areas.
- Every random variable has a CDF. It never decreases, runs from $0$ to $1$, is right-continuous, and $P(a < X \le b) = F(b) - F(a)$. Where $f$ is continuous, $F' = f$.
- The quantile function $Q(q)$ is the smallest $x$ with $F(x) \ge q$, and $Q(U)$ with uniform $U$ samples from $F$.
- For $Y = g(X)$: group values, or go through the CDF. For a strictly monotonic, differentiable $g$, $f_Y(y) = f_X(h(y)) \lvert h'(y)\rvert$.

Next, [probability distributions](../probability-distributions/README.md) introduces the named families that come up often in machine learning.

## Further reading

Chapter pointers and free links are in [resources.md](resources.md).

## Practice

- [Notebook](notebook.ipynb): every idea on this page, with simulations set against exact answers. It follows the lesson:

  | Lesson section | Notebook section |
  |---|---|
  | 1 to 3. Outcomes, PMF, CDF | 1. PMF and CDF, exact and simulated |
  | 4 to 6. Densities, CDF, quantiles | 2. Histogram to density, 3. Area and CDF, 4. A density above 1, 5. Quantiles |
  | 7. Functions of a random variable | 6. Change of variables and the forgotten Jacobian |
  | 8. Inverse transform sampling | 7. Sampling from the density, 8. Empirical CDF, 9. A mixed variable |
  | Why this matters for AI/ML | 10. Softmax, temperature and token sampling |

- [Exercises](exercises/problems.md) (with [solutions](exercises/solutions.md)): ten problems, easy to harder.
- [Assignment](assignment.md): invent and normalise a density for app session length, derive its CDF and quantile function, build a sampler, check it, and change its scale.

---

[← Previous: Probability Basics](../probability-basics/README.md) | [Next: Probability Distributions →](../probability-distributions/README.md)
