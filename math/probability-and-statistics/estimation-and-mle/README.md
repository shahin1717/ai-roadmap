# Estimation and MLE

**Course:** [Probability and Statistics](../README.md) · **Hands-on:** [notebook.ipynb](notebook.ipynb) · **Practice:** [exercises](exercises/problems.md), [assignment](assignment.md)

A voice assistant heard its wake word in $43$ of $50$ tries, so you report 86%. Why that rule and not another, and how far off could it be? This topic shows how to judge a rule that turns data into a number, gives a general method for building one (maximum likelihood), and measures how precise the answer is. The same method produces the loss functions that most models are trained with.

## Learning goals

By the end of this topic you can:

- judge an estimator by its bias, variance, mean squared error and consistency, and explain the divisor $n - 1$;
- build estimators by the method of moments;
- write a likelihood, maximise its logarithm by hand or numerically, and spot when calculus fails;
- get standard errors from the Fisher information and build confidence intervals;
- explain why squared error and cross-entropy are negative log-likelihoods.

## Prerequisites

- Expected value, variance, Jensen's inequality, the law of large numbers and the central limit theorem from [Expectation, Variance and Covariance](../expectation-variance-and-covariance/README.md).
- The named families from [Probability Distributions](../probability-distributions/README.md), and likelihood and priors from [Bayesian Probability](../bayesian-probability/README.md).
- Standard errors and confidence intervals from [Hypothesis Testing](../hypothesis-testing-and-confidence-intervals/README.md).
- [Derivatives](../../calculus-and-optimization/derivatives-and-taylor-series/README.md) and [gradient descent](../../calculus-and-optimization/gradient-descent-and-its-variants/README.md); basic NumPy for the code.

## Outline

Judging estimators: [vocabulary](#1-parameters-estimators-and-estimates), [bias and error](#2-bias-variance-and-mean-squared-error), [consistency](#3-consistency), [the divisor](#4-why-the-sample-variance-divides-by-n-minus-1). Building them: [moments](#5-the-method-of-moments), [likelihood](#6-likelihood-and-its-logarithm), [worked estimates](#7-two-worked-estimates-and-invariance), [a boundary case](#8-when-calculus-fails-the-uniform-endpoint), [computer optimisation](#9-maximum-likelihood-by-computer). Uncertainty and limits: [precision](#10-how-precise-is-a-maximum-likelihood-estimate), [intervals](#11-interval-estimates), [priors and wrong models](#12-priors-and-wrong-models).

> [!NOTE]
> **Concept ownership.** This topic teaches estimators, bias, mean squared error, consistency, the method of moments, maximum likelihood, Fisher information and interval estimation from an estimator. Later topics recap them and link back (see the [ownership map](../../../docs/design-notes.md)).

| Left for later | Where |
|---|---|
| The bias-variance trade-off for prediction models | [kNN and model evaluation](../../../machine-learning/knn-and-model-evaluation/README.md) |
| Linear regression as a model | [Linear regression](../../../machine-learning/linear-regression/README.md) |
| Mixtures and the EM algorithm | [Density estimation and GMM](../../../machine-learning/density-estimation-and-gmm/README.md) |
| Drawing samples from hard distributions | [Markov chains and sampling](../markov-chains-and-sampling/README.md) |

## Key intuition

### Notation at a glance

| You see | It means |
|---|---|
| $\theta$, $\hat\theta$ | an unknown parameter, and an estimator or estimate of it |
| $f(x; \theta)$ | the PMF or density of one observation when the parameter is $\theta$ |
| $L(\theta)$, $\ell(\theta)$ | likelihood and log-likelihood |
| $I(\theta)$ | Fisher information in one observation |

### 1. Parameters, estimators and estimates

A **model** is a family of distributions that you assume produced the data. Its **parameters** are the unknown numbers that pick one member, such as the chance $p$ that the assistant hears the wake word. The **parameter space** is the set of allowed values, here $0 \le p \le 1$.

An **estimator** is a rule that turns data into a guess for a parameter. An **estimate** is the number the rule gives for the data you got. With $X$ successes in $50$ independent tries, $\hat p = X/50$ is the estimator and $43/50 = 0.86$ is the estimate.

Before you collect the data, $X$ is random, so the estimator is a random variable. Its distribution over repeated samples is its [sampling distribution](../hypothesis-testing-and-confidence-intervals/README.md#1-samples-statistics-and-standard-error), and the standard deviation of that distribution is the **standard error** (SE). Here $\text{SE} = \sqrt{p(1-p)/50}$. Putting $0.86$ in place of the unknown $p$ estimates it as $0.049$.

**Check yourself:** (1) Is $0.86$ random? (2) You repeat the $50$ tries tomorrow and get $40$. What changed, the estimator or the estimate?

<details><summary>Answers</summary>

(1) No. It is one computed number. The rule $X/50$ is what varies from sample to sample. (2) The estimate, now $0.8$. The rule is the same.
</details>

### 2. Bias, variance and mean squared error

Since an estimator is random, judge it by how it behaves over all samples. Its **bias** is how far its average lands from the truth:

```math
\text{bias}(\hat\theta) = E[\hat\theta] - \theta.
```

An estimator with bias $0$ for every allowed $\theta$ is **unbiased**. Its [variance](../expectation-variance-and-covariance/README.md#3-variance-and-standard-deviation) says how much it jumps around its own average. The **mean squared error** (MSE) measures the distance to the truth directly, $`\text{MSE} = E[(\hat\theta - \theta)^2]`$, and it contains both.

To see how, write $b$ for the bias and split the error into a random part and a fixed part, $\hat\theta - \theta = (\hat\theta - E[\hat\theta]) + b$. Square it and take expectations. The cross term is $`2b\,E[\hat\theta - E[\hat\theta]] = 0`$, so

```math
\text{MSE} = \mathrm{Var}(\hat\theta) + \text{bias}^2.
```

*Example.* With $X \sim \text{Binomial}(10, p)$, compare $X/10$ with $(X+1)/12$, which adds one imaginary success and one failure. The first is unbiased with variance $p(1-p)/10$. The second has bias $(1-2p)/12$ and variance $10p(1-p)/144$.

| True $p$ | MSE of $X/10$ | Bias, variance, MSE of $(X+1)/12$ |
|---|---|---|
| 0.5 | 0.0250 | 0, 0.0174, 0.0174 |
| 0.95 | 0.0048 | -0.075, 0.0033, 0.0089 |

Near $p = 0.5$ the biased rule wins, and near $0$ or $1$ it loses. An unbiased estimator is not automatically the better one.

![Two panels of mean squared error against the true p. At n = 10 the curve for (X + 1)/(n + 2) is lower in the middle and higher near both ends. At n = 100 the two curves almost coincide.](assets/mse-two-estimators.png)
*Which rule is better depends on the unknown p, and the gap closes as n grows.*

**Check yourself:** (1) An estimator has bias $2$ and standard deviation $3$. What is its MSE? (2) A broken scale always reads $70$ kg. What are its variance and bias for a person of weight $w$?

<details><summary>Answers</summary>

(1) $3^2 + 2^2 = 13$. (2) Variance $0$, bias $70 - w$. Low variance alone says nothing about accuracy.
</details>

### 3. Consistency

Bias describes one sample size. You may also ask what happens as data pile up. An estimator $\hat\theta_n$, computed from $n$ observations, is **consistent** if for every $\varepsilon \gt 0$

```math
P\big(\lvert \hat\theta_n - \theta \rvert \gt \varepsilon\big) \to 0 \quad \text{as } n \to \infty.
```

A handy sufficient condition is that the MSE goes to $0$, because [Chebyshev's argument](../expectation-variance-and-covariance/README.md#9-the-sample-mean-lln-and-clt) applied to the squared error bounds that probability by $\text{MSE}/\varepsilon^2$. So a sample mean is consistent when the variance is finite, which restates the law of large numbers.

Unbiased and consistent are different properties, and neither implies the other. $(X+1)/(n+2)$ is biased for every finite $n$, yet consistent, since bias and variance both vanish. "Use the first observation and ignore the rest" is unbiased for the mean, but its spread never shrinks, so it is not consistent.

**Check yourself:** (1) Is $\bar x + 1/n$ consistent for the mean, if the variance is finite? (2) Is the average of the first $100$ observations consistent?

<details><summary>Answers</summary>

(1) Yes. The bias $1/n$ and the variance $\sigma^2/n$ both go to $0$. (2) No. Its variance stays at $\sigma^2/100$ however much data arrives.
</details>

### 4. Why the sample variance divides by n minus 1

Let $X_1, \dots, X_n$ be independent draws from one distribution (iid) with mean $\mu$ and variance $\sigma^2$. If you knew $\mu$, the average of $(X_i - \mu)^2$ would be an unbiased estimate of $\sigma^2$. You do not know it, so you measure deviations from the sample mean $\bar X$ instead.

That makes them too small. The number $c$ that minimises $\sum (x_i - c)^2$ is $c = \bar x$ (set the derivative $-2\sum (x_i - c)$ to zero). So the sum of squares around $\bar x$ is never larger than the one around $\mu$.

To find out how much smaller, write each deviation as $X_i - \bar X = (X_i - \mu) - (\bar X - \mu)$. Square and add over $i$:

```math
\sum (X_i - \bar X)^2 = \sum (X_i - \mu)^2 - 2(\bar X - \mu)\sum (X_i - \mu) + n(\bar X - \mu)^2.
```

The middle sum is $\sum (X_i - \mu) = n(\bar X - \mu)$, so the last two terms combine:

```math
\sum (X_i - \bar X)^2 = \sum (X_i - \mu)^2 - n(\bar X - \mu)^2.
```

Now take expectations. Each $(X_i - \mu)^2$ has mean $\sigma^2$, and $E[(\bar X - \mu)^2]$ is the variance of the sample mean, $\sigma^2/n$. Therefore

```math
E\Big[\sum (X_i - \bar X)^2\Big] = n\sigma^2 - n \cdot \frac{\sigma^2}{n} = (n-1)\,\sigma^2.
```

Dividing by $n - 1$ gives an unbiased estimator of $\sigma^2$, the **sample variance** $s^2$. Dividing by $n$ comes out low by the factor $(n-1)/n$. Another way to see it: the deviations from $\bar x$ add to zero, so only $n - 1$ of them are free (the **degrees of freedom**).

*A case you can list.* Each draw is $0$ or $2$ with probability $1/2$, so $\mu = 1$ and $\sigma^2 = 1$. With $n = 2$ the four equally likely samples $(0,0), (0,2), (2,0), (2,2)$ have sums of squares $0, 2, 2, 0$. Their average is $1 = (n-1)\sigma^2$.

The unbiased divisor need not give the smallest error. For **normal** data, $\sum (X_i - \bar X)^2/\sigma^2$ has a [chi-square distribution](../hypothesis-testing-and-confidence-intervals/README.md#4-testing-one-mean-z-and-t) with $n - 1$ degrees of freedom (stated without proof), with mean $n - 1$ and variance $2(n-1)$. For $n = 5$, section 2's split then gives an MSE of $`0.500\,\sigma^4`$ for the divisor $n - 1 = 4$, $`0.360\,\sigma^4`$ for $n = 5$ (bias $`-0.20\,\sigma^2`$) and $`0.333\,\sigma^4`$ for $n + 1 = 6$ (bias $`-0.33\,\sigma^2`$).

Taking the square root brings a new bias: $s$ is not unbiased for $\sigma$. The square root is concave, so [Jensen's inequality](../expectation-variance-and-covariance/README.md#2-functions-of-a-variable-and-linearity) gives $E[s] \le \sqrt{E[s^2]} = \sigma$. In the listed case $E[s] = \sqrt{2}/2 \approx 0.71$. For $5$ normal values $`E[s] \approx 0.94\,\sigma`$.

**Check yourself:** (1) With $n = 10$, by what factor does the divide-by-$`n`$ variance come out low on average? (2) Why is no correction needed if $\mu$ is known?

<details><summary>Answers</summary>

(1) $9/10$. (2) Deviations are then measured from the true centre, not one fitted to the same data, so their average square has mean $\sigma^2$.
</details>

### 5. The method of moments

The first recipe for an estimator is to make the model agree with the data on averages. With $k$ unknown parameters, set the first $k$ model moments $E[X^j]$ equal to the sample moments $`\frac1n \sum x_i^j`$ and solve. For two parameters this is the same as matching the mean and the divide-by-$`n`$ variance.

*Example.* Ten support chats lasted $3.1, 5.4, 2.2, 8.9, 4.0, 6.3, 1.8, 12.5, 4.6, 5.2$ minutes. Model them as [gamma](../probability-distributions/README.md#6-gamma-and-beta) with shape $\alpha$ and rate $\lambda$, which has mean $\alpha/\lambda$ and variance $\alpha/\lambda^2$. The data give mean $m = 5.4$ and variance $v = 9.46$. Dividing the mean equation by the variance equation gives $\lambda = m/v$, and then $\alpha = m\lambda$:

```math
\tilde\lambda = \frac{5.4}{9.46} = 0.571, \qquad \tilde\alpha = \frac{5.4^2}{9.46} = 3.08.
```

The tilde marks a moment estimate. The method is quick and usually consistent, but often more variable than maximum likelihood, and section 8 shows it giving an impossible answer.

**Check yourself:** (1) Counts are Poisson with parameter $\lambda$. What is the moment estimator? (2) Exponential waits average $5$ seconds. Estimate the rate.

<details><summary>Answers</summary>

(1) The mean is $\lambda$, so $\tilde\lambda = \bar x$. (2) The mean is $1/\lambda$, so $\tilde\lambda = 0.2$ per second.
</details>

### 6. Likelihood and its logarithm

The second recipe asks which parameter value makes the observed data least surprising. For independent observations the **likelihood** is

```math
L(\theta) = \prod_{i=1}^{n} f(x_i; \theta),
```

read as a function of $\theta$ with the data held fixed. ([Bayesian probability](../bayesian-probability/README.md#4-updating-beliefs-about-an-unknown-number) wrote it $p(D \mid \theta)$.) It is not a probability distribution over $\theta$, and it need not add or integrate to $1$. The **maximum likelihood estimator** (MLE) $\hat\theta$ is the value in the parameter space where $L$ is largest.

Work with the **log-likelihood** $\ell(\theta) = \ln L(\theta) = \sum \ln f(x_i; \theta)$. The logarithm is increasing, so the maximum stays in the same place. A product becomes a sum that is easy to differentiate, and a computer does not [underflow to zero](../probability-basics/README.md#multiply-many-probabilities-and-you-need-logs).

For a smooth $\ell$, the usual route is to set the derivative $\ell'(\theta)$, called the **score**, to zero. Then [check that you found a maximum](../../calculus-and-optimization/derivatives-and-taylor-series/README.md#6-critical-points-derivative-tests-and-curvature) ($`\ell'' \lt 0`$) and look at the ends of the parameter space.

*Example: the wake word.* With $s$ successes in $n$ tries,

```math
\ell(p) = s\ln p + (n-s)\ln(1-p), \qquad \ell'(p) = \frac{s}{p} - \frac{n-s}{1-p}.
```

The score is zero at $\hat p = s/n = 0.86$, and $`\ell''(p) = -s/p^2 - (n-s)/(1-p)^2 \lt 0`$, so this is the maximum. Numerically, $\ell(0.5) = -34.7$, $\ell(0.86) = -20.2$ and $\ell(0.9) = -20.6$. (If $s = 0$ or $s = n$ there is no interior zero, and the maximum sits at the endpoint, still $s/n$.)

**Check yourself:** (1) Does dropping the factor $`\binom{50}{43}`$ change $\hat p$? (2) Is $\hat p$ the most probable value of $p$?

<details><summary>Answers</summary>

(1) No. It adds a constant to $\ell$, which moves the curve up and leaves the maximiser alone. (2) The likelihood cannot say. It gives no probabilities to values of $p$. It is the value under which the data are most probable.
</details>

### 7. Two worked estimates, and invariance

**Exponential waits.** Support requests arrived after gaps of $2, 7, 1, 4, 6$ minutes. With density $\lambda e^{-\lambda x}$,

```math
\ell(\lambda) = n\ln\lambda - \lambda\sum x_i, \qquad \ell'(\lambda) = \frac{n}{\lambda} - \sum x_i, \qquad \ell''(\lambda) = -\frac{n}{\lambda^2} \lt 0.
```

So $`\hat\lambda = n/\sum x_i = 1/\bar x = 5/20 = 0.25`$ per minute. MLEs can be biased: here $E[\hat\lambda] = n\lambda/(n-1)$ for $n \ge 2$, which is 25% too high on average when $n = 5$.

**Normal data.** Call the unknown variance $v = \sigma^2$. Then

```math
\ell(\mu, v) = -\frac{n}{2}\ln(2\pi v) - \frac{1}{2v}\sum (x_i - \mu)^2.
```

For any $v$, the best $\mu$ makes the sum of squares smallest, so $\hat\mu = \bar x$. Put that in and write $S = \sum (x_i - \bar x)^2$, assumed positive. The derivative in $v$ is $(S - nv)/(2v^2)$: positive below $S/n$ and negative above it. So $\hat v = S/n$, the divide-by-$`n`$ variance, biased low as section 4 showed.

**Invariance.** If $\hat\theta$ is the MLE of $\theta$, then $g(\hat\theta)$ is the MLE of $g(\theta)$, because renaming the parameter does not move the top of the likelihood. For the requests, the MLE of the mean gap is $1/0.25 = 4$ minutes, and of $P(\text{gap} \gt 10) = e^{-10\lambda}$ it is $e^{-2.5} = 0.082$. Unbiasedness does not carry over like this, as $s^2$ and $s$ showed.

**Check yourself:** (1) Counts $3, 0, 2, 4, 1$ are Poisson. Find the MLE of $\lambda$. (2) What is the MLE of a normal standard deviation?

<details><summary>Answers</summary>

(1) $\ell(\lambda) = \sum x_i \ln\lambda - n\lambda + \text{constant}$, so $\hat\lambda = \bar x = 2$. (2) $\sqrt{S/n}$, by invariance.
</details>

### 8. When calculus fails: the uniform endpoint

A client waits a random delay before retrying, uniform on $[0, \theta]$ with $\theta$ unknown. You see $1.2, 0.4, 3.1, 2.2, 0.7$ seconds. Each density is $1/\theta$ if the value fits under $\theta$ and $0$ otherwise, so

```math
L(\theta) = \begin{cases} \theta^{-5} & \text{if } \theta \ge 3.1, \\ 0 & \text{if } \theta \lt 3.1. \end{cases}
```

For $\theta \gt 3.1$ the derivative of $\ell = -5\ln\theta$ is $-5/\theta$, never zero. The maximum is at the jump: $\hat\theta = 3.1$, the largest observation. The moment estimate is $2\bar x = 3.04$, which claims that the delay of $3.1$ s was impossible.

The MLE is biased low, since no observation can exceed $\theta$: $E[\hat\theta] = n\theta/(n+1)$. For $n = 10$ and $\theta = 1$ the exact MSEs are $0.0152$ for the maximum, $0.0333$ for $2\bar x$ and $0.0083$ for the bias-corrected $(n+1)/n$ times the maximum.

![Left: the likelihood is zero below 3.1, jumps to its peak there and then falls. Right: over many samples the largest value piles up just below the true endpoint, while twice the mean spreads in a bell around it.](assets/uniform-endpoint.png)
*The sampling distribution of this MLE is one-sided and nothing like a bell.*

**Check yourself:** (1) A sixth delay of $2.9$ s arrives. What is $\hat\theta$? (2) A sixth delay of $4.0$ s?

<details><summary>Answers</summary>

(1) Still $3.1$. (2) $4.0$.
</details>

### 9. Maximum likelihood by computer

Often the score equation has no formula solution. The gamma shape is an example, because its likelihood contains $\ln\Gamma(\alpha)$. So minimise the **negative log-likelihood** (NLL), $-\ell(\theta)$, numerically.

[Gradient descent](../../calculus-and-optimization/gradient-descent-and-its-variants/README.md#1-gradient-descent-walk-downhill) does this by repeating $`\theta \leftarrow \theta - \eta\,g`$, where $g$ is the gradient of the average NLL and $\eta$ is the step size. Watch it on the exponential, where you know the answer. Set $u = \ln\lambda$ so that any real $u$ gives a positive rate. The average NLL is $-u + e^u \bar x$ and its derivative is $-1 + e^u \bar x$. With $\bar x = 4$, $\eta = 0.2$ and a start at $u = 0$, the derivative is $3$, so $u$ moves to $-0.6$. There it is $1.195$, which gives $u = -0.839$. One more step reaches $-0.985$.

It settles at $u = -1.386$, which is $\lambda = 0.25$. Libraries use faster methods on the same objective. For the chats, a numerical minimiser gives $\hat\alpha = 3.37$ and $\hat\lambda = 0.624$, with NLL $23.91$ against $23.94$ at the moment estimates.

Practical habits: optimise logarithms of positive parameters (invariance makes this harmless), start from the moment estimates, check that the optimiser reports success, and try several starts if the likelihood may have more than one peak.

**Check yourself:** (1) Why minimise $-\ell$ and not $`L`$? (2) With $\bar x = 4$, what is the derivative at $u = \ln 0.25$?

<details><summary>Answers</summary>

(1) Optimisers minimise by convention, and $L$ itself underflows for large $n$. (2) $-1 + 0.25 \times 4 = 0$.
</details>

### 10. How precise is a maximum likelihood estimate?

A sharply peaked log-likelihood means that nearby parameter values explain the data much worse. A flat one means they explain it almost as well. So precision is **curvature** at the peak.

![Two log-likelihood curves with the same peak at 0.25. The curve for n = 50 is much narrower than the curve for n = 5.](assets/loglik-curvature.png)
*Ten times the data gives a far sharper peak. Section 11 uses the dotted line.*

The **Fisher information** in one observation is the expected curvature,

```math
I(\theta) = E\left[-\frac{d^2}{d\theta^2}\ln f(X; \theta)\right],
```

and in smooth models it also equals the variance of the score. Independent observations add, giving $nI(\theta)$. You can check that $I(p) = 1/(p(1-p))$ for a Bernoulli, $I(\lambda) = 1/\lambda^2$ for an exponential and $I(\mu) = 1/\sigma^2$ for a normal mean with known $\sigma$.

**Approximate normality.** Suppose the data are iid from the model at a true value $\theta$, different parameter values give different distributions, $\ln f$ is smooth in $\theta$ (with some technical bounds), the set of possible $x$ does not depend on $\theta$, $\theta$ is inside the parameter space and not on its edge, and $I(\theta) \gt 0$. Then for large $n$,

```math
\hat\theta \approx N\left(\theta,\ \frac{1}{n\,I(\theta)}\right), \qquad \widehat{\text{SE}} = \frac{1}{\sqrt{n\,I(\hat\theta)}}.
```

For the requests, $\widehat{\text{SE}} = \hat\lambda/\sqrt{n} = 0.25/\sqrt5 = 0.112$. For the wake word it is $\sqrt{0.86 \times 0.14/50} = 0.049$, as in section 1. The uniform of section 8 breaks the conditions: its possible values depend on $\theta$.

**Several parameters.** Collect the second derivatives of the NLL at the MLE in a matrix (the [Hessian](../../calculus-and-optimization/multivariable-calculus/README.md#5-the-hessian-approximations-and-critical-points)). Its inverse approximates the covariance matrix of the estimators, so the standard errors are the square roots of the diagonal of the inverse.

**A limit on precision.** Under the same kind of smoothness conditions, every **unbiased** estimator $T$ satisfies $\mathrm{Var}(T) \ge 1/(n I(\theta))$. This is the **Cramér-Rao bound** (stated without proof). For large $n$ the MLE approximately reaches it.

**Check yourself:** (1) How much more data halves the standard error? (2) At which $p$ does one Bernoulli trial carry the least information?

<details><summary>Answers</summary>

(1) Four times as much. (2) At $p = 0.5$, where $1/(p(1-p))$ equals $4$, its minimum.
</details>

### 11. Interval estimates

A **confidence interval** is computed from data by a procedure that captures the true value in a stated share of repeated samples. [Hypothesis testing](../hypothesis-testing-and-confidence-intervals/README.md#6-confidence-intervals) explains that reading of "95%". Here are three general ways to build one.

**A pivot** is a quantity made from the data and the parameter whose distribution is the same whatever the parameter. A sum of $n$ independent exponential waits is [gamma](../expectation-variance-and-covariance/README.md#5-moment-generating-functions) with shape $n$ and rate $\lambda$, so $\lambda\sum X_i$ is gamma with shape $n$ and rate $1$. For $n = 5$ it lies between $1.62$ and $10.24$ with probability $0.95$. Divide by the observed sum, $20$, and you get $0.081 \le \lambda \le 0.512$. This is exact for any $n$.

**The Wald interval** uses approximate normality: $`\hat\theta \pm z\,\widehat{\text{SE}}`$, with $z = 1.96$ for 95%. It gives $0.25 \pm 1.96 \times 0.112$, or $0.031$ to $0.469$. A **one-sided** bound puts all the error on one side: the 95% lower bound is $`\hat\lambda - 1.645\,\widehat{\text{SE}} = 0.066`$.

**The likelihood-ratio interval** keeps every $\theta$ with $\ell(\hat\theta) - \ell(\theta) \le 1.92$, half of the 95% point of a chi-square with $1$ degree of freedom. This large-sample rule gives $0.090$ to $0.537$. It follows the lopsided shape of the curve and stays inside the parameter space.

Large-sample intervals can mislead at small $n$. Here the Wald interval contains $\lambda$ in 95.6% of samples, but it lies wholly below the truth in 4.3% and wholly above it in only 0.04%, far from an even split. For a proportion, prefer the Wilson interval from the hypothesis testing topic.

**Check yourself:** (1) Is $\bar X - \mu$ a pivot for normal data with known $\sigma$? (2) Which of the three intervals can contain negative rates?

<details><summary>Answers</summary>

(1) Yes. It is $N(0, \sigma^2/n)$ for every $\mu$. (2) Only Wald.
</details>

### 12. Priors and wrong models

**MLE and MAP.** The [MAP estimate](../bayesian-probability/README.md#6-using-a-posterior) maximises $\ell(\theta) + \ln p(\theta)$, the log-likelihood plus the log prior. With a flat prior it equals the MLE. With a $\text{Beta}(2, 2)$ prior, the wake-word MAP is $44/52 = 0.846$ instead of $0.86$. As data grow, $\ell$ outweighs a fixed prior that gives the truth a positive density.

**Wrong models.** Suppose the data come from a density $g$ outside your family. By the law of large numbers, the average log-likelihood settles at $E[\ln f(X; \theta)]$, with $X$ drawn from $g$. Maximising that is the same as minimising the **Kullback-Leibler (KL) divergence**

```math
\mathrm{KL}(g \,\Vert\, f_\theta) = E\big[\ln g(X) - \ln f(X; \theta)\big],
```

a measure of mismatch that is never negative and is zero only when the distributions agree. So under regularity conditions the MLE heads for the closest member of the family. The closest member can still fit badly: fit a normal to exponential waits with mean $4$ and it tends to $\mu = 4$, $\sigma = 4$, a model that gives a negative wait probability $0.16$.

**Check yourself:** (1) Can more data repair a wrong family? (2) When is the smallest KL divergence zero?

<details><summary>Answers</summary>

(1) No. It only pins down the closest wrong member more precisely. (2) When the true distribution is in the family.
</details>

## The same ideas in Python

The blocks share one session. First, three divisors for the variance of $5$ normal values with $\sigma^2 = 1$.

```python
import numpy as np
from scipy import optimize, special, stats

rng = np.random.default_rng(0)
x = rng.standard_normal((200_000, 5))
ss = ((x - x.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
for d in [4, 5, 6]:
    est = ss / d
    print(d, "bias", round(float(est.mean() - 1), 3), " MSE", round(float(np.mean((est - 1) ** 2)), 3))
```

```text
4 bias 0.002  MSE 0.505
5 bias -0.198  MSE 0.363
6 bias -0.332  MSE 0.335
```

Numerical maximum likelihood for the gamma model, checked against `scipy`'s own fit. The standard errors use section 10: for this model the matrix of second derivatives of the NLL has a formula, with `polygamma(1, a)` the second derivative of $\ln\Gamma$.

```python
chats = np.array([3.1, 5.4, 2.2, 8.9, 4.0, 6.3, 1.8, 12.5, 4.6, 5.2])

def nll(log_params):
    a, rate = np.exp(log_params)
    return -stats.gamma.logpdf(chats, a=a, scale=1 / rate).sum()

mom = np.array([chats.mean() ** 2, chats.mean()]) / chats.var()
fit = optimize.minimize(nll, np.log(mom), method="BFGS")
est = np.exp(fit.x)
print("shape, rate:", np.round(est, 3), fit.success)
a, _, scale = stats.gamma.fit(chats, floc=0)
print("scipy fit:  ", np.round([a, 1 / scale], 3))
al, rt = est
J = len(chats) * np.array([[special.polygamma(1, al), -1 / rt], [-1 / rt, al / rt**2]])
print("SE:         ", np.round(np.sqrt(np.diag(np.linalg.inv(J))), 2))
```

```text
shape, rate: [3.37  0.624] True
scipy fit:   [3.37  0.624]
SE:          [1.44 0.29]
```

With ten values the shape is known only roughly. Last, how often each 95% interval for an exponential rate contains the truth when $n = 5$.

```python
n, lam = 5, 0.25
sums = rng.exponential(1 / lam, size=(100_000, n)).sum(axis=1)
hat = n / sums
half = 1.96 * hat / np.sqrt(n)
lo, hi = stats.gamma.ppf([0.025, 0.975], n)
print("Wald: ", round(float(np.mean(np.abs(hat - lam) <= half)), 3))
print("pivot:", round(float(np.mean((lo / sums <= lam) & (lam <= hi / sums))), 3))
```

```text
Wald:  0.957
pivot: 0.95
```

## Common mistakes

- **Calling $L(\theta)$ the probability of $\theta$,** or the MLE "the most probable parameter". Both need a prior.
- **Assuming an MLE is unbiased.** The normal variance, the exponential rate and the uniform endpoint are not.
- **Setting the derivative to zero and stopping.** Check the sign of the curvature, the edges and jumps in the likelihood.
- **Mixing up rate and scale.** `scipy` takes `scale=1/rate`, and `stats.gamma.fit` needs `floc=0` to fix the shift at zero.
- **Trusting $1/\sqrt{nI}$ with little data, on the edge of the parameter space or for a wrong model.**
- **Comparing log-likelihoods across different data,** or the same data in different units.

## Why this matters for AI/ML

### Least squares is maximum likelihood with Gaussian noise

Suppose $y_i = w^T a_i + \varepsilon_i$, where the $a_i$ are fixed inputs and the noise terms are independent $N(0, \sigma^2)$. The negative log-likelihood is

```math
-\ell(w, \sigma^2) = \frac{n}{2}\ln(2\pi\sigma^2) + \frac{1}{2\sigma^2}\sum (y_i - w^T a_i)^2.
```

Only the sum depends on $w$, so for any $\sigma$ the MLE of the weights is the [least-squares solution](../../linear-algebra/projections-and-least-squares/README.md#3-least-squares-and-fitting-models). For the line fitted there to $(0,1), (1,3), (2,4)$, the weights are $7/6$ and $3/2$, the squared residuals add to $1/6$, and the MLE of $\sigma^2$ is $(1/6)/3 = 0.056$. [Linear regression](../../../machine-learning/linear-regression/README.md) covers that model in full.

A different noise model gives a different loss. **Laplace** noise has density $e^{-\lvert \varepsilon\rvert/b}/(2b)$, and its NLL leads to the sum of **absolute** errors, which large outliers pull less. For a constant prediction of $10, 11, 12, 13, 54$, squared error picks the mean $20$ and absolute error the median $12$.

### Cross-entropy is a negative log-likelihood

A classifier outputs $p_i = P(\text{spam})$ and the label $y_i$ is $1$ or $0$. Treating each label as Bernoulli, the NLL is $`-\sum [y_i \ln p_i + (1 - y_i)\ln(1 - p_i)]`$, known in ML as **cross-entropy loss** (or log loss).

For three emails with labels spam, not spam, spam and predictions $0.9, 0.2, 0.6$, the terms are $-\ln 0.9 = 0.105$, $-\ln 0.8 = 0.223$ and $-\ln 0.6 = 0.511$, with average $0.280$. With many classes the model is categorical and the loss is $-\ln$ of the probability given to the true class (see [softmax](../random-variables/README.md#a-softmax-output-is-a-pmf)). [Logistic regression](../../../machine-learning/logistic-regression-and-naive-bayes/README.md) minimises this loss by gradient descent. Language models are usually pretrained the same way, one next token at a time, and their **perplexity** is $e$ raised to the average NLL per token.

### Small data and zero counts

If a word never appears in $40$ spam emails, its MLE probability is $0$. A later spam containing it then has likelihood $0$ and infinite log loss. Pure maximum likelihood has fitted the sample too closely. Adding pseudo-counts, as in the [spam score](../bayesian-probability/README.md#a-two-word-spam-score), is a MAP or posterior-mean fix, and weight penalties are MAP under a [prior on the weights](../bayesian-probability/README.md#l2-regularisation-is-a-gaussian-prior).

## Summary

- An estimator is a random rule and an estimate is its value on your data.
- $\text{MSE} = \text{variance} + \text{bias}^2$. Consistency is about large $n$ and unbiasedness about the average at one $n$.
- Dividing by $n - 1$ makes the variance unbiased. It does not minimise MSE, and $s$ stays biased.
- The method of moments matches averages. Maximum likelihood maximises $\ell(\theta)$, by calculus, by inspecting the boundary or numerically.
- In regular models with large $n$, the MLE is about $N(\theta, 1/(nI(\theta)))$.
- Least squares and cross-entropy are negative log-likelihoods.

Next, [Markov chains and sampling](../markov-chains-and-sampling/README.md) deals with dependent sequences and with drawing from distributions that have no simple recipe.

## Further reading

Chapter pointers and free links are in [resources.md](resources.md).

## Practice

- [Notebook](notebook.ipynb): each idea checked by simulation against exact values.

  | Lesson section | Notebook section |
  |---|---|
  | 1 to 4. Judging estimators | 1. Two sampling distributions, 2. Divisors, 3. Consistency |
  | 5 to 9. Building estimators | 4. Log-likelihood curve, 5. Uniform endpoint, 6. Moments against MLE, 7. Numerical fit |
  | 10 to 12. Uncertainty and limits | 8. Curvature and SE, 9. Wald coverage, 10. Wrong model |
  | Why this matters for AI/ML | 11. Least squares, 12. Cross-entropy |

- [Exercises](exercises/problems.md) (with [solutions](exercises/solutions.md)): eleven problems, easy to harder.
- [Assignment](assignment.md): model invented nozzle failure times two ways and recommend a replacement plan.

---

[← Previous: Hypothesis Testing and Confidence Intervals](../hypothesis-testing-and-confidence-intervals/README.md) | [Next: Markov Chains and Sampling →](../markov-chains-and-sampling/README.md)
