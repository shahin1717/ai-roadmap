# Hypothesis Testing and Confidence Intervals

**Course:** [Probability and Statistics](../README.md) · **Hands-on:** [notebook.ipynb](notebook.ipynb) · **Practice:** [exercises](exercises/problems.md), [assignment](assignment.md)

Your new model scores two points higher than the old one on the test set. A redesigned signup page converts a little better this week. Is that a real improvement, or would a different handful of examples have told the opposite story? This topic gives you tools to answer: how much a number computed from data wobbles, how surprising a result would be if nothing had changed, and which range of values the data supports.

## Learning goals

By the end of this topic you can:

- explain what a sampling distribution and a standard error are, and compute a standard error for a mean or a proportion;
- state hypotheses, compute a p-value, and say correctly what it does and does not mean;
- describe type I and type II errors and power, and estimate how much data a test needs;
- choose and run a z, t, proportion, chi-square or ANOVA test, and check its assumptions;
- build and interpret confidence intervals for means and proportions;
- correct for multiple comparisons, and use permutation tests and the bootstrap.

## Prerequisites

- Independence from [Probability Basics](../probability-basics/README.md), CDFs and quantiles from [Random Variables](../random-variables/README.md), and the binomial and normal distributions from [Probability Distributions](../probability-distributions/README.md).
- The variance of a sample mean, the law of large numbers and the central limit theorem from [Expectation, Variance and Covariance](../expectation-variance-and-covariance/README.md).
- Credible intervals from [Bayesian Probability](../bayesian-probability/README.md), for one comparison in section 6.
- Basic NumPy from [Python Basics](../../../getting-started/python-basics/README.md), for the code.

## Outline

The foundations come first: [standard error](#1-samples-statistics-and-standard-error), [how a test works](#2-the-logic-of-a-test) and [errors and power](#3-two-kinds-of-error-and-power). Then come the standard tools: [one mean](#4-testing-one-mean-z-and-t), [two groups](#5-comparing-two-groups), [confidence intervals](#6-confidence-intervals), [counts](#7-chi-square-tests-for-counts) and [several means](#8-one-way-anova). The last two sections cover [traps](#9-many-tests-and-effects-that-matter) and [simulation](#10-testing-by-simulation).

> [!NOTE]
> **Concept ownership.** This topic teaches standard errors, sampling distributions, hypothesis tests, p-values, power, confidence intervals, the t, chi-square and F distributions as used in tests, ANOVA, multiple testing, permutation tests and the bootstrap. Later topics recap them and link back (see the [ownership map](../../../docs/design-notes.md)).

**What this topic leaves for later.**

| Question | Where it is answered |
|---|---|
| What makes one estimator better than another (bias, maximum likelihood, interval estimation in general)? | [Estimation and MLE](../estimation-and-mle/README.md) |
| How should a model be evaluated (data splits, cross-validation, metrics)? | [KNN and model evaluation](../../../machine-learning/knn-and-model-evaluation/README.md) |

## Key intuition

### Notation at a glance

| You see | It means |
|---|---|
| $\mu$, $\sigma$, $p$ | the unknown mean, standard deviation and proportion of the population |
| $\bar{x}$, $s$, $\hat{p}$ | the same quantities computed from your sample |
| SE | standard error: the standard deviation of a statistic over repeated samples |
| $H_0$, $H_1$ | the null and alternative hypotheses |
| $\alpha$, $\beta$ | the chances of a false positive and of a false negative |
| $z_{\alpha/2}$ | the point with area $\alpha/2$ to its right under the standard normal curve ($1.96$ when $`\alpha = 0.05`$) |

### 1. Samples, statistics, and standard error

The **population** is everything you want to know about, such as every delivery a courier will ever make. A **sample** is the part you observed. A fixed number describing the population, such as the true mean delivery time $\mu$, is a **parameter**. A number computed from the sample, such as the sample mean $\bar{x}$, is a **statistic**.

Another sample would give another $\bar{x}$. So a statistic is a random variable, and its distribution over all the samples you might have drawn is its **sampling distribution**. The standard deviation of that distribution is the **standard error** (SE). It tells you how far the statistic typically lands from its long-run average.

For the mean of $n$ independent observations from a population with standard deviation $\sigma$, the [variance of a sample mean](../expectation-variance-and-covariance/README.md) gives $\text{SE} = \sigma/\sqrt{n}$. By the central limit theorem, the sampling distribution of the mean is also close to normal when $n$ is large, even if the data are not.

![Three panels: a skewed population, then histograms of sample means for n equal to 5 and 40, each with a normal curve. The histogram for 40 is narrower and matches its curve closely.](assets/sampling-distribution.png)
*Means of larger samples spread less and look more normal.*

You rarely know $\sigma$, so you estimate it with the **sample standard deviation**. Take the divisor $n-1$ as given here; [estimation](../estimation-and-mle/README.md) explains it.

```math
s = \sqrt{\frac{1}{n-1}\sum_{i=1}^{n}(x_i - \bar{x})^2}, \qquad \widehat{\text{SE}} = \frac{s}{\sqrt{n}}.
```

For a proportion such as the fraction of emails that are spam, the standard error is $\sqrt{p(1-p)/n}$.

*Example.* Nine delivery times in minutes are $31, 28, 35, 30, 36, 34, 38, 29, 36$. The mean is $\bar{x} = 297/9 = 33$. The squared deviations from $33$ add to $102$, so $s = \sqrt{102/8} = 3.57$ and the estimated SE is $3.57/\sqrt{9} = 1.19$ minutes.

**Check yourself**
1. You collect four times as much data. What happens to the standard error of the mean?
2. About 10% of emails are spam. What is the SE of the spam fraction in a sample of $`400`$?

<details><summary>Answers</summary>

1. It halves, because $\sqrt{4n} = 2\sqrt{n}$.
2. $\sqrt{0.1 \times 0.9 / 400} = 0.015$, or $1.5$ percentage points.
</details>

### 2. The logic of a test

Twenty raters each read two summaries of an article, one from an old system and one from a new one, in random order. $15$ of them prefer the new one. Could that easily happen if raters had no preference at all?

A **hypothesis test** answers in four steps.

1. State the **null hypothesis** $H_0$, the "nothing going on" claim: each rater picks the new summary with probability $p = 0.5$.
2. State the **alternative hypothesis** $H_1$, what you suspect instead: $p \ne 0.5$.
3. Choose a **test statistic**, a number that measures the evidence: here $X$, the count who prefer the new one. Under $H_0$ and with independent raters, $X \sim \text{Binomial}(20, 0.5)$.
4. Ask how unusual your value is in that distribution.

The answer to step 4 is the **p-value**: the probability, computed assuming $H_0$ is true, of a result at least as extreme as the one observed. "Extreme" means far from what $H_0$ predicts, in the direction(s) named by $H_1$.

Count the outcomes with $15$ or more. There are $15504 + 4845 + 1140 + 190 + 20 + 1 = 21700$ of them out of $2^{20} = 1048576$, so $P(X \ge 15) = 0.0207$. Our $H_1$ also allows a preference for the old summary, so results of $5$ or fewer are just as extreme. By symmetry they add another $0.0207$, giving a p-value of $0.0414$.

![Bar chart of the binomial distribution with 20 trials and probability one half. The bars at 15 and above and at 5 and below are highlighted.](assets/binomial-pvalue.png)
*The p-value is the highlighted probability, computed as if the null were true.*

Before looking at the data you also pick a **significance level** $\alpha$, often $0.05$. If the p-value is at most $\alpha$, you **reject** $H_0$ and call the result statistically significant. Otherwise you **fail to reject** it. Here $0.0414 \le 0.05$, so we reject: these raters give evidence of a preference. With $12$ of $20$ the p-value would be $0.50$. You would fail to reject, although the raters might still have a preference that this study is too small to see.

A **two-sided** test ($`p \ne 0.5`$) counts both tails. A **one-sided** test ($`p > 0.5`$) counts one, so here its p-value is $0.0207$. Use one-sided only if, before seeing data, you decided that a result in the other direction would be treated the same as no effect. Picking the side after looking doubles your real false positive rate.

> [!IMPORTANT]
> A p-value of $0.04$ does **not** mean there is a 4% probability that $H_0$ is true. The calculation assumes $H_0$ from the start, so it cannot tell you how probable $H_0$ is.

**Check yourself**
1. Suppose $14$ of $20$ had preferred the new summary. Is the two-sided p-value below $`0.05`$? (There are $38760$ outcomes with exactly $14$.)
2. You test $p > 0.5$ and see only $3$ of $20$. What do you conclude?

<details><summary>Answers</summary>

1. No. $P(X \ge 14) = (38760 + 21700)/1048576 = 0.0577$, and doubling gives $0.115$.
2. The p-value is $P(X \ge 3) = 0.9998$, so you fail to reject. This one-sided test cannot report that the new summary is worse, which is why the side must be chosen with care.
</details>

### 3. Two kinds of error, and power

A test can be wrong in two ways.

| | $H_0$ is true | $H_0$ is false |
|---|---|---|
| You reject $H_0$ | **type I error** (false positive) | correct |
| You fail to reject | correct | **type II error** (false negative) |

The significance level $\alpha$ is the type I error rate you allow. The type II error rate is called $\beta$, and **power** is $1 - \beta$, the chance of detecting an effect that is really there. Power depends on how big the effect is, so you always compute it for a stated effect.

In the rater study we reject when $X \ge 15$ or $X \le 5$. Under $H_0$ that happens with probability $0.0414$ (a count cannot hit $0.05$ exactly). If the true preference is $p = 0.7$, it happens with probability only $0.416$. The study would miss this large preference more often than it finds it.

![Two bell curves, one centred at 0 and one at 2.8, with dashed cut-off lines at plus and minus 1.96. The tails of the first curve beyond the lines and the part of the second curve between them are shaded.](assets/power-curves.png)
*Moving the blue curve right or narrowing both curves shrinks the pale blue area.*

Power goes up with a **bigger effect**, **more data**, or **less noise**. It also goes up if you accept a larger $\alpha$, which trades one error for the other.

*How much data?* Suppose you want to detect that a change shifts mean response time by $\delta$, with known noise $\sigma$. For a two-sided test, ignoring the tiny far tail, the required sample size is

```math
n = \left(\frac{(z_{\alpha/2} + z_{\beta})\,\sigma}{\delta}\right)^2,
```

where $z_{\beta}$ has area $\beta$ to its right. With $\delta = 2$ ms, $\sigma = 10$ ms, $\alpha = 0.05$ and power $0.8$ (so $`z_{\beta} = 0.84`$): $n = ((1.96 + 0.84) \times 10 / 2)^2 = 196.2$, so take $197$ measurements. Halving the effect you want to catch multiplies $n$ by four.

**Check yourself**
1. You tighten $\alpha$ from $0.05$ to $0.01$ and keep $n$. What happens to power?
2. How many measurements detect a $1$ ms shift in the example above?

<details><summary>Answers</summary>

1. It falls. The cut-off moves outward, so a real effect crosses it less often.
2. $(2.8016 \times 10 / 1)^2 = 784.9$, so $785$.
</details>

### 4. Testing one mean: z and t

To test $H_0: \mu = \mu_0$, measure how many standard errors $\bar{x}$ is from $\mu_0$. If $\sigma$ is known, this is the **z statistic** $z = (\bar{x} - \mu_0)/(\sigma/\sqrt{n})$, which is standard normal under $H_0$ when the data are normal (and roughly so for large $`n`$).

Usually $\sigma$ is unknown, so you plug in $s$ to get $t = (\bar{x} - \mu_0)/(s/\sqrt{n})$. Now both the top and the bottom vary from sample to sample. When $s$ comes out too small by luck, $t$ comes out large. So $t$ has heavier tails than the normal: for normal data it follows **Student's t distribution** with $n-1$ **degrees of freedom** (df), the amount of independent information behind $s$.

The formal recipe is $T = Z/\sqrt{V/k}$, where $Z$ is standard normal and $V$ is independent of $Z$ with a **chi-square distribution** with $k$ degrees of freedom, meaning a sum of squares of $k$ independent standard normals. As $k$ grows, $T$ approaches the normal. The value that cuts off 2.5% in the upper tail is $2.776$ for $4$ df, $2.306$ for $8$ and $2.042$ for $30$, shrinking towards the normal's $1.960$.

*Example.* The courier promises a $30$ minute average. Test $H_0: \mu = 30$ against $H_1: \mu \ne 30$ with the nine times of section 1: $t = (33 - 30)/1.19 = 2.52$ with $8$ df, giving $p = 0.036$. Reject at $0.05$. Using the normal curve by mistake would give $p = 0.012$, three times too small.

**Assumptions:** the observations are independent, they are a fair sample of the population you care about, and either the data are roughly normal or $n$ is large. With a handful of very skewed values or a wild outlier, do not trust the p-value (section 10 offers alternatives).

**Check yourself**
1. With $n = 5$, you reject whenever $\lvert t \rvert > 1.96$. Is your false positive rate above or below 5%?
2. Compute $t$ for $\bar{x} = 52$, $\mu_0 = 50$, $s = 4$, $n = 16$. Is it significant at $`0.05`$? (The cut-off for $15$ df is $2.131$.)

<details><summary>Answers</summary>

1. Above: it is about 12%, because $t$ with $4$ df has heavy tails.
2. $t = 2/(4/4) = 2.0 \lt 2.131$, so no ($`p = 0.064`$).
</details>

### 5. Comparing two groups

Most real questions compare two things. First ask how the data were collected.

**Two separate groups: Welch's t test.** Different people or items are in each group, and $H_0$ says the two means are equal.

```math
t = \frac{\bar{x}_1 - \bar{x}_2}{\sqrt{s_1^2/n_1 + s_2^2/n_2}}.
```

Its degrees of freedom come from a formula that `scipy` applies for you, usually giving a non-integer. Welch's test does not assume the two groups have equal variances, so it is a safer default than the older "pooled" two-sample test, which does.

*Example.* Checkout takes $`\bar{x}_1 = 41`$ s ($s_1 = 6$, $`n_1 = 12`$) with design A and $`\bar{x}_2 = 36`$ s ($s_2 = 9$, $`n_2 = 15`$) with design B. The squared SE is $36/12 + 81/15 = 8.4$, so $t = 5/\sqrt{8.4} = 1.73$ with $24.3$ df and $p = 0.097$. Not enough evidence at $0.05$.

**The same items twice: paired t test.** Take the difference within each pair, then test whether the mean difference is zero, exactly as in section 4. Six database queries take $52, 61, 47, 70, 58, 66$ ms before adding an index and, in the same order, $49, 56, 46, 66, 59, 60$ ms after. The differences (before minus after) are $3, 5, 1, 4, -1, 6$, with mean $3$ and $s^2 = 6.8$, so $t = 3/\sqrt{6.8/6} = 2.82$ with $5$ df and $p = 0.037$. Treating the timings as two separate groups gives $p = 0.53$: the large gaps between queries drown the small, steady gain. Pairs must be independent of one another, and the differences roughly normal.

**Two proportions.** For $H_0: p_1 = p_2$, pool the successes to get $\hat{p} = (x_1 + x_2)/(n_1 + n_2)$, then compute $`z = (\hat{p}_2 - \hat{p}_1)/\sqrt{\hat{p}(1-\hat{p})(1/n_1 + 1/n_2)}`$.

*Example.* Visitors are randomly shown signup page A ($120$ of $2400$ sign up, 5.0%) or B ($156$ of $2400$, 6.5%). Then $\hat{p} = 0.0575$, the SE is $0.00672$, $z = 2.23$ and $p = 0.026$. This needs independent visitors, each counted once, and at least about $10$ successes and $10$ failures in each group.

**Check yourself**
1. Two models each give a loss on the same $200$ images. Paired or separate groups?
2. Why prefer Welch's test to the pooled test?

<details><summary>Answers</summary>

1. Paired: each image gives one difference between the models.
2. It stays reliable when the two groups have different spreads.
</details>

### 6. Confidence intervals

A p-value says whether one particular value, such as $\mu_0 = 30$, fits the data. A **confidence interval** lists the whole range of values that fit. Most have the shape estimate $\pm$ (cut-off) $\times$ SE.

**For a mean**, the 95% interval is $`\bar{x} \pm t^{*} s/\sqrt{n}`$, where $`t^{*}`$ is the t cut-off with $n-1$ df from section 4. For the deliveries: $33 \pm 2.306 \times 1.19$, which is $30.26$ to $35.74$ minutes.

**What "95%" means.** It describes the procedure. If you repeated the whole study many times and built an interval each time, about 95% of those intervals would contain the true $\mu$. Once your interval is computed, it either contains $\mu$ or it does not, and you do not know which. So avoid saying that $\mu$ lies in $(30.26, 35.74)$ with probability $0.95$.

![One hundred vertical intervals around a horizontal line at the true mean. Three of them, drawn in red, do not touch the line.](assets/interval-coverage.png)
*The truth stays put and the intervals move; in this run three of 100 missed it.*

**Link with tests.** A two-sided t test at level $\alpha$ rejects $\mu = \mu_0$ exactly when $\mu_0$ lies outside the matching $1 - \alpha$ interval. Here $30$ is outside, matching $p = 0.036 \lt 0.05$.

A **credible interval** from [Bayesian probability](../bayesian-probability/README.md) is a probability statement about the parameter, given the data and a prior. A confidence interval treats the parameter as fixed, and its 95% describes how often the method succeeds.

**For a proportion**, the textbook-simple **Wald interval** is $\hat{p} \pm z_{\alpha/2}\sqrt{\hat{p}(1-\hat{p})/n}$. It is poor when $n$ is small or $p$ is near $0$ or $1$: it covers the truth less often than promised, can leave the range $0$ to $1$, and has zero width when $\hat{p}$ is $0$ or $1$. The **Wilson interval** behaves much better. With $z = z_{\alpha/2}$:

```math
\frac{\hat{p} + \dfrac{z^2}{2n}}{1 + \dfrac{z^2}{n}} \;\pm\; \frac{z}{1 + \dfrac{z^2}{n}}\sqrt{\frac{\hat{p}(1-\hat{p})}{n} + \frac{z^2}{4n^2}}
```

*Example.* A classifier gets $29$ of $30$ right. Wald gives $0.902$ to $1.031$, which includes impossible values. Wilson gives $0.833$ to $0.994$.

**For a difference of proportions**, use each group's own $\hat{p}$ in the SE: $`\sqrt{\hat{p}_1(1-\hat{p}_1)/n_1 + \hat{p}_2(1-\hat{p}_2)/n_2}`$. For the signup pages the lift is $1.5$ points with a 95% interval of $0.18$ to $2.82$ points. This is a Wald-type interval, fine for counts this large.

**Check yourself**
1. Is it right to say 95% of deliveries take between $30.26$ and $35.74$ minutes?
2. Is the 99% interval wider or narrower? Would it contain $`30`$?

<details><summary>Answers</summary>

1. No. The interval is about the mean, and single deliveries spread much more widely.
2. Wider. The cut-off is $3.355$, giving $29.0$ to $37.0$, which contains $30$. That agrees with $p = 0.036 \gt 0.01$.
</details>

### 7. Chi-square tests for counts

When data are counts in categories, compare the **observed** counts $O$ with the counts $E$ **expected** under $H_0$:

```math
\chi^2 = \sum_{\text{cells}} \frac{(O - E)^2}{E}.
```

Under $H_0$ this follows approximately a chi-square distribution. Only large values count against $H_0$, so the p-value is the right tail. The approximation needs independent items, each in exactly one cell, and expected counts that are not too small: a usual rule is at least $5$ in every cell. Otherwise merge categories or use an exact or simulation method.

**Goodness of fit** asks whether one set of counts matches stated proportions. With $k$ categories the df is $k-1$ (minus one more for each parameter you estimated from the data).

*Example.* A model was trained on traffic that was 40% mobile, 30% desktop, 20% tablet and 10% other. Today's $200$ requests split $60, 68, 48, 24$. Expected counts are $80, 60, 40, 20$, and the four terms are $5.00 + 1.07 + 1.60 + 0.80 = 8.47$. With $3$ df, $p = 0.037$: the mix has shifted.

**Independence** asks whether two categorical variables in a table are related. Each expected count is (row total) $\times$ (column total) $`/\, n`$, and df $= (r-1)(c-1)$ for $r$ rows and $c$ columns. Observed support chats, with expected counts in brackets:

| Plan | resolved | escalated | abandoned | total |
|---|---|---|---|---|
| free | 90 (96) | 30 (30) | 30 (24) | 150 |
| paid | 70 (64) | 20 (20) | 10 (16) | 100 |

The sum is $\chi^2 = 4.69$ with $2$ df and $p = 0.096$. We cannot conclude that the outcome depends on the plan.

**Check yourself**
1. Why does goodness of fit have $k-1$ degrees of freedom and not $`k`$?
2. Can you feed percentages into the formula instead of counts?

<details><summary>Answers</summary>

1. The counts must add to $n$, so once $k-1$ are known the last is fixed.
2. No. The statistic grows with the amount of data, and percentages throw that amount away.
</details>

### 8. One-way ANOVA

With three or more groups, testing every pair inflates false positives (section 9). **Analysis of variance** (ANOVA) asks one question first: $H_0$ says all group means are equal, $H_1$ says at least one differs.

The idea is to compare how far the group means are from each other with how noisy the data are inside the groups. With $k$ groups, $N$ observations in total, group sizes $n_j$, group means $`\bar{x}_j`$ and overall mean $\bar{x}$:

```math
F = \frac{\text{between}}{\text{within}} = \frac{\sum_j n_j(\bar{x}_j - \bar{x})^2 / (k-1)}{\sum_j\sum_i (x_{ij} - \bar{x}_j)^2 / (N-k)}.
```

Under $H_0$, both parts estimate the same noise, so $F$ is near $1$. It then follows an **F distribution** with $k-1$ and $N-k$ df, which is the distribution of a ratio of two independent chi-square variables, each divided by its df. A large $F$ (right tail) counts against $H_0$.

*Example.* Fifteen people, five per group, find a file using one of three search layouts. Their times in seconds are A: $12, 15, 14, 11, 13$ (mean $`13`$), B: $15, 17, 16, 18, 14$ (mean $`16`$) and C: $13, 14, 12, 16, 15$ (mean $`14`$). The overall mean is $43/3$. The between sum of squares is $23.33$, the within sum is $30$, so $F = (23.33/2)/(30/12) = 11.67/2.5 = 4.67$ with $2$ and $12$ df, and $p = 0.032$.

**Assumptions:** independent observations, roughly normal data within each group, and similar variances across groups.

A rejection says the means are not all equal. It does not say which ones differ or by how much. For that, run **follow-up comparisons** that correct for doing several at once, such as Tukey's HSD (`scipy.stats.tukey_hsd`). Here it gives $p = 0.028$ for A against B, $0.155$ for B against C and $0.591$ for A against C.

**Check yourself**
1. What does $F \approx 1$ suggest?
2. You reject $H_0$. May you report that all three layouts differ?

<details><summary>Answers</summary>

1. The group means differ about as much as noise alone would make them.
2. No. Only A against B is clearly separated here.
</details>

### 9. Many tests, and effects that matter

At $\alpha = 0.05$, each true null has a 5% chance of a false alarm. Run $m$ independent tests on nothing but noise and the chance of **at least one** false positive is $1 - 0.95^m$: 23% for $m = 5$ and 64% for $m = 20$.

The **Bonferroni correction** tests each one at level $\alpha/m$ (the same as multiplying each p-value by $`m`$). It keeps the chance of any false positive at most $\alpha$, even when the tests are dependent. The price is lower power. Holm's method and the Benjamini-Hochberg procedure are common, less strict alternatives.

**Peeking** is a form of multiple testing. If you compute the p-value every day and stop the first time it drops below $0.05$, you give noise many chances. When there is no effect at all, $1$ look gives 5% false positives, $5$ equally spaced looks about 14%, and $20$ looks about 25%. Fix the sample size in advance (section 3), or use a method designed for repeated looks.

**A significant effect can be tiny.** A p-value mixes the size of an effect with the amount of data. With a million users per group, conversion of 5.00% against 5.07% gives $p = 0.024$, yet a lift of $0.07$ points may not be worth shipping. Always report an **effect size**, a number that says how big the difference is, with its interval. For two means, **Cohen's d** divides the difference by the pooled standard deviation. In the checkout example $d = 5/7.82 = 0.64$: a sizeable estimate that is still uncertain ($`p = 0.097`$).

**Check yourself**
1. You test $8$ metrics. What Bonferroni threshold do you use for $`\alpha = 0.05`$?
2. Does $p = 0.0001$ mean the effect is large?

<details><summary>Answers</summary>

1. $0.05/8 = 0.00625$.
2. No. It may be a tiny effect measured with a great deal of data.
</details>

### 10. Testing by simulation

When formulas are doubtful or do not exist, the computer can build the reference distribution.

**Permutation test.** If group labels make no difference, any assignment of the labels to the values was equally likely. So shuffle the labels, recompute the statistic, and count how often it is at least as extreme as the real one. For layouts A and B in section 8, the observed difference in means is $3$. There are $252$ ways to split the ten times into two groups of five, and $10$ of them give a difference of at least $3$ in either direction, so $p = 10/252 = 0.040$. With too many splits to list, use $R$ random shuffles and report (count plus one) divided by ($`R`$ plus one). The test needs observations that are **exchangeable** under $H_0$, meaning that swapping their labels would not change how likely the data are, as with randomly assigned units.

**Bootstrap percentile interval.** Treat your sample as a stand-in for the population. Draw $n$ values from it **with replacement**, compute the statistic, repeat thousands of times, and take the 2.5% and 97.5% points of the results. It works for medians and other statistics with no handy SE formula. For the mean delivery time it gives about $30.8$ to $35.1$, narrower than the t interval of $30.26$ to $35.74$. With only nine values the percentile bootstrap tends to be too narrow, and no resampling can repair a sample that does not represent the population.

**Check yourself**
1. What would be wrong with a permutation test that shuffles the before and after labels across different queries in section 5?
2. Why must the bootstrap sample with replacement?

<details><summary>Answers</summary>

1. It ignores the pairing. Shuffle within each pair instead (swap before and after, or flip the sign of the difference).
2. Without replacement, every resample of size $n$ is the original data reordered, so the statistic never changes.
</details>

## The same ideas in Python

The exact binomial test, then the one-mean t test with its interval:

```python
import numpy as np
from scipy import stats

test = stats.binomtest(15, 20, p=0.5)                    # section 2, two-sided
print(round(test.pvalue, 4))

times = np.array([31, 28, 35, 30, 36, 34, 38, 29, 36])   # sections 1, 4, 6
res = stats.ttest_1samp(times, popmean=30)
ci = res.confidence_interval(0.95)
print(round(res.statistic, 3), round(res.pvalue, 4), np.round([ci.low, ci.high], 2))

wilson = stats.binomtest(29, 30).proportion_ci(method="wilson")
print(np.round([wilson.low, wilson.high], 3))
```

```text
0.0414
2.521 0.0358 [30.26 35.74]
[0.833 0.994]
```

Paired test, chi-square and ANOVA. For Welch's test call `stats.ttest_ind(x, y, equal_var=False)`; the default assumes equal variances.

```python
before = np.array([52, 61, 47, 70, 58, 66])
after = np.array([49, 56, 46, 66, 59, 60])
print(round(stats.ttest_rel(before, after).pvalue, 4))

print(round(stats.chisquare([60, 68, 48, 24], [80, 60, 40, 20]).pvalue, 4))
table = [[90, 30, 30], [70, 20, 10]]
print(round(stats.chi2_contingency(table).pvalue, 4))

a, b, c = [12, 15, 14, 11, 13], [15, 17, 16, 18, 14], [13, 14, 12, 16, 15]
print(np.round(stats.f_oneway(a, b, c), 4))
```

```text
0.0372
0.0373
0.096
[4.6667 0.0317]
```

Permutation test and bootstrap:

```python
def mean_diff(x, y):
    return np.mean(y) - np.mean(x)

perm = stats.permutation_test((a, b), mean_diff, permutation_type="independent",
                              n_resamples=np.inf)        # inf means: every split
print(round(perm.pvalue, 4))

rng = np.random.default_rng(0)
boot = rng.choice(times, size=(100_000, times.size), replace=True).mean(axis=1)
print(np.round(np.percentile(boot, [2.5, 97.5]), 1))
```

```text
0.0397
[30.8 35.1]
```

## Common mistakes

- **Reading the p-value as the chance the result "was luck".** It is computed assuming there is nothing but luck.
- **Treating "fail to reject" as proof of no effect.** Look at the interval: a wide one means you learned little.
- **Choosing the test, the side or the sample size after seeing the data.**
- **Ignoring pairing,** or pairing data that are not paired.
- **Counting repeated measurements as independent.** A thousand clicks from ten users are not a thousand users.
- **Reporting only the significant result** out of many comparisons.
- **Judging two groups by whether their separate intervals overlap.** Intervals can overlap while the difference is significant. Build an interval for the difference.

## Why this matters for AI/ML

### Is model B really better than model A?

Both models are scored on the same $1000$ test examples, so the results are paired.

| | B right | B wrong |
|---|---|---|
| **A right** | 850 | 40 |
| **A wrong** | 70 | 40 |

A scores 89.0% and B scores 92.0%. Examples where both succeed or both fail say nothing about which is better. **McNemar's test** looks only at the $110$ disagreements: under $H_0$ each is equally likely to favour A or B. So it is the binomial test of section 2, with $70$ of $110$ and $p = 0.0054$. (A common chi-square version, $(70-40)^2/110 = 8.18$, gives a similar answer.) Treating the two accuracies as separate groups would give $p = 0.022$, weaker because it throws the pairing away. A **paired bootstrap**, which resamples examples and keeps both models' results together, gives an interval for the gain of about $1$ to $5$ points.

### How precise is a test accuracy?

An accuracy is a proportion, so it has an interval. At 90% correct, the Wilson interval is 82.6% to 94.5% with $100$ test examples and 89.4% to 90.6% with $10{,}000$. A hundred times the data makes it ten times narrower.

### Seeds, tuning, and the best-of-many trap

Training runs that differ only in their random seed give different scores. If ten runs scatter normally with a standard deviation of $1$ point, the best one sits about $1.5$ points above the average for no reason but luck. Report the mean, the spread and the number of runs.

Trying $100$ hyperparameter settings on one validation set is the same problem as running many tests: the winner's validation score is optimistic. Judge the final choice on data that played no part in choosing it (see [model evaluation](../../../machine-learning/knn-and-model-evaluation/README.md)).

### A/B tests and drift monitoring

In an A/B test, assign users at random, pick the main metric and the sample size before starting, and report the lift with its interval. Stopping at the first good-looking day ships noise far more often than 5% of the time.

A monitoring job can run the goodness-of-fit test of section 7 on today's category counts against the training shares. With very large traffic even trivial shifts become significant, so alert on the size of the shift too.

## Summary

- A statistic varies from sample to sample. Its standard error shrinks like $1/\sqrt{n}$.
- A p-value is computed assuming $H_0$: the probability of a result at least as extreme as yours. Fix $\alpha$, the side and $n$ before looking.
- $\alpha$ limits false positives. Power, the chance to catch a real effect, grows with effect size and data.
- Pick the test from the data: t for means (Welch for separate groups, paired for repeats), z for proportions, chi-square for counts, ANOVA for several means.
- A confidence interval shows the values that fit; 95% is how often the method captures the truth.
- Correct for multiple tests, do not peek, and report effect sizes. Permutation and bootstrap methods replace formulas with resampling.

## Further reading

Chapter pointers and free links are in [resources.md](resources.md).

## Practice

- [Notebook](notebook.ipynb): each idea checked by simulation. It follows the order of this page.

  | Lesson section | Notebook section |
  |---|---|
  | 1. Standard error; 2. Logic of a test | 1. Sampling distribution, 2. Exact binomial test, 3. p-values under null and effect |
  | 3. Errors and power; 4. z and t; 5. Two groups | 4. Power curves, 5. t against normal |
  | 6. Confidence intervals | 6. Coverage, 7. Wald against Wilson |
  | 7. Chi-square; 8. ANOVA | 8. Chi-square by hand, 9. ANOVA by hand |
  | 9. Many tests; 10. Simulation | 10. Peeking, 11. Many comparisons, 12. Permutation and bootstrap |
  | Why this matters for AI/ML | 13. Comparing two classifiers |

- [Exercises](exercises/problems.md) (with [solutions](exercises/solutions.md)): eleven problems, easy to harder.
- [Assignment](assignment.md): analyse an invented A/B test and two models, and write a short decision.

---

[← Previous: Bayesian Probability](../bayesian-probability/README.md) | [Next: Estimation and MLE →](../estimation-and-mle/README.md)
