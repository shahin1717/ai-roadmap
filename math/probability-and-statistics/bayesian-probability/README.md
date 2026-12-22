# Bayesian Probability

**Course:** [Probability and Statistics](../README.md) · **Hands-on:** [notebook.ipynb](notebook.ipynb) · **Practice:** [exercises](exercises/problems.md), [assignment](assignment.md)

A security system flags a login as suspicious. It catches most intruders and rarely bothers real users, so is this login an intruder? Probably not, as you will see in section 2. Bayesian probability is the method for turning "how likely is this clue if my guess is right?" into "how likely is my guess, now that I have seen the clue?", and for repeating that each time a new clue arrives.

## Learning goals

By the end of this topic you can:

- use Bayes' theorem to turn $P(E \mid H)$ into $P(H \mid E)$, and name each part;
- explain with counts why an accurate detector can raise mostly false alarms;
- update odds with Bayes factors, one piece of evidence at a time;
- compute a posterior for an unknown rate on a grid and with the beta-binomial formula;
- summarise a posterior with its mean, mode, a credible interval and a prediction for the next observation;
- read a Bayesian network, count its parameters and answer a small query by hand.

## Prerequisites

- Conditional probability, the product rule, total probability and conditional independence from [Probability Basics](../probability-basics/README.md).
- PMF and density from [Random Variables](../random-variables/README.md), and the binomial, Poisson, normal, gamma and beta families from [Probability Distributions](../probability-distributions/README.md).
- Mean and variance from [Expectation, Variance and Covariance](../expectation-variance-and-covariance/README.md).
- Basic NumPy from [Python Basics](../../../getting-started/python-basics/README.md).

## Outline

- [1. Turning a conditional probability around](#1-turning-a-conditional-probability-around)
- [2. Base rates and false alarms](#2-base-rates-and-false-alarms)
- [3. Odds, Bayes factors and repeated updates](#3-odds-bayes-factors-and-repeated-updates)
- [4. Updating beliefs about an unknown number](#4-updating-beliefs-about-an-unknown-number)
- [5. Conjugate priors](#5-conjugate-priors)
- [6. Using a posterior](#6-using-a-posterior)
- [7. Bayesian networks](#7-bayesian-networks)

> [!NOTE]
> **Concept ownership.** This topic teaches Bayes' theorem, base-rate reasoning, priors, likelihoods, posteriors, conjugacy, credible intervals, posterior prediction and Bayesian networks. Later topics recap them and link back (see the [ownership map](../../../docs/design-notes.md)). The table below lists what is left for later.

| Question | Where it is answered |
|---|---|
| How do you estimate a parameter from the likelihood alone, and how good is an estimator? | [Estimation and MLE](../estimation-and-mle/README.md) |
| How do confidence intervals and hypothesis tests work? | [Hypothesis testing and confidence intervals](../hypothesis-testing-and-confidence-intervals/README.md) |
| How do you sample from a posterior that has no formula (MCMC, Gibbs)? | [Markov chains and sampling](../markov-chains-and-sampling/README.md) |
| How does a full naive Bayes classifier work? | [Logistic regression and naive Bayes](../../../machine-learning/logistic-regression-and-naive-bayes/README.md) |

## Key intuition

### Notation at a glance

| You see | It means |
|---|---|
| $H$, $E$ | a hypothesis (something you are unsure about) and a piece of evidence (something you saw) |
| $\theta$ | "theta": an unknown parameter, such as a rate |
| $p(\theta)$, $p(D \mid \theta)$, $p(\theta \mid D)$ | prior, likelihood and posterior, for observed data $D$ |
| $\propto$ | "is proportional to": equal up to a constant factor |

### 1. Turning a conditional probability around

The [product rule](../probability-basics/README.md#5-the-product-rule-the-chain-rule-and-trees) lets you split "$`H`$ and $`E`$" in either order:

```math
P(H \cap E) = P(H)\,P(E \mid H) = P(E)\,P(H \mid E).
```

Divide the last two expressions by $P(E)$ and you have **Bayes' theorem**. It needs $P(E) > 0$, and also $P(H) > 0$ so that $P(E \mid H)$ is defined:

```math
P(H \mid E) = \frac{P(E \mid H)\,P(H)}{P(E)}.
```

The parts have names. $P(H)$ is the **prior**, how likely $H$ was before you saw $E$. $P(E \mid H)$ is the **likelihood** of the evidence if $H$ is true. $P(E)$ is the **evidence** term, how likely $E$ is overall. The result $P(H \mid E)$ is the **posterior**, how likely $H$ is now.

Usually you do not know $P(E)$ directly. If $H_1, \dots, H_n$ form a partition (exactly one of them is true, each with positive probability), the [law of total probability](../probability-basics/README.md#6-the-law-of-total-probability) gives it:

```math
P(H_i \mid E) = \frac{P(E \mid H_i)\,P(H_i)}{\sum_{j} P(E \mid H_j)\,P(H_j)}.
```

*Example.* The text reader from Probability Basics gets 60% of its images from phones, 30% from scanners and 10% as screenshots, with error rates of 5%, 2% and 20%. You find an image it read wrongly. Where did it probably come from?

| Source | Prior | Likelihood of an error | Prior × likelihood | Posterior |
|---|---|---|---|---|
| Phone | 0.6 | 0.05 | 0.030 | 0.030 / 0.056 = 0.536 |
| Scanner | 0.3 | 0.02 | 0.006 | 0.006 / 0.056 = 0.107 |
| Screenshot | 0.1 | 0.20 | 0.020 | 0.020 / 0.056 = 0.357 |
| Total | 1 | | $P(E) = 0.056$ | 1 |

Screenshots rise from 10% to 36% because errors are common among them. Phones remain the most likely source because there are so many phone images. The likelihood column does not add to $1$: its entries condition on different events.

**Check yourself:** (1) The reader gets an image right. What is the probability it was a screenshot? (2) If all three error rates were equal, what would the posterior be?

<details><summary>Answers</summary>

(1) $0.1 \times 0.8 / (1 - 0.056) = 0.08 / 0.944 \approx 0.085$. (2) The same as the prior. Evidence that is equally likely under every hypothesis changes nothing.

</details>

### 2. Base rates and false alarms

A detector watches logins to an app. Suppose that 1% of logins come from an intruder. This share, before the detector says anything, is the **base rate** (also called **prevalence**). The detector flags 95% of intruder logins and also flags 2% of genuine ones. Two names describe these abilities. **Sensitivity** is $P(\text{flag} \mid \text{intruder}) = 0.95$. **Specificity** is $P(\text{no flag} \mid \text{genuine}) = 0.98$, so the false alarm rate is $1 - 0.98 = 0.02$.

Picture 10,000 logins and count them. These whole-number counts are called **natural frequencies**.

| | Flagged | Not flagged | Total |
|---|---|---|---|
| Intruder | 95 | 5 | 100 |
| Genuine | 198 | 9,702 | 9,900 |
| Total | 293 | 9,707 | 10,000 |

Of the 293 flagged logins, only 95 are intruders, so $P(\text{intruder} \mid \text{flag}) = 95/293 \approx 0.324$. About two flags in three are false alarms. This probability is the detector's **precision**.

![A square grid of 10,000 logins in which only a thin strip on the left is coloured: 95 flagged intruders, 5 missed ones and 198 flagged genuine logins. A bar beside it shows that the 293 flags are 95 real and 198 false.](assets/base-rate.png)
*The false alarm rate is small, but it applies to almost the whole square.*

The counting is Bayes' theorem in disguise. With $r$ for the base rate:

```math
\text{precision} = \frac{\text{sensitivity} \times r}{\text{sensitivity} \times r + (1 - \text{specificity}) \times (1 - r)}.
```

The second term in the bottom is large when intruders are rare. Raising specificity to 99.9% leaves only $9{,}900 \times 0.001 \approx 10$ false alarms, and precision becomes $95/104.9 \approx 0.906$.

**Check yourself:** (1) Among the 9,707 logins that were not flagged, what fraction are intruders? (2) The base rate rises to 10% during an attack. What is the precision now?

<details><summary>Answers</summary>

(1) $5/9707 \approx 0.0005$. A quiet detector is very reassuring here. (2) $0.095 / (0.095 + 0.018) \approx 0.84$. Same detector, different traffic.

</details>

### 3. Odds, Bayes factors and repeated updates

The **odds** of $H$ compare it with its opposite: $P(H)/P(H^c)$. A probability of $0.75$ is odds of $3$ (written 3 : 1), and probability = odds / (1 + odds) takes you back. Write Bayes' theorem for $H$ and for $H^c$, then divide one by the other. $P(E)$ cancels:

```math
\underbrace{\frac{P(H \mid E)}{P(H^c \mid E)}}_{\text{posterior odds}} = \underbrace{\frac{P(E \mid H)}{P(E \mid H^c)}}_{\text{Bayes factor}} \times \underbrace{\frac{P(H)}{P(H^c)}}_{\text{prior odds}}.
```

The **Bayes factor** (here also called the likelihood ratio) says how many times more likely the evidence is if $H$ is true than if it is false. Above $1$ it supports $H$, below $1$ it counts against, and at $1$ it tells you nothing.

*Example.* For the login detector the prior odds are $1 : 99$. A flag has Bayes factor $0.95/0.02 = 47.5$. The posterior odds are $47.5/99 \approx 0.48$, a probability of $0.48/1.48 \approx 0.324$, as counted above.

**A second clue.** The login also comes from a new device, which happens for 80% of intruder logins and 10% of genuine ones. The Bayes factor is $8$. You may multiply it in if the two clues are [conditionally independent](../probability-basics/README.md#7-independence) both given "intruder" and given "genuine": once you know who is logging in, the flag tells you nothing about the device. Then

```math
\text{posterior odds} = \frac{1}{99} \times 47.5 \times 8 \approx 3.84, \qquad \text{probability} \approx 0.79.
```

The posterior after one clue serves as the prior for the next. Because multiplication can be done in any order, so can these updates, and doing them one at a time gives the same result as doing them all at once. Taking logarithms turns the product into a sum: log posterior odds = log prior odds + the log Bayes factor of each clue.

Conditional independence is an assumption. If the detector already looks at the device, multiplying by $8$ counts one clue twice. In general the second factor is $P(E_2 \mid H, E_1)$ divided by $P(E_2 \mid H^c, E_1)$.

**Check yourself:** (1) A login is from a new device but has no flag. What is the probability of an intruder, with the same assumption? (2) What Bayes factor would take prior odds of $1 : 99$ to even odds?

<details><summary>Answers</summary>

(1) "No flag" has Bayes factor $0.05/0.98 \approx 0.051$. The odds are $(1/99) \times 0.051 \times 8 \approx 0.0041$, a probability of about $0.004$. (2) $99$.

</details>

### 4. Updating beliefs about an unknown number

Often the unknown is a number: the share of users who tap a new button, or the average delay of a server. Call this parameter $\theta$. In the Bayesian view you describe your uncertainty about it with a distribution, then apply Bayes' theorem to its possible values:

```math
p(\theta \mid D) = \frac{p(D \mid \theta)\,p(\theta)}{p(D)} \;\propto\; p(D \mid \theta)\,p(\theta).
```

In words, **posterior is proportional to likelihood times prior**. The letter $p$ stands for a probability (PMF) when its subject is discrete and for a density when it is continuous. The bottom, $p(D)$, does not depend on $\theta$. Its job is to make the posterior add or integrate to $1$.

The **likelihood** is $p(D \mid \theta)$ read as a function of $\theta$, with the data held fixed at what you saw. It scores how well each value of $\theta$ explains the data. It is not a distribution over $\theta$, and it need not add or integrate to $1$.

**A grid by hand.** You believe the tap rate is $0.1$, $0.3$ or $0.5$, with prior probabilities $0.5$, $0.3$ and $0.2$. You show the button to $10$ users and $4$ tap it. If users act independently, the count is [binomial](../probability-distributions/README.md#2-bernoulli-categorical-and-binomial), with likelihood $`\binom{10}{4}\theta^4(1-\theta)^6`$.

| $\theta$ | Prior | Likelihood | Prior × likelihood | Posterior |
|---|---|---|---|---|
| 0.1 | 0.5 | 0.0112 | 0.0056 | 0.052 |
| 0.3 | 0.3 | 0.2001 | 0.0600 | 0.563 |
| 0.5 | 0.2 | 0.2051 | 0.0410 | 0.385 |
| Total | 1 | 0.4164 | 0.1066 | 1 |

The data favour $0.3$ and $0.5$ about equally. The prior breaks the near tie towards $0.3$.

**Continuous values.** A tap rate could be any number from $0$ to $1$. Then the prior is a density and the sum at the bottom becomes an integral:

```math
p(\theta \mid D) = \frac{p(D \mid \theta)\,p(\theta)}{\int p(D \mid \theta')\,p(\theta')\,d\theta'}.
```

With a flat prior, $p(\theta) = 1$, and the same data, the posterior is proportional to $\theta^4(1-\theta)^6$. The integral of the likelihood here is $1/11$, so dividing by it rescales the curve to area $1$.

**Check yourself:** (1) In the grid, can data ever make a value with prior $0$ possible? (2) Would the posterior change if you dropped the factor $`\binom{10}{4}`$?

<details><summary>Answers</summary>

(1) No. Zero times any likelihood is zero. (2) No. It multiplies every row and the total alike, so it cancels.

</details>

### 5. Conjugate priors

The [beta distribution](../probability-distributions/README.md#6-gamma-and-beta) $\text{Beta}(a, b)$ lives on $(0, 1)$, has density proportional to $\theta^{a-1}(1-\theta)^{b-1}$ and has mean $a/(a+b)$. Use it as the prior, and observe $k$ successes in $n$ independent trials, each with probability $\theta$. Multiply likelihood by prior and drop every factor without $\theta$:

```math
p(\theta \mid D) \;\propto\; \theta^{k}(1-\theta)^{n-k} \times \theta^{a-1}(1-\theta)^{b-1} = \theta^{a+k-1}(1-\theta)^{b+n-k-1}.
```

This is the shape of $`\text{Beta}(a+k,\, b+n-k)`$. A density has area $1$, so only one constant fits and the posterior is exactly that beta. No integral is needed. A prior family whose posterior stays in the same family is called **conjugate** to the likelihood.

The update rule is "add the successes to $a$ and the failures to $`b`$". So $a$ and $b$ act like **pseudo-counts**: successes and failures you behave as if you had already seen. The posterior mean splits into two familiar pieces:

```math
\frac{a+k}{a+b+n} = w \cdot \frac{a}{a+b} + (1-w) \cdot \frac{k}{n}, \qquad w = \frac{a+b}{a+b+n}.
```

It is a weighted average of the prior mean and the observed proportion, with the prior weighted like $a+b$ observations.

*Example.* $\text{Beta}(1, 1)$ is the flat prior. $\text{Beta}(3, 17)$ says "about 15%, worth 20 observations". Here is what each concludes when 40% of users tap.

| Data | Posterior mean, Beta(1, 1) | 95% interval | Posterior mean, Beta(3, 17) | 95% interval |
|---|---|---|---|---|
| 4 of 10 | 0.417 | 0.17 to 0.69 | 0.233 | 0.10 to 0.40 |
| 40 of 100 | 0.402 | 0.31 to 0.50 | 0.358 | 0.28 to 0.45 |
| 400 of 1000 | 0.400 | 0.37 to 0.43 | 0.395 | 0.37 to 0.43 |

![Two panels of prior and posterior densities for the two priors. With 10 users the two posteriors are far apart and wide. With 100 users they are narrow and close together.](assets/beta-update.png)
*Dashed curves are priors, solid curves posteriors, and the dotted line marks the observed proportion.*

With little data the strong prior dominates. With much data the two posteriors agree, and their standard deviations shrink roughly like $1/\sqrt{n}$.

**Normal data with known variance.** Suppose measurements are $N(\mu, \sigma^2)$ with $\sigma$ known, and the prior for the unknown mean is $\mu \sim N(\mu_0, \tau_0^2)$. The **precision** of a normal distribution is $1/\text{variance}$ (an unrelated use of the word from section 2). After $n$ independent measurements with average $\bar{x}$, the posterior is $N(\mu_n, \tau_n^2)$ where

```math
\frac{1}{\tau_n^2} = \frac{1}{\tau_0^2} + \frac{n}{\sigma^2}, \qquad \mu_n = \tau_n^2\left(\frac{\mu_0}{\tau_0^2} + \frac{n\,\bar{x}}{\sigma^2}\right).
```

Precisions add, and the new mean is the precision-weighted average. You expect a delivery route to average about $30$ minutes ($\mu_0 = 30$, $`\tau_0 = 5`$), single trips scatter with $\sigma = 6$, and $4$ trips average $36$. The precisions are $0.040$ and $0.111$, so $\tau_n^2 = 1/0.151 = 6.62$ and $\mu_n = 6.62 \times (1.2 + 4.0) = 34.4$ minutes.

**Gamma and Poisson.** If counts per window are [Poisson](../probability-distributions/README.md#3-poisson-counts-at-a-steady-rate) with unknown rate $\lambda$, and the prior is gamma with shape $\alpha$ and rate $\beta$, then after counts $x_1, \dots, x_n$ the posterior is gamma with shape $\alpha + x_1 + \dots + x_n$ and rate $\beta + n$. So $\alpha$ acts like events already seen and $\beta$ like windows already watched.

**Check yourself:** (1) The prior is $\text{Beta}(2, 2)$ and you see $3$ successes and $1$ failure. What are the posterior and its mean? (2) How many observations is a $\text{Beta}(30, 70)$ prior worth?

<details><summary>Answers</summary>

(1) $\text{Beta}(5, 3)$, with mean $5/8 = 0.625$. (2) $100$.

</details>

### 6. Using a posterior

The posterior is the full answer. Reports usually need a few numbers from it. Take the posterior $\text{Beta}(7, 23)$ from the strong prior and $4$ taps in $10$.

- The **posterior mean** is the average value of $\theta$ under the posterior: $7/30 = 0.233$.
- The **MAP** (maximum a posteriori) estimate is the value where the posterior is highest. For a beta with $a > 1$ and $b > 1$ it is $(a-1)/(a+b-2) = 6/28 = 0.214$.
- A **95% credible interval** holds 95% of the posterior probability. The **equal-tailed** one cuts off 2.5% on each side, using [quantiles](../random-variables/README.md#6-quantiles-and-the-median): $0.103$ to $0.397$.

The interval reads directly: given this model, prior and data, $\theta$ is between $0.103$ and $0.397$ with probability $0.95$. A [confidence interval](../hypothesis-testing-and-confidence-intervals/README.md) is built differently and does not carry that reading.

**Predicting the next observation.** You do not know $\theta$, so average its predictions over the posterior. This is the **posterior predictive**, and for one new trial (independent of the old ones given $`\theta`$) it equals the posterior mean:

```math
P(\text{next is a tap} \mid D) = \int_0^1 \theta\, p(\theta \mid D)\, d\theta.
```

For two new users, $P(\text{both tap} \mid D)$ is the average of $\theta^2$, which is $0.060$. That is more than $0.233^2 = 0.054$: a first tap would raise your opinion of $\theta$, so the two are not independent while $\theta$ is unknown.

**Choosing a prior honestly.** A posterior is only as sensible as the model and prior behind it.

- Fix the prior before looking at the data, and write down where it came from, such as earlier releases or a domain limit.
- A flat prior is a choice too. Flat over $\theta$ is not flat over the odds of $\theta$.
- Do not give probability $0$ to anything that could happen, since no data can bring it back.
- Check **sensitivity**: repeat the analysis with other reasonable priors. If the decision changes, say so and collect more data.

**Check yourself:** (1) With a flat prior and $4$ taps in $10$, what is the MAP? (2) With a $\text{Beta}(5, 7)$ posterior, what is the probability that the next user taps?

<details><summary>Answers</summary>

(1) The posterior is $\text{Beta}(5, 7)$, so $4/10 = 0.4$, the observed proportion. (2) The posterior mean, $5/12 \approx 0.417$.

</details>

### 7. Bayesian networks

With many variables, a full joint table grows too fast to fill in. A **Bayesian network** is a **directed acyclic graph**: one node per random variable, joined by arrows that never lead back to where they started. The nodes with arrows into $X$ are its **parents**. The network states that the joint distribution is a product with one factor per node:

```math
p(x_1, \dots, x_n) = \prod_{i=1}^{n} p(x_i \mid \text{parents of } x_i).
```

This is the chain rule, plus the assumption that once you know a node's parents, the other variables that come before it add nothing.

*Example.* A web service can be slow ($`S`$) because a new build was deployed ($`B`$) or because traffic spiked ($`T`$). Slowness usually fires an alert ($`A`$). All four variables are yes (1) or no (0), and the numbers are invented.

```mermaid
graph TD
  B["B: new build<br/>P(B=1) = 0.2"] --> S["S: slow"]
  T["T: traffic spike<br/>P(T=1) = 0.1"] --> S
  S --> A["A: alert<br/>0.9 if slow, 0.05 if not"]
```

The chance of slowness, $P(S=1 \mid B, T)$, is $0.02$ with neither cause, $0.3$ with a build only, $0.4$ with a spike only and $0.8$ with both.

So $`p(b, t, s, a) = p(b)\,p(t)\,p(s \mid b, t)\,p(a \mid s)`$. It needs $1 + 1 + 4 + 2 = 8$ numbers, while a full table of four yes/no variables needs $2^4 - 1 = 15$. For $20$ such variables with at most $3$ parents each, a network needs at most $20 \times 2^3 = 160$ numbers, against $1{,}048{,}575$.

**A query by enumeration.** An alert fires. Was there a new build? Add up the joint over the unknown variables. Summing out $S$ first gives $`P(A=1 \mid b, t) = 0.9\,q + 0.05\,(1-q)`$, where $q = P(S=1 \mid b, t)$.

| $B$, $T$ | $`P(b)\,P(t)`$ | $P(A=1 \mid b, t)$ | Product |
|---|---|---|---|
| 0, 0 | 0.72 | 0.067 | 0.04824 |
| 1, 0 | 0.18 | 0.305 | 0.05490 |
| 0, 1 | 0.08 | 0.390 | 0.03120 |
| 1, 1 | 0.02 | 0.730 | 0.01460 |

The products add to $P(A=1) = 0.14894$. The rows with $B=1$ give $P(B=1 \mid A=1) = (0.05490 + 0.01460)/0.14894 = 0.467$, up from $0.2$.

**Explaining away.** Now you also learn there was a traffic spike. Keep only the rows with $T=1$: $P(B=1 \mid A=1, T=1) = 0.01460/(0.03120 + 0.01460) = 0.319$. The spike accounts for the alert, so you suspect the build less. $B$ and $T$ were independent to begin with, and seeing their shared effect made them dependent.

**Three patterns** cover every way two arrows can meet. In a network of just these three nodes, "blocked" means $X$ and $Z$ are independent.

| Pattern | Shape | Nothing observed | Middle node $Y$ observed |
|---|---|---|---|
| Chain | $X \to Y \to Z$ | $X$, $Z$ usually dependent | blocked |
| Fork | $X \leftarrow Y \to Z$ | $X$, $Z$ usually dependent | blocked |
| Collider | $X \to Y \leftarrow Z$ | blocked | $X$, $Z$ usually dependent |

$B \to S \to A$ is a chain: once you know whether the service is slow, the alert says nothing more about the build. The overloaded system in [Probability Basics](../probability-basics/README.md#7-independence) is a fork, with load as the common cause. $B \to S \leftarrow T$ is a collider, and observing a descendant of $S$, such as $A$, also makes $B$ and $T$ dependent.

> [!IMPORTANT]
> Arrows are not automatically causes. For two variables, $`p(b)\,p(s \mid b)`$ and $`p(s)\,p(b \mid s)`$ describe the same joint distribution with the arrow reversed. Reading an arrow as "causes" is an extra claim that needs knowledge or experiments.

**Check yourself:** (1) Before anything is observed, what is $`P(B=1 \mid T=1)`$? (2) How many numbers does a chain of $10$ yes/no variables need?

<details><summary>Answers</summary>

(1) $0.2$: $B$ and $T$ are independent. (2) One for the first node and two for each of the other nine, $19$, against $1023$ for a full table.

</details>

## The same ideas in Python

```python
from math import prod

def posterior_prob(prior, bayes_factors):
    odds = prior / (1 - prior) * prod(bayes_factors)   # one factor per clue
    return odds / (1 + odds)

flag, device = 0.95 / 0.02, 0.80 / 0.10
for clues in [[flag], [flag, device], [device, flag]]:
    print(round(posterior_prob(0.01, clues), 3))
```

```text
0.324
0.793
0.793
```

The grid posterior is three array operations, and with a beta prior `scipy.stats` gives every summary. `betabinom` is the predictive distribution for several new trials.

```python
import numpy as np
from scipy import stats

theta = np.array([0.1, 0.3, 0.5])              # grid of candidate tap rates
prior = np.array([0.5, 0.3, 0.2])
like = stats.binom.pmf(4, 10, theta)           # 4 taps out of 10 users
print("grid posterior:", np.round(prior * like / np.sum(prior * like), 4))

post = stats.beta(3 + 4, 17 + 6)               # Beta(3, 17) prior, same data
print("mean", round(post.mean(), 4), "  MAP", round(6 / 28, 4))
print("95% credible interval:", np.round(post.ppf([0.025, 0.975]), 3))
print("next two users both tap:", round(stats.betabinom(2, 7, 23).pmf(2), 4))
```

```text
grid posterior: [0.0523 0.563  0.3846]
mean 0.2333   MAP 0.2143
95% credible interval: [0.103 0.397]
next two users both tap: 0.0602
```

## Common mistakes

- **Reading the likelihood as the posterior.** A 95% sensitive detector does not make a flagged login 95% likely to be an intruder.
- **Ignoring the base rate.** Ask how common the thing was before the evidence.
- **Treating the likelihood as a density over $\theta$.** Its area can be anything.
- **Multiplying dependent clues.** Two copies of the same signal are one piece of evidence.
- **Reporting only the MAP or the mean.** Without an interval, 4 of 10 and 400 of 1000 look alike.

## Why this matters for AI/ML

### A classifier's precision moves with the base rate

A test set for a detector is often balanced, half positive and half negative, while real traffic is not. Sensitivity and specificity stay the same if each class looks the same in both places, but precision does not.

The login detector has precision $0.979$ on a balanced set, $0.324$ at a base rate of 1% and $0.045$ at 0.1%.

![Precision against base rate on a log scale for specificity 0.98 and 0.999. Both curves climb from near zero to near one, the stricter detector much earlier.](assets/prevalence.png)
*Report the base rate next to any precision figure.*

The odds form also repairs a model's calibrated probabilities when only the class mix changes: multiply its output odds by the new prior odds and divide by the training prior odds. This assumes that examples within each class look as they did in training. Precision and other metrics are covered in [kNN and model evaluation](../../../machine-learning/knn-and-model-evaluation/README.md).

### A two-word spam score

A [naive Bayes](../../../machine-learning/logistic-regression-and-naive-bayes/README.md) filter treats words as conditionally independent given the class, so it adds log Bayes factors to the log prior odds. You have $40$ spam and $60$ normal emails. The word "prize" appears in $12$ spam and $3$ normal ones, and "invoice" in $0$ spam and $15$ normal ones. A new email contains both.

The raw estimate $0/40$ gives "invoice" a Bayes factor of $0$, which vetoes all other evidence, and its logarithm is minus infinity. **Laplace smoothing** estimates each word's probability as $(k+1)/(n+2)$. That is the posterior mean under a $\text{Beta}(1, 1)$ prior: one imaginary email with the word and one without.

```math
\underbrace{\ln\frac{40}{60}}_{\text{prior odds}\,=\,-0.405} + \underbrace{\ln\frac{13/42}{4/62}}_{\text{prize}\,=\,1.568} + \underbrace{\ln\frac{1/42}{16/62}}_{\text{invoice}\,=\,-2.383} = -1.220.
```

The spam probability is $1/(1 + e^{1.220}) = 0.228$. This toy model looks only at these two words.

### L2 regularisation is a Gaussian prior

Take linear regression with $y_i = w \cdot x_i + \text{noise}$, noise drawn from $N(0, \sigma^2)$, and an independent $N(0, \tau^2)$ prior on each weight $w_j$. The negative logarithm of likelihood times prior is

```math
-\ln p(w \mid D) = \frac{1}{2\sigma^2}\sum_i (y_i - w \cdot x_i)^2 + \frac{1}{2\tau^2}\sum_j w_j^2 + \text{constant}.
```

Multiply by $2\sigma^2$. Finding the MAP weights means minimising the squared error plus $\lambda \sum_j w_j^2$ with $\lambda = \sigma^2/\tau^2$, which is L2 regularisation. A tighter prior (small $`\tau`$) is a stronger penalty. See [regularization and hyperparameter tuning](../../../machine-learning/regularization-and-hyperparameter-tuning/README.md).

### Thompson sampling for an A/B choice

You have two button designs and want to learn which is better while still serving users. **Thompson sampling** keeps a beta posterior for each. For each new user it draws one value from each posterior and shows the design with the larger draw. An uncertain design still gets chances, and a clearly worse one fades out.

```python
rng = np.random.default_rng(0)
rates = np.array([0.10, 0.14])              # true rates, unknown to the program
wins, losses = np.ones(2), np.ones(2)       # Beta(1, 1) prior for each design
shown = np.array([0, 0])
for _ in range(5000):
    v = int(np.argmax(rng.beta(wins, losses)))   # one draw per design
    click = rng.random() < rates[v]
    wins[v], losses[v] = wins[v] + click, losses[v] + 1 - click
    shown[v] += 1
print("shown:", shown, " clicks:", int(wins.sum()) - 2)
print("expected clicks:", round(float(shown @ rates)), "  with a 50/50 split:", round(2500 * rates.sum()))
```

```text
shown: [1010 3990]  clicks: 635
expected clicks: 660   with a 50/50 split: 600
```

This run was unlucky, with $635$ clicks where its allocation gives $660$ on average, so the notebook repeats the experiment many times. The method works because uncertainty shrinks with data: a wide posterior invites exploration and a narrow one settles the choice.

## Summary

- Bayes' theorem is the product rule read both ways. When the thing you look for is rare, false alarms can outnumber real ones.
- Posterior odds = Bayes factor × prior odds, and conditionally independent clues multiply in any order.
- For a parameter, posterior is proportional to likelihood times prior. Beta priors stay beta after binomial data, and the prior matters less as data grow.
- Report a centre and a credible interval, predict by averaging over the posterior, and test other priors.
- A Bayesian network factorises a joint distribution along a directed acyclic graph.

Next, [hypothesis testing and confidence intervals](../hypothesis-testing-and-confidence-intervals/README.md) answers related questions without putting a prior on the parameter.

## Further reading

Chapter pointers and free links are in [resources.md](resources.md).

## Practice

- [Notebook](notebook.ipynb): each idea computed and then checked by simulation. It follows the lesson:

  | Lesson section | Notebook sections |
  |---|---|
  | 2 and 3. Base rates and odds | 1. Simulating the detector, 2. Precision and base rate, 3. Order of updates |
  | 4 to 6. Posteriors and their summaries | 4. Grid posterior, 5. Beta updates, 6. Credible intervals, 7. Predictive checks, 8. Normal mean |
  | 7. Bayesian networks | 9. Enumeration and filtering, 10. Explaining away |
  | Why this matters for AI/ML | 11. Smoothing, 12. Thompson sampling |

- [Exercises](exercises/problems.md) (with [solutions](exercises/solutions.md)): eleven problems, easy to harder.
- [Assignment](assignment.md): analyse an invented two-variant reminder test by hand, on a grid and with the beta formula, then write a plain-language conclusion.

---

[← Previous: Expectation Variance and Covariance](../expectation-variance-and-covariance/README.md) | [Next: Hypothesis Testing and Confidence Intervals →](../hypothesis-testing-and-confidence-intervals/README.md)
