# Density Estimation and GMM

**Course:** [Machine Learning](../README.md) · **Hands-on:** [notebook.ipynb](notebook.ipynb) · **Practice:** [exercises](exercises/problems.md), [assignment](assignment.md)

A fish counter at a river weir records the length and body depth of everything that swims past. Most records are ordinary fish, a few are a floating stick or two fish at once, and nobody has labelled them. If you can estimate how crowded each region of the measurements is, you can say which records are unusual, invent new realistic ones and find groups that nobody named. Such an estimate is called a density, and this topic builds it three ways: histograms, kernel density estimation and Gaussian mixtures.

## Learning goals

By the end of this topic you can:

- build a histogram and a kernel density estimate by hand and in code, and choose a bandwidth with held-out data;
- compute a two-dimensional Gaussian density and a Mahalanobis distance by hand;
- compute responsibilities and one full EM iteration by hand, and explain why EM never lowers the likelihood;
- fit a Gaussian mixture from scratch and with scikit-learn, and handle bad starts and collapsing components;
- choose covariance type and number of components, and say what BIC does not promise;
- detect unusual examples with a density and a threshold set without peeking at test labels.

## Prerequisites

- [Densities](../../math/probability-and-statistics/random-variables/README.md#4-continuous-random-variables-and-densities), the [normal distribution](../../math/probability-and-statistics/probability-distributions/README.md#5-the-normal-distribution) and the [covariance matrix](../../math/probability-and-statistics/expectation-variance-and-covariance/README.md#7-the-covariance-matrix).
- [Bayes' rule](../../math/probability-and-statistics/bayesian-probability/README.md#1-turning-a-conditional-probability-around) and [log-likelihood](../../math/probability-and-statistics/estimation-and-mle/README.md#6-likelihood-and-its-logarithm).
- [Cross-validation](../knn-and-model-evaluation/README.md#5-cross-validation) and [bias and variance](../knn-and-model-evaluation/README.md#7-bias-and-variance).
- Python 3.10 or newer with NumPy, SciPy, scikit-learn and Matplotlib.

## Outline

Without a fixed shape: [densities](#1-what-a-density-gives-you), [histograms and kernels](#2-histograms-and-kernels), [bandwidth and limits](#3-bandwidth-edges-and-dimensions). With Gaussians: [one bell](#4-one-gaussian-in-two-dimensions), [mixtures](#5-mixtures-and-responsibilities), [EM](#6-em-guess-share-out-refit), [EM in code](#7-em-in-code-and-how-it-goes-wrong), [choices](#8-covariance-types-and-the-number-of-components). Using the result: [groups, gaps, samples](#9-what-else-a-fitted-mixture-can-do), [unusual points](#10-unusual-points-and-limits), [mini-project](#mini-project-which-records-should-a-person-look-at).

> [!NOTE]
> **Concept ownership.** This topic teaches density estimation, Gaussian mixtures and EM. The [multivariate Gaussian](../../math/probability-and-statistics/markov-chains-and-sampling/README.md#7-the-multivariate-gaussian) belongs to the math course and is recapped in section 4.

| Left for later | Where |
|---|---|
| Reducing many features to a few | [Dimensionality reduction](../dimensionality-reduction/README.md) |
| k-means and other clustering methods, and checking clusters | [Clustering](../clustering/README.md) |
| Neural networks that model densities of images or text | [Generative models](../../deep-learning/generative-models/README.md) |

## Key intuition

| Word | Meaning |
|---|---|
| bandwidth $h$ | how far the influence of one example spreads |
| component | one Gaussian bell inside a mixture |
| mixture weight $w_k$ | the share of the data that component $k$ accounts for |
| responsibility $r_{ik}$ | the probability that example $i$ came from component $k$ |

We write $n$ for the number of examples, $p$ for the number of features, $x_i$ for one example and $K$ for the number of components. All data on this page is invented. Run the code blocks in order in one Python session.

### 1. What a density gives you

A [density](../../math/probability-and-statistics/random-variables/README.md#4-continuous-random-variables-and-densities) $f$ is never negative, has total area 1, and gives a probability only as the area over a region. Its value at a point is probability per unit of $x$, so it can exceed 1 and it changes with the unit: a normal curve for fish lengths with standard deviation 2.45 cm peaks at 0.163 per cm, which is 16.3 per metre.

With an estimate of $f$ you can ask how unusual a record is (low density), sample new records, fill a missing value from the others, and split records into soft groups. The function below invents our records. It hides three kinds of fish (young trout, adult trout and bream) that the methods are not told about.

```python
import numpy as np
from scipy.stats import multivariate_normal, norm


def make_fish(n=1200, seed=3):
    rng = np.random.default_rng(seed)
    means = [[18, 4.0], [34, 7.5], [29, 11.0]]                 # length, depth in cm
    covs = [[[6, 1.4], [1.4, 0.5]], [[16, 3.6], [3.6, 1.2]], [[9, 2.7], [2.7, 1.4]]]
    group = rng.choice(3, size=n, p=[0.5, 0.3, 0.2])
    X = np.empty((n, 2))
    for k in range(3):
        X[group == k] = rng.multivariate_normal(means[k], covs[k], size=(group == k).sum())
    return X.round(1), group


X, group = make_fish()
length = X[:, 0]                    # X holds 1200 records: length and depth
```

**Check yourself:** (1) A density equals 5 on an interval of width 0.1. What probability does the interval hold? (2) Can $f(x) = 0.3$ be read as "a 30% chance of $x$"?

<details><summary>Answers</summary>

(1) $5 \times 0.1 = 0.5$. (2) No. A single exact value of a continuous variable has probability 0.
</details>

### 2. Histograms and kernels

The simplest density estimate cuts the axis into **bins** of width $h$ and gives each bin the height

```math
\hat f(x) = \frac{\text{number of examples in the bin of } x}{n\,h},
```

so that the bar areas add up to 1. Take ten lengths: 16.2, 17.5, 18.1, 18.9, 19.4, 21.8, 29.6, 31.2, 33.0, 35.7. With $h = 5$ and bins starting at 15:

| bin | 15 to 20 | 20 to 25 | 25 to 30 | 30 to 35 | 35 to 40 |
|---|---|---|---|---|---|
| count | 5 | 1 | 1 | 2 | 1 |
| height $\text{count} / 50$ | 0.10 | 0.02 | 0.02 | 0.04 | 0.02 |

Move the **bin origin**, where the bins start, to 12.5 and the counts become 1, 5, 0, 2, 2: now there is an empty bin between the small and the large fish. The bin width matters as much.

![Four histograms of the same 100 fish lengths. Width 1 gives ragged spikes; width 4 starting at 10 cm shows two humps with a deep gap; starting at 12 cm makes the left hump taller and the gap shallower; width 12 shows three blocks stepping down.](assets/histograms.png)

*Same data, four pictures. Only the bin width and the starting point differ.*

**Kernel density estimation** (KDE) removes the bins. Put a small bump, the **kernel** $K$, on every example and average the bumps:

```math
\hat f(x) = \frac{1}{n h}\sum_{i=1}^{n} K\left(\frac{x - x_i}{h}\right).
```

Here $K$ is the standard normal density and the **bandwidth** $h$ is the width of each bump. By hand, take five fish (16, 18, 19, 31, 35), $h = 2$, and ask for the density at 18:

| $x_i$ | 16 | 18 | 19 | 31 | 35 |
|---|---|---|---|---|---|
| $u = (18 - x_i)/2$ | 1 | 0 | -0.5 | -6.5 | -8.5 |
| $K(u)$ | 0.2420 | 0.3989 | 0.3521 | 0.0000 | 0.0000 |

The sum is $0.9930$, and dividing by $nh = 10$ gives $\hat f(18) = 0.0993$. The same in NumPy, then with scikit-learn (which returns the log of the density) and SciPy:

```python
from scipy.stats import gaussian_kde
from sklearn.neighbors import KernelDensity


def kde(points, data, h):
    u = (np.asarray(points)[:, None] - data) / h
    return norm.pdf(u).mean(axis=1) / h


five = np.array([16.0, 18, 19, 31, 35])
at = np.array([18.0, 25.0])
print(kde(at, five, 2))
print(np.exp(KernelDensity(bandwidth=2).fit(five[:, None]).score_samples(at[:, None])))
print(gaussian_kde(five, bw_method=2 / five.std(ddof=1))(at))
```

```text
[0.09929783 0.00097538]
[0.09929783 0.00097538]
[0.09929783 0.00097538]
```

The two libraries describe the bandwidth differently. scikit-learn's `bandwidth` is $h$ in the units of the data. SciPy's `bw_method` is a factor that gets multiplied by the standard deviation of the data. For these five fish SciPy's default factor gives $h = 6.22$ cm.

> [!WARNING]
> `KernelDensity` also accepts `"scott"` and `"silverman"`, but it uses only the factor and ignores the spread of your data ($h = 0.72$ for `"scott"` here). Those names give sensible values only if each feature has standard deviation about 1.

**Check yourself:** (1) With the first bins, what is $\hat f(17)$? (2) Where is the density zero with a Gaussian kernel?

<details><summary>Answers</summary>

(1) $5 / (10 \times 5) = 0.1$. (2) Nowhere. The bell never reaches zero, although a computer may round a tiny value to 0.
</details>

### 3. Bandwidth, edges and dimensions

The bandwidth is a [hyperparameter](../regularization-and-hyperparameter-tuning/README.md#7-hyperparameters-and-the-validation-curve) with the usual trade-off. Because we invented the lengths, we know their true density. We drew 500 data sets of 400 fish and recorded the estimate at the young-trout peak (18 cm) and in the valley (24 cm):

| | at 18 cm: mean, sd | at 24 cm: mean, sd |
|---|---|---|
| truth | 0.0815 | 0.0120 |
| $h = 0.3$ | 0.0809, 0.0132 | 0.0119, 0.0052 |
| $h = 1.2$ | 0.0733, 0.0054 | 0.0156, 0.0028 |
| $h = 5$ | 0.0391, 0.0018 | 0.0350, 0.0012 |

A small $h$ is right on average but jumps from sample to sample (high **variance**). A large $h$ is steady and wrong: it cuts the peak in half and fills the valley (high **bias**).

A **rule of thumb** gives a quick value. For roughly normal data, $`h = 1.06\, s\, n^{-1/5}`$, where $s$ is the standard deviation. Silverman's more careful version is $`h = 0.9 \min(s, \text{IQR}/1.34)\, n^{-1/5}`$, with IQR the distance between the quartiles. Both assume one bell-shaped hump. The better way is to ask the data: keep some fish aside and pick the $h$ that gives them the highest log-likelihood. `GridSearchCV` does this, because `KernelDensity.score` returns the total log-likelihood.

```python
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.neighbors import KernelDensity

folds = KFold(5, shuffle=True, random_state=0)
s, n = length.std(ddof=1), len(length)
iqr = np.subtract(*np.percentile(length, [75, 25]))
search = GridSearchCV(KernelDensity(), {"bandwidth": [0.25, 0.5, 0.8, 1, 1.3, 1.6, 2, 2.5, 3, 4]},
                      cv=folds).fit(length[:, None])
print("normal rule", round(1.06 * s * n**-0.2, 2), " Silverman", round(0.9 * min(s, iqr / 1.34) * n**-0.2, 2),
      " cross-validation", search.best_params_["bandwidth"])
```

```text
normal rule 2.06  Silverman 1.75  cross-validation 1
```

The lengths have two humps, so both rules see a large spread and smooth too much.

![Left: five small bell bumps and their sum, taller where three fish are close together. Right: estimates from 400 fish with three bandwidths against the true curve: 0.3 is jagged, 1.2 follows the truth closely, 5 is one broad flat hump.](assets/kernels.png)

*Left: the estimate is the sum of the bumps. Right: the bandwidth decides what you see.*

Some variables have an edge, such as the waiting time between two fish, which cannot be negative. A Gaussian kernel does not know that and spills probability past the edge. Two common repairs are **reflection** (mirror the data across the edge and add the two estimates) and a **log transform** (estimate the density of $\ln x$, then divide by $x$ to undo the stretching of the axis). On 500 invented waiting times with $h = 0.4$, the true density at 0.05 minutes is 0.488. The plain estimate gives 0.260, reflection 0.477 and the log route 0.467.

KDE also fades as $p$ grows, because neighbourhoods empty out (the [curse of dimensionality](../dimensionality-reduction/README.md)). If features are spread evenly from 0 to 1, a window half as wide as each range holds a share $0.5^p$ of the data: one half for one feature, one thousandth for ten, one millionth for twenty. Assuming a shape, as Gaussians do, needs far less data, as long as the shape is about right.

**Check yourself:** (1) With 32 times more data, by what factor does the rule of thumb shrink $h$? (2) Why not choose $h$ by the log-likelihood of the training fish?

<details><summary>Answers</summary>

(1) $32^{-1/5} = 1/2$. (2) The smallest $h$ always wins: each fish sits on top of its own spike.
</details>

### 4. One Gaussian in two dimensions

The [multivariate Gaussian](../../math/probability-and-statistics/markov-chains-and-sampling/README.md#7-the-multivariate-gaussian) with mean $\mu$ and covariance matrix $\Sigma$ has the density

```math
\mathcal{N}(x \mid \mu, \Sigma) = \frac{1}{(2\pi)^{p/2}\sqrt{\det\Sigma}}\exp\left(-\tfrac12 D^2\right), \qquad D^2 = (x-\mu)^T\Sigma^{-1}(x-\mu).
```

$D$ is the **Mahalanobis distance**: distance from the mean measured in units of the spread in that direction. To fit it by maximum likelihood, use the sample mean and the covariance that divides by $n$. Take five fish as (length, depth): (24, 6), (27, 6), (30, 8), (33, 10), (36, 10). The mean is (30, 8), and averaging the squares and products of the deviations gives

```math
\Sigma = \begin{pmatrix} 18 & 7.2 \\ 7.2 & 3.2 \end{pmatrix}, \quad \det\Sigma = 57.6 - 51.84 = 5.76, \quad \Sigma^{-1} = \frac{1}{5.76}\begin{pmatrix} 3.2 & -7.2 \\ -7.2 & 18 \end{pmatrix}.
```

Now compare two new fish. A = (36, 10) deviates by (6, 2), and B = (33, 6) by (3, -2):

```math
D_A^2 = \frac{3.2 \cdot 36 - 14.4 \cdot 12 + 18 \cdot 4}{5.76} = 2.5, \qquad D_B^2 = \frac{3.2 \cdot 9 + 14.4 \cdot 6 + 18 \cdot 4}{5.76} = 32.5.
```

B is closer to the mean on a ruler and yet far more unusual: it is shorter and deeper than average at once, against the trend. The densities are $\exp(-D^2/2) / (2\pi \cdot 2.4)$:

```python
five_2d = np.array([[24, 6], [27, 6], [30, 8], [33, 10], [36, 10]])
mu, cov = five_2d.mean(axis=0), np.cov(five_2d.T, bias=True)
for x in [[36, 10], [33, 6]]:
    d = np.array(x) - mu
    print(x, "D2 =", (d @ np.linalg.solve(cov, d)).round(2),
          " density =", f"{multivariate_normal(mu, cov).pdf(x):.2e}")
```

```text
[36, 10] D2 = 2.5  density = 1.90e-02
[33, 6] D2 = 32.5  density = 5.81e-09
```

Points with equal $D^2$ form an ellipse whose axes follow the [eigenvectors](../../math/linear-algebra/eigenvalues-and-eigenvectors/README.md#1-eigenvalues-and-eigenvectors) of $\Sigma$, with half-lengths $\sqrt{c \cdot \text{eigenvalue}}$ for $D^2 = c$ (the eigenvalues here are 20.9 and 0.275). In two dimensions such an ellipse holds probability $1 - e^{-c/2}$, so $c = 9.21$ encloses 99%.

One Gaussian has one hump and one tilt. Fitted to all 1200 fish it puts its peak at the overall mean, a place with very few fish:

![Two scatter plots of fish length against depth with three visible clouds. Left: one Gaussian gives large ellipses centred in the gap between the clouds. Right: a mixture of three Gaussians puts a tight tilted ellipse on each cloud.](assets/one-vs-three.png)

*One bell must cover the gaps to reach all the fish. Three bells follow the clouds.*

**Check yourself:** (1) If $\Sigma$ is the identity matrix, what is $D$? (2) Which fish has the higher density, one with $D^2 = 4$ or one with $D^2 = 6$, under the same Gaussian?

<details><summary>Answers</summary>

(1) The ordinary Euclidean distance from the mean. (2) $D^2 = 4$, by a factor $e^{(6-4)/2} = e \approx 2.7$.
</details>

### 5. Mixtures and responsibilities

A [mixture](../../math/probability-and-statistics/probability-distributions/README.md#mixtures-of-gaussians) adds several bells, each scaled by a weight:

```math
f(x) = \sum_{k=1}^{K} w_k\, \mathcal{N}(x \mid \mu_k, \Sigma_k), \qquad w_k \ge 0, \quad \sum_{k=1}^{K} w_k = 1.
```

The weights must sum to 1 so that the total area stays 1. A **Gaussian mixture model** (GMM) reads this as a two-step story. First pick a group $z = k$ with probability $w_k$, then draw $x$ from bell $k$. We see $x$ but not $z$, so $z$ is called a **hidden** (or latent) variable. [Bayes' rule](../../math/probability-and-statistics/bayesian-probability/README.md#1-turning-a-conditional-probability-around) turns the story around and gives the responsibility of component $k$ for example $x_i$:

```math
r_{ik} = P(z_i = k \mid x_i) = \frac{w_k\, \mathcal{N}(x_i \mid \mu_k, \Sigma_k)}{\sum_{j} w_j\, \mathcal{N}(x_i \mid \mu_j, \Sigma_j)}.
```

By hand, take one feature and two components with means 3 and 7, standard deviation 2 and weight 0.5 each. For a small fish of length $x = 4$ cm the two densities are 0.1760 and 0.0648. The equal weights cancel, so $r_1 = 0.1760 / (0.1760 + 0.0648) = 0.731$. The fish is "73% component 1".

For this pair the algebra collapses to $r_1 = 1/(1 + e^{x - 5})$, the [sigmoid](../logistic-regression-and-naive-bayes/README.md#1-from-a-straight-line-to-the-sigmoid) of $5 - x$: one half at the midpoint, close to 1 far to the left.

**Check yourself:** (1) What is $r_1$ at $x = 5$? (2) What do $r_{i1}, \dots, r_{iK}$ add up to?

<details><summary>Answers</summary>

(1) 0.5. (2) 1, because example $i$ came from exactly one of the components.
</details>

### 6. EM: guess, share out, refit

If we knew each $z_i$, fitting would be easy: take the mean and variance of each group. If we knew the parameters, the responsibilities would be easy. **Expectation-maximization** (EM) starts with a guess and alternates the two:

- **E step:** compute every $r_{ik}$ from the current parameters (the formula of section 5).
- **M step:** refit each component, counting example $i$ as a fraction $r_{ik}$ of a member.

```math
N_k = \sum_{i} r_{ik}, \quad w_k = \frac{N_k}{n}, \quad \mu_k = \frac{1}{N_k}\sum_{i} r_{ik}\, x_i, \quad \Sigma_k = \frac{1}{N_k}\sum_{i} r_{ik}\,(x_i - \mu_k)(x_i - \mu_k)^T.
```

One full iteration on six small fish of lengths 2, 3, 4, 6, 8, 9, starting from the two components of section 5:

| $x$ | 2 | 3 | 4 | 6 | 8 | 9 | sum |
|---|---|---|---|---|---|---|---|
| $r_1$ | 0.953 | 0.881 | 0.731 | 0.269 | 0.047 | 0.018 | $N_1 = 2.899$ |
| $r_2$ | 0.047 | 0.119 | 0.269 | 0.731 | 0.953 | 0.982 | $N_2 = 3.101$ |

Then $\mu_1 = (0.953 \cdot 2 + 0.881 \cdot 3 + \dots + 0.018 \cdot 9) / 2.899 = 3.32$. Code does the rest, and repeats:

```python
x = np.array([2.0, 3, 4, 6, 8, 9])
w, mu, sd = np.array([0.5, 0.5]), np.array([3.0, 7.0]), np.array([2.0, 2.0])
for step in range(1, 21):
    joint = w * norm.pdf(x[:, None], mu, sd)          # E step: w_k times density
    before = np.log(joint.sum(axis=1)).sum()
    r = joint / joint.sum(axis=1, keepdims=True)
    Nk = r.sum(axis=0)                                # M step
    w, mu = Nk / len(x), r.T @ x / Nk
    sd = np.sqrt((r * (x[:, None] - mu) ** 2).sum(axis=0) / Nk)
    if step in (1, 2, 5, 20):
        print(f"step {step:2d}: log-likelihood before {before:.3f}  w {w.round(3)}  mean {mu.round(3)}  var {(sd**2).round(3)}")
```

```text
step  1: log-likelihood before -13.963  w [0.483 0.517]  mean [3.321 7.214]  var [1.945 3.541]
step  2: log-likelihood before -13.406  w [0.49 0.51]  mean [3.161 7.424]  var [1.237 2.76 ]
step  5: log-likelihood before -12.706  w [0.495 0.505]  mean [2.994 7.626]  var [0.679 1.697]
step 20: log-likelihood before -12.701  w [0.496 0.504]  mean [2.996 7.638]  var [0.676 1.657]
```

![Three panels showing the six points and the two weighted bells with their sum: the broad starting guess, after one step, and at convergence with two narrow separate humps.](assets/em-steps.png)

*As the log-likelihood rises, the means move to the two clumps and the bells narrow.*

To see why the likelihood never goes down, start from what we want to raise, $\ell(\theta) = \sum_i \ln \sum_k w_k \mathcal{N}(x_i \mid \mu_k, \Sigma_k)$, where $\theta$ stands for all parameters. The sum inside the logarithm is what makes it hard. The key fact: the log of an average is at least the average of the logs (Jensen's inequality, because the log curve bends downward). For 1 and 9, $\ln 5 = 1.61$ and $(\ln 1 + \ln 9)/2 = 1.10$. Pick any shares $q_{ik} > 0$ with $\sum_k q_{ik} = 1$, multiply and divide by them, and apply the fact:

```math
\ell(\theta) = \sum_i \ln \sum_k q_{ik}\frac{w_k \mathcal{N}(x_i \mid \mu_k, \Sigma_k)}{q_{ik}} \;\ge\; \sum_i \sum_k q_{ik} \ln \frac{w_k \mathcal{N}(x_i \mid \mu_k, \Sigma_k)}{q_{ik}} = F(q, \theta).
```

So $F$ is a **lower bound** on $\ell$ for any such $q$. The bound touches $\ell$ when the fraction is the same for all $k$, since averaging equal numbers changes nothing. That happens when $q_{ik}$ is the responsibility under $\theta$. Write $r$ for the responsibilities under the old parameters. Then

```math
\ell(\theta_{\text{new}}) \;\ge\; F(r, \theta_{\text{new}}) \;\ge\; F(r, \theta_{\text{old}}) = \ell(\theta_{\text{old}}).
```

The first step is the bound. The second is the M step, whose formulas are the parameters that maximise $F$ with $r$ held fixed. The last holds because the E step made the bound touch. This promises that $\ell$ never falls. It does not promise the highest possible value: EM can stop on a **local maximum**, a hill that is not the tallest.

**Check yourself:** (1) If $r_{i1}$ were exactly 0 or 1, what would $\mu_1$ be? (2) Which of the two steps makes the bound touch $\ell$?

<details><summary>Answers</summary>

(1) The ordinary mean of the examples assigned to component 1. (2) The E step.
</details>

### 7. EM in code, and how it goes wrong

In practice, far from every component, or with many features, all densities are so small that the computer rounds them to 0 and the responsibilities become 0/0. So work with logs, and add probabilities with the **log-sum-exp trick**: take the largest term $m$ outside, $\ln \sum_k e^{a_k} = m + \ln \sum_k e^{a_k - m}$. For $a = (-1000, -1001)$ the direct formula gives $\ln 0$, while the trick gives $-999.69$. SciPy has it as `logsumexp`. Here is EM for $p$ features:

```python
from scipy.special import logsumexp
from sklearn.mixture import GaussianMixture


def fit_gmm(X, K, seed=0, steps=300, reg=1e-6):
    n, p = X.shape
    rng = np.random.default_rng(seed)
    w, mu = np.full(K, 1 / K), X[rng.choice(n, K, replace=False)]
    cov = np.array([np.cov(X.T)] * K)
    history = []
    for _ in range(steps):
        log_joint = np.column_stack([np.log(w[k]) + multivariate_normal(mu[k], cov[k]).logpdf(X) for k in range(K)])
        log_px = logsumexp(log_joint, axis=1)
        history.append(log_px.sum())
        r = np.exp(log_joint - log_px[:, None])                       # E step
        Nk = r.sum(axis=0)                                            # M step
        w, mu = Nk / n, (r.T @ X) / Nk[:, None]
        cov = np.array([(r[:, k] * (X - mu[k]).T) @ (X - mu[k]) / Nk[k] + reg * np.eye(p) for k in range(K)])
    return w, mu, cov, np.array(history)


w, mu, cov, history = fit_gmm(X, K=3)
gm = GaussianMixture(3, tol=1e-10, max_iter=1000, random_state=0).fit(X)
mine, theirs = np.argsort(mu[:, 0]), np.argsort(gm.means_[:, 0])      # match the component order
print("never decreased:", bool(np.all(np.diff(history) > -1e-8)))
print("mean lengths", mu[mine, 0].round(2), " mean depths", mu[mine, 1].round(2))
print("same as scikit-learn:", all(np.allclose(a[mine], b[theirs], atol=1e-3)
      for a, b in [(w, gm.weights_), (mu, gm.means_), (cov, gm.covariances_)]))
print("per fish:", round(history[-1] / len(X), 4), round(gm.score(X), 4))
```

```text
never decreased: True
mean lengths [17.85 28.94 33.99]  mean depths [ 3.97 10.94  7.46]
same as scikit-learn: True
per fish: -4.3204 -4.3204
```

Component numbers are arbitrary, so we sorted by mean length before comparing. `GaussianMixture.score` returns the **mean** log-likelihood per example (unlike `KernelDensity.score`, which returns the total). The means are close to the invented (18, 4), (29, 11) and (34, 7.5), found without any labels.

EM depends on where it starts. `init_params` chooses the start: the default runs [k-means](../clustering/README.md) first, and other options include random points (`random_from_data`) and random responsibilities (`random`). On these fish, with one start each and 20 seeds, the default reached the best likelihood 20 times and each random option only 12 times. The cure is `n_init`: run several starts and keep the best. With `n_init=10` all three reached the best in each of 5 tries.

The second trap is a collapsing component. Put one component exactly on one example and let its variance shrink. Its height there, $`1/(\sigma\sqrt{2\pi})`$, grows without limit, while the other components keep the remaining examples likely. So the likelihood of a mixture has no maximum at all, and the useful answers are local ones. Real data triggers this through repeated values, such as a sensor that reports zeros when it fails.

scikit-learn adds `reg_covar` (default `1e-6`) to every variance. To see what that does, add 20 records of (0, 0) to the fish and fit 5 components. With `reg_covar=0` the fit raises `ValueError`. With the default it succeeds and quietly spends one component on the failed readings, with a variance equal to `reg_covar`, so the height of that spike is your setting. Clean such values first ([data cleaning](../data-cleaning/README.md#5-missing-values-hidden-ones-and-reasons)).

**Check yourself:** (1) Why not compare `mu` and `gm.means_` row by row? (2) Does a higher training likelihood always mean a better model?

<details><summary>Answers</summary>

(1) Component 1 in one fit can be component 3 in another. (2) No. A collapsed model can have an enormous likelihood and be useless.
</details>

### 8. Covariance types and the number of components

`covariance_type` restricts the shape of the ellipses. Fewer free parameters mean less variance and more bias.

| type | each component's shape | parameters ($K$ components, $p$ features) | $K=3, p=2$ | $K=5, p=20$ |
|---|---|---|---|---|
| `full` | any ellipse | $Kp(p+1)/2$ | 17 | 1154 |
| `tied` | one ellipse shared by all | $p(p+1)/2$ | 11 | 314 |
| `diag` | ellipse along the axes | $Kp$ | 14 | 204 |
| `spherical` | circle | $K$ | 11 | 109 |

The formulas in the third column count covariances only. The totals in the last two columns add $Kp$ means and $K - 1$ free weights.

To compare models, training likelihood is useless, since it keeps rising with $K$. Two scores add a price per parameter, with $m$ the number of free parameters and $\hat L$ the likelihood of the fit. Lower is better:

```math
\text{BIC} = -2\ln\hat L + m\ln n, \qquad \text{AIC} = -2\ln\hat L + 2m.
```
The third way, from section 3, is the likelihood of held-out data.

```python
for kind in ["full", "tied", "diag", "spherical"]:
    bic = {k: GaussianMixture(k, covariance_type=kind, n_init=3, random_state=0).fit(X).bic(X)
           for k in range(1, 11)}
    best = min(bic, key=bic.get)
    print(f"{kind:10s} BIC at K=3: {bic[3]:8.0f}   best K = {best:2d} with BIC {bic[best]:.0f}")
```

```text
full       BIC at K=3:    10489   best K =  3 with BIC 10489
tied       BIC at K=3:    10750   best K =  7 with BIC 10608
diag       BIC at K=3:    11704   best K = 10 with BIC 10856
spherical  BIC at K=3:    12624   best K = 10 with BIC 11444
```

`full` with 3 wins. Depth grows with length inside each kind of fish, which `diag` cannot draw, so it covers each tilted cloud with a staircase of upright ellipses. The count $K$ depends on the shape you allow.

One data set could mislead, so repeat the choice on 10 fresh data sets of two sizes and count how often each $K$ wins:

```python
from sklearn.model_selection import cross_val_score

for size in [150, 1200]:
    picks = {"BIC": [], "AIC": [], "held-out": []}
    for seed in range(100, 110):
        data = make_fish(size, seed)[0]
        models = [GaussianMixture(k, n_init=3, random_state=0) for k in range(1, 7)]
        picks["held-out"].append(1 + np.argmax([cross_val_score(m, data, cv=folds).mean() for m in models]))
        picks["BIC"].append(1 + np.argmin([m.fit(data).bic(data) for m in models]))
        picks["AIC"].append(1 + np.argmin([m.aic(data) for m in models]))
    print(f"n = {size:4d}, times K = 1..6 won:", *[f"{name} {np.bincount(c, minlength=7)[1:]}" for name, c in picks.items()])
```

```text
n =  150, times K = 1..6 won: BIC [0 0 9 1 0 0] AIC [0 0 5 3 2 0] held-out [ 0  0 10  0  0  0]
n = 1200, times K = 1..6 won: BIC [ 0  0 10  0  0  0] AIC [ 0  0 10  0  0  0] held-out [0 0 9 0 0 1]
```

This is the easy case, because the data really come from three Gaussians. Under that kind of condition, BIC finds the true number as $n$ grows. It does not promise that components are real groups. We gave it a single skewed (lognormal) population: in 5 runs it chose 3 components every time with 300 examples, and 4 to 6 with 3000. With more data it asks for more bells to trace the same hump. The extra bells improve the density estimate, but counting them would overstate the number of groups. BIC can also be fooled by a collapsed component, so look at the variances.

**Check yourself:** (1) Which score penalizes a parameter more when $n = 1000$? (2) You take the logarithm of that lognormal variable first. How many components does it need?

<details><summary>Answers</summary>

(1) BIC, since $\ln 1000 = 6.9$ is larger than 2. (2) One, because the log of a lognormal value is normal.
</details>

### 9. What else a fitted mixture can do

`predict_proba` gives soft groups, the responsibilities, and `predict` takes the largest one. k-means, one of the methods in [clustering](../clustering/README.md), is a hard version of EM: assign each example wholly to the nearest centre, then move each centre to the mean of its examples. A mixture of equal circles turns into it as they shrink. At $x = 4$ between means 3 and 7, $r_1$ is 0.731 with standard deviation 2, 0.982 with 1 and 0.9999999 with 0.5.

To fill a gap, say a depth that was not recorded, use each component's [conditional Gaussian](../../math/probability-and-statistics/markov-chains-and-sampling/README.md#7-the-multivariate-gaussian) for depth given length, and weight them by the responsibilities computed from the length alone. For lengths 18, 26 and 34 cm, the model `gm` gives depths 4.00, 8.88 and 8.36, while the column mean is 6.4 for every fish. At 26 cm two kinds of fish are plausible, so the single number is a compromise.

`gm.sample(1000)` invents 1000 new fish and says which component made each. They come grouped by component, so shuffle before taking the first few.

With labels you can also classify: fit one mixture per class and pick the class with the largest $\ln f(x \mid c) + \ln P(c)$. [Gaussian naive Bayes](../logistic-regression-and-naive-bayes/README.md#9-two-ways-to-model-and-whether-to-believe-them) is the case of one axis-aligned Gaussian per class, and the notebook builds a case where that is too little.

`BayesianGaussianMixture` puts a prior on the weights. Given 10 components on our fish, it leaves three weights of 0.493, 0.310 and 0.193 and seven of 0.001 or less. The result still depends on the priors and on Gaussian shapes.

**Check yourself:** (1) Which method gives a probability of membership, k-means or a GMM? (2) Why is filling with the column mean poor at length 18?

<details><summary>Answers</summary>

(1) The GMM. (2) Depth depends on length: a young trout of 18 cm has depth near 4, not 6.4.
</details>

### 10. Unusual points and limits

To flag unusual records, fit a density to **normal** data only and call a record unusual when $\ln f(x)$ is below a threshold. This is also called novelty detection. The threshold is a choice about false alarms: to send about 2% of normal records to a person, take the 2% quantile of the log-densities of normal records that were **not** used for fitting. Training records look more likely than new ones, most of all for flexible models. With a KDE of bandwidth 0.2 fitted on 1000 fish, a threshold taken from those same fish flagged 17.0% of 20 000 new ordinary fish. A threshold from 1000 held-out fish flagged 2.2%.

Labelled unusual cases, if you have some, are for measuring [precision and recall](../imbalanced-data/README.md#2-metrics-for-rare-positives) at the end. If you use them to tune the threshold or the model, they become validation data and you need others for the final number.

The method has limits. Low density and strangeness can differ, because density depends on units and transforms, and in many dimensions it can behave against intuition. A model cannot flag an odd record that lands inside a crowded region. When the normal data drift (a new season, a new sensor), the threshold goes stale. And with many features, both KDE and `full` mixtures run out of data; reduce the dimension or restrict the shapes.

**Check yourself:** (1) Why not set the threshold as the lowest training density? (2) Anomalies are 1 in 1000 and you flag 2% of normal records. Is precision high?

<details><summary>Answers</summary>

(1) It rests on a single extreme point and says nothing about a chosen false alarm rate. (2) No. Even catching every anomaly gives about 1 true alarm among 21.
</details>

## Mini-project: which records should a person look at?

The weir team can review video for about 2% of ordinary fish. Which scoring method catches most of the odd records? Each run has 1500 ordinary records to fit, 500 more to set the threshold, and a test set of 1940 ordinary and 60 odd ones (sticks, two fish at once, weed clumps). We repeat it with 10 seeds, because one run can flatter any method.

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def make_passes(seed):
    rng = np.random.default_rng(seed)
    fit_on, spare_set, ordinary = [make_fish(size, rng.integers(10**9))[0] for size in (1500, 500, 1940)]
    odd = np.vstack([rng.uniform([15, 0.8], [45, 2.5], (20, 2)),        # sticks
                     rng.uniform([28, 13.5], [42, 18], (20, 2)),        # two fish at once
                     rng.uniform([19, 8], [24, 12], (20, 2))]).round(1)  # weed clumps
    return fit_on, spare_set, np.vstack([ordinary, odd]), np.repeat([False, True], [1940, 60])


def scorers(data):
    """Higher score means more ordinary."""
    middle, spread = np.median(data, axis=0), data.std(axis=0)
    mixtures = [GaussianMixture(k, n_init=3, random_state=0).fit(data) for k in range(1, 7)]
    search = GridSearchCV(make_pipeline(StandardScaler(), KernelDensity()),
                          {"kerneldensity__bandwidth": np.geomspace(0.04, 0.64, 9)}, cv=folds).fit(data)
    return {"range rule": lambda A: -np.abs((A - middle) / spread).max(axis=1),
            "one Gaussian": mixtures[0].score_samples,
            "mixture, K by BIC": min(mixtures, key=lambda m: m.bic(data)).score_samples,
            "KDE": search.best_estimator_.score_samples}


results = {}
for seed in range(10):
    fit_on, spare_set, test, is_odd = make_passes(seed)
    for name, score in scorers(fit_on).items():
        flag = score(test) < np.quantile(score(spare_set), 0.02)
        results.setdefault(name, []).append([flag[is_odd].mean(), is_odd[flag].mean(), flag[~is_odd].mean()])

print(f"{'':18s}{'recall (min to max)':>24s}{'precision':>17s}{'false alarms':>15s}")
for name, rows in results.items():
    rows = np.array(rows)
    mean, sd = rows.mean(axis=0), rows.std(axis=0)
    low, high = rows[:, 0].min(), rows[:, 0].max()
    print(f"{name:18s} {mean[0]:.2f} ({low:.2f} to {high:.2f})     {mean[1]:.2f} (sd {sd[1]:.2f})   {mean[2]:.3f}")
```

```text
                       recall (min to max)        precision   false alarms
range rule         0.36 (0.33 to 0.40)     0.36 (sd 0.07)   0.021
one Gaussian       0.75 (0.68 to 0.83)     0.50 (sd 0.06)   0.024
mixture, K by BIC  0.91 (0.85 to 1.00)     0.58 (sd 0.06)   0.021
KDE                0.90 (0.87 to 0.98)     0.57 (sd 0.07)   0.022
```

All four were held to the same false alarm budget, so recall is the fair comparison. The range rule looks at each measurement alone and misses fish with odd **combinations**. One Gaussian sees the combination but also treats the empty space between groups as ordinary. The mixture and KDE both follow the three clouds and tie within the noise of 10 runs.

For the weir I would use the mixture: it is as good here, stores 17 numbers where KDE keeps all 1500 records, and its components can be shown to the team. Precision near 0.6 means that about 4 in 10 reviewed videos show an ordinary fish. That follows from 3% odd records and a 2% budget, and with rarer oddities precision would drop. The odd records here are invented and easy to describe; real ones will include kinds nobody listed, so someone should still check a random sample of unflagged records.

## Common mistakes

- **Reading a density as a probability,** or comparing densities measured in different units.
- **Choosing a bandwidth or $K$ by training likelihood.** It always prefers the most flexible model.
- **Passing a SciPy bandwidth factor to scikit-learn,** or the other way round.
- **Trusting one start.** Use `n_init`, and look at weights and variances for collapsed components.
- **Setting an anomaly threshold on training scores** or on the labelled test set.

## Why this matters for AI/ML

A density fitted to the training inputs can flag new inputs unlike anything the model learned from, a signal that its prediction deserves less trust.

Sampling from a mixture is a small example of a generative model: learn $f(x)$, then draw from it. Deep [generative models](../../deep-learning/generative-models/README.md) pursue the same goal for images and text. One of them, the variational autoencoder, trains on a lower bound of the same form as $F$ in section 6.

## Summary

- A density is large where examples are crowded; only its area is a probability.
- Histograms and KDE assume no shape. The bandwidth trades variance for bias; choose it on held-out data. They fade in many dimensions.
- A Gaussian measures distance with the covariance (Mahalanobis); a mixture adds several, with weights summing to 1.
- EM alternates responsibilities (E) and weighted refits (M). The likelihood never falls, but the result depends on the start, and a component can collapse.
- BIC and held-out likelihood choose a good density. Its components need not be real groups.
- For unusual points, fit on normal data and set the threshold on held-out normal data.

## Further reading

See [resources.md](resources.md).

## Practice

| Notebook part | Lesson sections |
|---|---|
| Histograms, KDE and bandwidth | 2 and 3 |
| Gaussians, responsibilities and EM from scratch | 4 to 6 |
| Starts, collapse, shapes and BIC | 7 and 8 |
| Gaps, sampling, classes and unusual points | 9, 10 and the mini-project |

The notebook's last part reruns the experiments quoted in this lesson. Open the [notebook](notebook.ipynb), work through the [exercises](exercises/problems.md) ([solutions](exercises/solutions.md)), then do the [assignment](assignment.md).

---

[← Previous: Dimensionality Reduction](../dimensionality-reduction/README.md) | [Next: Clustering →](../clustering/README.md)
