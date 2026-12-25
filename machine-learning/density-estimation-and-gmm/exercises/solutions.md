# Solutions: Density Estimation and GMM

Worked answers to [problems.md](problems.md). Back to the [topic](../README.md).

## 1. A tall density

1. The area is 1 and the width 0.4 g, so the height is $1 / 0.4 = 2.5$ per gram.
2. $2.5 \times 0.1 = 0.25$.
3. The width is 0.0004 kg, so the height is 2500 per kilogram.
4. Only the density value. The share in part 2 is a probability and does not depend on the unit.

## 2. Two histograms

| start | counts | tallest height |
|---|---|---|
| 10 | 2, 2, 2, 1, 1 (bins from 10 to 15) | $2 / 8 = 0.25$ |
| 9.5 | 1, 2, 3, 0, 2 (bins from 9.5 to 14.5) | $3 / 8 = 0.375$ |

The first looks like one flat, fading group. The second has an empty bin and suggests two groups. Eight points cannot settle it.

## 3. A kernel estimate

1. $u = 1, 0, -3$. The sum is $0.2420 + 0.3989 + 0.0044 = 0.6453$, and dividing by $nh = 3$ gives $0.215$ per gram.
2. $u = 0.5, 0, -1.5$. The sum is $0.3521 + 0.3989 + 0.1295 = 0.8805$, divided by 6 gives $0.147$. The wider bumps lower the estimate near the cluster.
3. $\text{IQR}/1.34 = 2.0$ and $243^{-1/5} = 1/3$, so $h = 0.9 \times 2 / 3 = 0.6$.

## 4. Mahalanobis distance

1. $\det\Sigma = 8 - 4 = 4$ and

```math
\Sigma^{-1} = \frac14 \begin{pmatrix} 2 & -2 \\ -2 & 4 \end{pmatrix}, \qquad D^2 = \frac{2 d_1^2 - 4 d_1 d_2 + 4 d_2^2}{4}.
```

P deviates by (2, 1): $D^2 = (8 - 8 + 4)/4 = 1$. Q deviates by (2, -1): $D^2 = (8 + 8 + 4)/4 = 5$.

2. The densities differ only in $\exp(-D^2/2)$, so the ratio is $e^{(5 - 1)/2} = e^2 = 7.4$.
3. P is inside ($1 < 4.61$) and Q is outside ($5 > 4.61$).

## 5. Responsibilities

1. The densities are $K(2)/1 = 0.0540$ and $K(1)/2 = 0.1210$. Times the weights: $0.0432$ and $0.0242$. So $r_1 = 0.0432 / 0.0674 = 0.641$ and $r_2 = 0.359$.
2. With equal weights the weights cancel: $r_1 = 0.0540 / (0.0540 + 0.1210) = 0.309$. The data point did not move. The prior share of component 1 fell from 80% to 50%.

## 6. An M step

$N_1 = 1 + 0.9 + 0.8 + 0.1 + 0 = 2.8$ and $N_2 = 5 - 2.8 = 2.2$, so $w_1 = 0.56$ and $w_2 = 0.44$.

$\mu_1 = (1 + 1.8 + 2.4 + 0.7 + 0)/2.8 = 2.107$ and $\mu_2 = (0 + 0.2 + 0.6 + 6.3 + 8)/2.2 = 6.864$.

The squared deviations from 2.107 are 1.226, 0.011, 0.797, 23.940 and 34.726. Weighted by the responsibilities they add to $1.226 + 0.010 + 0.638 + 2.394 + 0 = 4.268$, so the variance is $4.268 / 2.8 = 1.524$.

## 7. Counting parameters

All four have $Kp = 12$ means and $K - 1 = 2$ free weights, plus the covariance count.

| type | covariance | total |
|---|---|---|
| `full` | $3 \times 10 = 30$ | 44 |
| `tied` | 10 | 24 |
| `diag` | $3 \times 4 = 12$ | 26 |
| `spherical` | 3 | 17 |

$\ln 500 = 6.215$. For `full`, BIC is $4800 + 44 \times 6.215 = 5073$ and AIC is $4800 + 88 = 4888$. For `diag`, BIC is $4900 + 26 \times 6.215 = 5062$ and AIC is $4900 + 52 = 4952$. They disagree: BIC picks `diag`, AIC picks `full`, because BIC charges more for the 18 extra parameters.

## 8. Alarms

1. There are 50 faulty truffles, of which 45 are flagged, and 9950 good ones, of which 199 are flagged. That is 244 flags and a precision of $45 / 244 = 0.18$.
2. 500 faulty give 450 flags, and 9500 good give 190. Precision is $450 / 640 = 0.70$.
3. The test set was used to choose the threshold, so it no longer measures how the choice works on new data. Choose the threshold on validation data and report on a test set used once.

## 9. Survive the far point

```python
import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm

w, mu, sd = np.array([0.8, 0.2]), np.array([10.0, 14.0]), np.array([1.0, 2.0])
joint = w * norm.pdf(100, mu, sd)
with np.errstate(invalid="ignore"):
    print(joint, joint / joint.sum())


def responsibilities(x, w, mu, sd):
    log_joint = np.log(w) + norm.logpdf(np.asarray(x)[..., None], mu, sd)
    return np.exp(log_joint - logsumexp(log_joint, axis=-1, keepdims=True))


print(responsibilities(100, w, mu, sd))
print(responsibilities([12, -40], w, mu, sd).round(3))
```

```text
[0. 0.] [nan nan]
[0. 1.]
[[0.641 0.359]
 [0.    1.   ]]
```

Both densities are too small for the computer, so the direct formula is 0 divided by 0. At 100, component 2 wins, and it also wins at -40, on the other side of component 1's mean. Its standard deviation is larger, so its tails fall more slowly. Far from all the data the widest component takes everything, and its "100%" says nothing about whether the point is plausible.

## 10. EM with diagonal covariances

```python
import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm
from sklearn.mixture import GaussianMixture

rng = np.random.default_rng(4)
dark = rng.normal([11.0, 7.0], [0.6, 0.4], size=(200, 2))     # weight (g), height (mm)
milk = rng.normal([13.0, 9.5], [0.8, 0.9], size=(100, 2))
data = np.vstack([dark, milk])

w = np.array([0.5, 0.5])
mu = np.array([[11.0, 8.0], [13.0, 9.0]])
var = np.ones((2, 2))
for _ in range(200):
    log_joint = np.log(w) + norm.logpdf(data[:, None, :], mu, np.sqrt(var)).sum(axis=2)
    r = np.exp(log_joint - logsumexp(log_joint, axis=1, keepdims=True))
    Nk = r.sum(axis=0)
    w, mu = Nk / len(data), (r.T @ data) / Nk[:, None]
    var = np.array([(r[:, k, None] * (data - mu[k]) ** 2).sum(axis=0) / Nk[k] for k in range(2)]) + 1e-6

sk = GaussianMixture(2, covariance_type="diag", tol=1e-10, max_iter=200, weights_init=[0.5, 0.5],
                     means_init=[[11, 8], [13, 9]], precisions_init=np.ones((2, 2))).fit(data)
print("weights", w.round(3))
print("means\n", mu.round(2))
print("variances\n", var.round(2))
print(np.allclose(w, sk.weights_), np.allclose(mu, sk.means_), np.allclose(var, sk.covariances_))
```

```text
weights [0.662 0.338]
means
 [[11.03  7.  ]
 [12.92  9.48]]
variances
 [[0.4  0.15]
 [0.65 0.82]]
True True True
```

Without covariances the features are independent inside a component, so the log density is the sum of two one-dimensional log densities. The fitted values are close to the invented means (11, 7) and (13, 9.5) and variances (0.36, 0.16) and (0.64, 0.81).
