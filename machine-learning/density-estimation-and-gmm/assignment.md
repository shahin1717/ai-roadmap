# Assignment: Should the Machine Take This Token?

An arcade sells brass tokens in three sizes. A customer drops one into a machine, three sensors measure it, and the machine must accept or reject it at once. Nobody can list every kind of fake that may turn up, so you build the rule from genuine tokens only. The arcade accepts that **at most 1 genuine token in 100** is rejected. Plan on two to three hours. You need NumPy, pandas, scikit-learn and Matplotlib. Back to the [topic](README.md).

## The data

The data are invented. Save this as `tokens.py`. The file also contains the fakes that the checker uses, so do not read `make_fakes` until you have finished.

```python
import numpy as np
import pandas as pd

SIZES = np.array([[20.0, 1.60], [23.0, 1.90], [26.0, 2.20]])      # diameter and thickness in mm


def mass_of(diameter, thickness):
    return 8.5 * np.pi / 4 * (diameter / 10) ** 2 * (thickness / 10)    # grams of brass


def make_genuine(n, rng):
    kind = rng.choice(3, size=n, p=[0.5, 0.3, 0.2])
    wear = rng.gamma(2.0, 0.5, size=n)
    diameter = SIZES[kind, 0] - 0.08 * wear + rng.normal(0, 0.08, n)
    thickness = SIZES[kind, 1] - 0.04 * wear + rng.normal(0, 0.03, n)
    mass = mass_of(diameter, thickness) + rng.normal(0, 0.07, n)
    return np.column_stack([diameter, thickness, mass])


def make_fakes(n, rng):
    """Four kinds of fake, in equal numbers."""
    m = n // 4
    real = make_genuine(3 * m, rng)
    drilled, plated, thin = real[:m].copy(), real[m:2 * m].copy(), real[2 * m:].copy()
    drilled[:, 2] *= rng.uniform(0.90, 0.95, m)                   # washer with a filled hole
    plated[:, 2] *= rng.uniform(1.05, 1.10, m)                    # heavier metal inside
    thin[:, 1] -= rng.uniform(0.08, 0.18, m)                      # ground down
    thin[:, 2] = mass_of(thin[:, 0], thin[:, 1])
    d = rng.choice([20.6, 22.3, 25.3], n - 3 * m) + rng.normal(0, 0.15, n - 3 * m)
    t = 1.60 + (d - 20) * 0.1 + rng.normal(0, 0.05, len(d))
    foreign = np.column_stack([d, t, mass_of(d, t)])              # another arcade's token
    return np.vstack([drilled, plated, thin, foreign])


def table(values):
    return pd.DataFrame(np.round(values, 2), columns=["diameter_mm", "thickness_mm", "mass_g"])


def genuine_tokens(n=3000, seed=8):
    return table(make_genuine(n, np.random.default_rng(seed)))


def mixed_tokens(n_genuine, n_fake, seed):
    rng = np.random.default_rng(seed)
    data = table(np.vstack([make_genuine(n_genuine, rng), make_fakes(n_fake, rng)]))
    return data, np.repeat([False, True], [n_genuine, n_fake])
```

You have two things:

- `genuine_tokens()`: 3000 tokens that a person has verified as genuine. Fit and set the threshold with these.
- `mixed_tokens(1000, 100, seed=1)`: a tray of 1100 tokens checked by hand, with `True` for the fakes. Open it only in task 6.

## Tasks

1. **Look.** Plot the three pairs of measurements for the genuine tokens. How many groups do you see, and how do the measurements move together inside a group?
2. **Baselines.** Reject a token when any one measurement is far from the median, measured in standard deviations. Then fit a single Gaussian. What does each draw as "ordinary", and where is it too generous?
3. **A better density.** Fit Gaussian mixtures and compare covariance types and numbers of components with BIC and with held-out log-likelihood. Fit a KDE with the bandwidth chosen by cross-validation. Think about whether to standardize.
4. **Threshold.** Set each model's threshold for 1% false rejects using genuine tokens that were not used for fitting. Hold out at least 1000, or use cross-fitting: score each of five folds with a model fitted on the other four. With fewer tokens the 1% point is too noisy.
5. **Spread.** Repeat tasks 3 and 4 with 10 different split seeds. Report the mean and range of the false reject share on fresh genuine tokens, `genuine_tokens(20000, seed=99)`.
6. **The tray.** Fix your final model and threshold. Then score the tray once and report recall, precision and the false reject share. Plot the fakes that got through.
7. **The decision.** Suppose 1 token in 1000 put into the real machines is fake. Using your recall and false reject share, what part of the rejected tokens would be fakes? Would you still reject at 1%, and what would you tell the manager that it costs?
8. **Sample.** Draw 3000 tokens from your mixture and plot them next to the real ones. Name one thing the model gets right and one it does not.

## The checker

Your final model goes in a file of its own, with one function. Save this as `model.py` and write the body:

```python
def build(genuine):
    """Fit on a table of genuine tokens. Return reject(tokens) -> boolean array, True = reject."""
    raise NotImplementedError
```

Save this as `check.py` in the same folder and run `python check.py`.

```python
import numpy as np

from model import build
from tokens import genuine_tokens, mixed_tokens

reject = build(genuine_tokens())
tokens, fake = mixed_tokens(4000, 1000, seed=2025)
decision = np.asarray(reject(tokens))
if decision.shape != fake.shape or decision.dtype != bool:
    raise SystemExit("reject(tokens) must return one True or False per row")

false_rejects = decision[~fake].mean()
caught = decision[fake].mean()
print(f"genuine rejected {false_rejects:.1%}, fakes caught {caught:.1%}")
if false_rejects > 0.019:
    print("not yet: too many honest customers are turned away; check how the threshold was set")
elif caught >= 0.77:
    print("sharp: the model knows the shape of a genuine token")
elif caught >= 0.60:
    print("pass: most fakes are stopped")
else:
    print("not yet: the model calls too much of the space ordinary")
```

To pass, reject at most **1.9%** of new genuine tokens (the 1% goal plus room for sampling noise) and catch at least **60%** of the fakes. At **77%** the rule is sharp. Some fakes overlap with worn genuine tokens, so nothing comes close to 100%.

## What to hand in

`model.py`, the checker's output, and a short notebook or report with your plots, the comparison from tasks 2 to 5, the tray results and your answer to task 7.

## Stretch (optional)

- Make a new feature from what you know about metal: a solid disc's mass grows with diameter squared times thickness. Does it help?
- Split the tokens into the three sizes (with your mixture or `KMeans`) and give each size its own model and threshold. What happens to the rarest size?
