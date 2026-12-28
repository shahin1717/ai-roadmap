# Assignment: Who Will Not Show Up?

A restaurant holds tables for bookings, and some guests never arrive. The owner wants a probability of no-show for each new booking, so that she can decide which ones to confirm by phone. Plan on three hours. You need NumPy, pandas, scikit-learn and Matplotlib. Back to the [topic](README.md).

## The data

The data are invented. Save this as `bookings.py`. The function contains the rule that made the data, so try not to study it until you have finished.

```python
import numpy as np
import pandas as pd


def make_bookings(n, seed):
    rng = np.random.default_rng(seed)
    lead = rng.integers(0, 61, n)
    party = rng.choice(np.arange(1, 11), n, p=[.05, .35, .12, .2, .08, .08, .04, .04, .02, .02])
    visits = rng.poisson(1.5, n)
    missed = rng.binomial(2, 0.08, n)
    hour = rng.integers(17, 23, n)
    channel = rng.choice(["phone", "web", "app"], n, p=[0.3, 0.45, 0.25])
    deposit = (rng.random(n) < 0.3).astype(int)
    rain = rng.beta(1, 2, n).round(2)
    score = (-3.2 + 2.2 * ((lead > 14) & (deposit == 0)) - 1.0 * deposit
             + 1.4 * (missed > 0) - 1.0 * (visits >= 3) * (missed == 0)
             + 2.0 * ((channel == "web") & (party >= 6))
             + 1.8 * ((rain > 0.6) & (hour >= 20))
             + 0.9 * ((channel == "app") & (visits == 0)))
    no_show = (rng.random(n) < 1 / (1 + np.exp(-score))).astype(int)
    rain = np.where(rng.random(n) < 0.1, np.nan, rain)
    return pd.DataFrame(dict(lead_days=lead, party=party, past_visits=visits, past_missed=missed,
                             hour=hour, channel=channel, deposit=deposit, rain_forecast=rain,
                             no_show=no_show))
```

Your data are `make_bookings(4000, seed=41)`.

| Column | Meaning |
|---|---|
| `lead_days` | days between booking and visit |
| `party` | number of guests |
| `past_visits`, `past_missed` | earlier visits and earlier no-shows of this guest |
| `hour` | hour of the table, 17 to 22 |
| `channel` | `phone`, `web` or `app` |
| `deposit` | 1 if a deposit was paid |
| `rain_forecast` | chance of rain on the day; sometimes missing |
| `no_show` | target: 1 if the guests did not arrive |

## Tasks

1. **Split and look.** Set aside a validation set, stratified on the target. Report the share of no-shows overall and by channel, deposit and party size.
2. **Baselines.** Report the validation log loss of giving every booking the training share, and of a logistic regression on the columns as they are (with `channel` one-hot encoded and missing rain filled).
3. **Boosting with defaults.** Fit `HistGradientBoostingClassifier` with its defaults. Report training and validation log loss and explain the difference.
4. **Control it.** Plot validation log loss against the number of rounds for at least two learning rates (refit with different `max_iter`, or use `staged_predict_proba`). Then choose learning rate, tree size and number of rounds with validation data, early stopping or cross-validation. Keep a table of what you tried.
5. **A second opinion.** Fit a random forest with a sensible `min_samples_leaf` and compare log loss on the same validation set.
6. **Trust the numbers.** Draw a [calibration curve](../logistic-regression-and-naive-bayes/README.md#9-two-ways-to-model-and-whether-to-believe-them) for your final model on validation data. What happens to the curve and the log loss if you add `class_weight="balanced"`?
7. **Decide.** A phone call costs the restaurant 1 unit of staff time. An empty table that nobody was warned about costs 6, and assume a call prevents that loss. From what probability on should she call? How many of 100 bookings is that?

## The checker

Save your final model as `model.py`. It must define one function:

```python
def predict_proba(train, new_bookings):
    """Fit on `train` (with the no_show column) and return P(no-show) for each row of `new_bookings`."""
```

`new_bookings` has the same columns as `train` except `no_show`. Keep every step, including encoding and any tuning, inside the function. Save this as `check.py` in the same folder and run `python check.py`.

```python
import numpy as np
from sklearn.metrics import log_loss

from bookings import make_bookings
from model import predict_proba

train = make_bookings(4000, seed=41)
new_bookings = make_bookings(20000, seed=2025)
truth = new_bookings.pop("no_show").to_numpy()

p = np.asarray(predict_proba(train.copy(), new_bookings.copy()), dtype=float)
if p.shape != truth.shape or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
    raise SystemExit(f"expected {len(truth)} probabilities between 0 and 1, got shape {p.shape}")

share = train["no_show"].mean()
loss = log_loss(truth, p)
print(f"baseline log loss {log_loss(truth, np.full(len(truth), share)):.4f}, yours {loss:.4f}")
print(f"mean probability you gave {p.mean():.3f}, share of no-shows in training {share:.3f}")
if loss <= 0.403:
    print("sharp: the model has found most of the pattern")
elif loss <= 0.420:
    print("pass: a good part of the pattern is there; there is more to find")
else:
    print("not yet: compare training and validation loss, and look at the mean probability")
```

The targets are a log loss of **0.420 or less** to pass and **0.403 or less** for a sharp model. Lower is better. The outcome of a booking is partly chance: even the true probabilities would score about 0.38. A logistic regression on the raw columns does not pass, and neither do boosted trees with untouched histogram defaults.

## What to hand in

`model.py`, the checker's output, and a short notebook or report with the plots from tasks 4 and 6, your table from task 4, and the answers to tasks 3 and 7.

## Stretch (optional)

- A logistic regression can pass if you build the right columns. Use what your boosted model suggests (try predictions over a grid of two features) and see how close you get.
- Add `monotonic_cst` for features where you are sure of the direction. Does the validation loss change?
- Look at the mistakes: which bookings get a low probability and still do not show up?
