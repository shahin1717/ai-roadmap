# Assignment: when will the van be ready?

A delivery company charges its 40 electric vans at chargers of different strength, and the dispatcher needs to know how many minutes a charging session will take when a van is plugged in. Your job is to turn what the dispatcher knows about charging into features, so that a simple model can predict the time. Plan on two to three hours. You need NumPy, pandas, scikit-learn and Matplotlib. Back to the [topic](README.md).

## What the dispatcher tells you

- A session fills the battery from a start percentage to a target percentage.
- The charger offers some power, and each van accepts at most its own maximum. The smaller of the two is what flows.
- Plugging in and finishing up add a few minutes to every session.
- Batteries take longer in the cold of the early morning than in the afternoon.
- The vans have aged differently. Some are reliably slower than others, for reasons nobody has written down.

## The data

The data are invented. Save this as `van_data.py`. The function contains the rule that made the data, so try not to study it until you have finished.

```python
import numpy as np
import pandas as pd


def make_sessions(n, seed, first_day="2026-01-05", days=180):
    fleet = np.random.default_rng(7)                      # the same 40 vans every time
    battery = fleet.choice([40, 60, 80], 40)
    van_max = fleet.choice([11, 22, 50], 40, p=[0.4, 0.3, 0.3])
    wear = fleet.uniform(1.0, 1.3, 40)

    rng = np.random.default_rng(seed)
    van = rng.integers(0, 40, n)
    minute = np.sort(rng.integers(0, days * 24 * 60, n))
    plugged = pd.Timestamp(first_day) + pd.to_timedelta(minute, unit="min")
    charger = rng.choice([7.4, 11.0, 22.0, 50.0], n, p=[0.2, 0.3, 0.3, 0.2])
    start = rng.integers(5, 61, n)
    target = np.minimum(start + rng.integers(15, 61, n), 100)
    energy = battery[van] * (target - start) / 100
    cold = 1 + 0.15 * np.cos(2 * np.pi * (plugged.hour.to_numpy() - 4) / 24)
    hours = energy / np.minimum(charger, van_max[van]) * wear[van] * cold
    minutes = 4 + 60 * hours * np.exp(rng.normal(0, 0.04, n))
    return pd.DataFrame(dict(van=[f"van{v:02d}" for v in van], plugged_at=plugged, charger_kw=charger,
                             van_max_kw=van_max[van], battery_kwh=battery[van], start_pct=start,
                             target_pct=target, minutes=minutes.round(1)))
```

Your data are `make_sessions(1200, seed=17)`: six months of sessions, sorted by time. The columns are `van`, `plugged_at`, `charger_kw`, `van_max_kw`, `battery_kwh` (kilowatt hours, kWh), `start_pct`, `target_pct` and the target `minutes`.

## Tasks

1. **Split by time.** Fit on sessions plugged in before 1 May 2026 and validate on the rest. Say in one sentence why a random split would be a worse imitation of the real task.
2. **Raw columns.** Report the validation RMSE of the training mean, and of a linear regression on the five numeric raw columns.
3. **Build features.** Use the dispatcher's five statements. Think about what is added, what is divided, what repeats over a day and what belongs to one van. Add one group of features at a time.
4. **Check each feature.** For every group, report the validation RMSE with and without it in a table.
5. **The van's history.** If you summarise a van's past sessions, use only sessions that happened before the one you predict. Show the few lines that do this, and say what a session of a van with no history gets.
6. **Residuals.** Plot the residuals of your final model against the plug-in hour and against the predicted minutes. Describe what is left.
7. **Scaling.** Would your final model's predictions change if you standardized its features? Answer first, then check.

## The checker

Save your final model as `model.py`. It must define one function:

```python
def fit_predict(train, new_sessions):
    """Fit on `train` (with the minutes column) and return one prediction per row of `new_sessions`."""
```

`new_sessions` has the same columns as `train` except `minutes`, and every one of its sessions is later than all of `train`, for the same 40 vans. Keep every step, including the feature building, inside the function or in helpers that it calls. Save this as `check.py` in the same folder and run `python check.py`.

```python
import numpy as np

from model import fit_predict
from van_data import make_sessions

train = make_sessions(1200, seed=17)
new_sessions = make_sessions(1000, seed=2027, first_day="2026-07-06", days=60)
truth = new_sessions.pop("minutes").to_numpy()

predictions = np.asarray(fit_predict(train.copy(), new_sessions.copy()), dtype=float)
if predictions.shape != truth.shape or not np.isfinite(predictions).all():
    raise SystemExit(f"expected {len(truth)} finite numbers, got shape {predictions.shape}")

rmse = np.sqrt(np.mean((truth - predictions) ** 2))
baseline = np.sqrt(np.mean((truth - train["minutes"].mean()) ** 2))
print(f"baseline RMSE {baseline:.1f} min, your RMSE {rmse:.1f} min")
if rmse <= 10.5:
    print("pass: your features capture how charging works")
elif rmse <= 15.0:
    print("close: a good part of the dispatcher's knowledge is still missing")
else:
    print("not yet: check which of the five statements your features use")
```

The target is an RMSE of **10.5 minutes or less**. A linear regression on the raw numeric columns is far above 15, and more flexible models fed the raw columns do not reach the target either. The noise in the data puts the limit near 7 minutes.

## What to hand in

`model.py`, the checker's output, and a short notebook or report with your table from task 4, the lines from task 5, the plots from task 6 and your answers to tasks 1 and 7.

## Stretch (optional)

- Solve it a second way. If your first model used a summary of each van's history, give each van its own slope with one-hot columns, or the other way round.
- Model the logarithm of the minutes with `TransformedTargetRegressor` and compare.
- Simulate a new van by removing one van's rows from `train`. What does your model predict for it, and is that sensible?
