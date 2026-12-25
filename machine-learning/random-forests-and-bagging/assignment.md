# Assignment: How Long Will the Visit Take?

A lift maintenance company plans its technicians' days. It wants a prediction of the minutes each service visit will take, from facts about the lift and readings taken before the visit. It is about to take over buildings full of lifts it has **never serviced**, and the planner asks a second question: how far off will your predictions typically be on those? Answer both, with a number for each. Plan on two to three hours. You need NumPy, pandas, scikit-learn and Matplotlib. Back to the [topic](README.md).

## The data

The data are invented. Save this as `lift_data.py`. The function contains the rule that made the data, so try not to study it until you have finished.

```python
import numpy as np
import pandas as pd


def make_visits(n_lifts, seed):
    rng = np.random.default_rng(seed)
    visits = rng.integers(14, 27, n_lifts)
    lift = np.repeat(np.arange(n_lifts), visits)
    n = len(lift)
    age = rng.uniform(1, 40, n_lifts).round(1)[lift]
    floors = rng.integers(3, 31, n_lifts)[lift]
    motor = rng.uniform(4, 30, n_lifts).round(2)[lift]
    door = rng.uniform(80, 140, n_lifts).round(1)[lift]
    quirk = rng.normal(0, 12, n_lifts)[lift]
    days = rng.integers(10, 200, n)
    trips = rng.integers(50, 900, n)
    codes = rng.poisson(1.5, n)
    vibration = rng.gamma(4, 0.5, n).round(2)
    minutes = (35 + 36 * ((days > 100) & (trips > 450)) + 32 * (vibration > 2.5) * (age > 20)
               + 7 * np.minimum(codes, 4) + 0.6 * floors + 0.03 * days + quirk + rng.normal(0, 5, n))
    return pd.DataFrame(dict(lift_id=1000 * seed + lift, age_years=age, floors=floors, motor_kw=motor,
                             door_cm=door, days_since_service=days, trips_per_day=trips,
                             fault_codes=codes, vibration=vibration, minutes=minutes.round(1)))
```

Your data are `make_visits(100, seed=41)`: about 2000 visits to 100 lifts.

| Column | Meaning |
|---|---|
| `lift_id` | which lift was visited |
| `age_years`, `floors`, `motor_kw`, `door_cm` | facts about the lift, the same at every visit |
| `days_since_service`, `trips_per_day`, `fault_codes`, `vibration` | readings for this visit |
| `minutes` | the target: how long the visit took |

## Tasks

1. **Look.** How many visits does each lift have? Plot `minutes` for ten lifts side by side (a box plot per lift). What do you notice?
2. **Baseline and linear model.** Report the RMSE of predicting the training mean and of a linear regression on the eight facts and readings.
3. **A forest, scored three ways.** Fit a `RandomForestRegressor` with default settings and report (a) its OOB RMSE, (b) its RMSE from shuffled 5-fold cross-validation and (c) its RMSE from 5-fold cross-validation that holds out whole lifts. Do the three agree? Explain what each one measures.
4. **Which number to tell the planner.** Choose a way to estimate the error on new lifts and defend it in two sentences.
5. **Improve.** Tune `max_features` and `min_samples_leaf`, or add columns, using your estimate from task 4. Try at least one other kind of model. Report every candidate, including the ones that lost.
6. **Importance.** Compare impurity importance with permutation importance, computed on lifts held out from training. Which columns look important only in one of the two, and why?
7. **The limit.** Part of each lift's behaviour cannot be predicted before the first visit. Using your results, say roughly how large that part is and what information would reduce it.

## The checker

Save your solution as `model.py`. It must define two functions:

```python
def fit_predict(train, new_visits):
    """Fit on `train` (with the minutes column) and return one prediction per row of `new_visits`."""


def estimate_rmse(train):
    """Using `train` only, return the RMSE you expect from fit_predict on lifts it has never seen."""
```

`new_visits` has the same columns as `train` except `minutes`, and none of its lifts appear in `train`. Keep every step, including any added columns, inside the functions. Save this as `check.py` in the same folder and run `python check.py`.

```python
import numpy as np

from lift_data import make_visits
from model import estimate_rmse, fit_predict

train = make_visits(100, seed=41)
new_visits = make_visits(500, seed=2024)
truth = new_visits.pop("minutes").to_numpy()

predictions = np.asarray(fit_predict(train.copy(), new_visits.copy()), dtype=float)
if predictions.shape != truth.shape or not np.isfinite(predictions).all():
    raise SystemExit(f"expected {len(truth)} finite numbers, got shape {predictions.shape}")
claimed = float(estimate_rmse(train.copy()))

rmse = np.sqrt(np.mean((truth - predictions) ** 2))
ratio = claimed / rmse
print(f"RMSE on 500 new lifts: {rmse:.1f} minutes")
print(f"your estimate:         {claimed:.1f} minutes ({ratio:.2f} of the measured value)")
print("accuracy:", "PASS" if rmse <= 17.8 else "not yet, the model misses too much")
if 0.9 <= ratio <= 1.2:
    print("honesty:  PASS")
else:
    print("honesty:  not yet, your estimate is too", "optimistic" if ratio < 0.9 else "pessimistic")
```

The two targets:

- **Accuracy:** RMSE of 17.8 minutes or less on the new lifts. Predicting the training mean gives about 26, and a linear model on the eight columns does not pass.
- **Honesty:** your estimate lies between 0.9 and 1.2 times the measured RMSE.

A sound solution gets about 14 to 16 minutes, and lower is possible. Do not tune your model against the checker: its lifts stand for the future.

## What to hand in

`model.py`, the checker's output, and a short notebook or report with your answers to tasks 1 to 7 and a table of every candidate with its estimated RMSE.

## Stretch (optional)

- Raise `min_samples_leaf` through 1, 5, 20 and 50. Plot the OOB RMSE and the whole-lift cross-validation RMSE against it. Why do the curves move towards each other?
- Suppose each new lift could be visited three times before you predict. How would you use those visits? Simulate it and measure the gain.
