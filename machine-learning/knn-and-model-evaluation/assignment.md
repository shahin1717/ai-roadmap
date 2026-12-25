# Assignment: Spot Faulty Rental Scooters

A rental company wants to take scooters off the street before they fail. After each ride it logs a few measurements, and the workshop has recorded which scooters turned out to be faulty. A colleague has written a detector and reports almost perfect accuracy. Find out what is wrong with that number, build a detector that holds up on scooters it has never seen, and say honestly how good it is. All data are invented. Plan on two to three hours. You need NumPy, pandas and scikit-learn. Back to the [topic](README.md).

## The data

Save this as `scooters.py` in an empty folder.

```python
"""Invented ride logs from a fleet of rental scooters."""
import numpy as np
import pandas as pd

def make_rides(n_scooters, seed):
    rng = np.random.default_rng(seed)
    scooter = np.repeat(np.arange(n_scooters), rng.integers(6, 15, n_scooters))
    n = len(scooter)
    faulty = rng.random(n_scooters) < 0.12          # one inspection result per scooter

    def per_ride(mean, between, within, shift):
        own = rng.normal(mean, between, n_scooters) + shift * faulty
        return own[scooter] + rng.normal(0, within, n)

    return pd.DataFrame({
        "scooter_id": scooter,
        "odometer_km": per_ride(1500, 600, 15, 0),
        "vibration": per_ride(3.0, 0.5, 0.2, 0.9),
        "battery_drop": per_ride(14.0, 2.0, 0.8, 2.6),
        "motor_temp": per_ride(45.0, 4.0, 1.2, 4.0),
        "ride_minutes": rng.gamma(3.0, 4.0, n),
        "workshop_minutes": (faulty * rng.gamma(4.0, 8.0, n_scooters))[scooter],
        "faulty": faulty.astype(int)[scooter],
    })
```

Each row is one ride. `faulty` is the target, and it belongs to the scooter, so all rides of one scooter share it. `workshop_minutes` is the time the workshop spent on that scooter after inspecting it. All other columns are recorded during the ride. A missed faulty ride costs 8, and a false alarm costs 1.

## The colleague's script

Save this as `flawed.py` beside it and run it.

```python
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from scooters import make_rides

rides = make_rides(1000, seed=5)
X = StandardScaler().fit_transform(rides.drop(columns=["scooter_id", "faulty"]))
y = rides["faulty"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)

scores = {k: KNeighborsClassifier(k).fit(X_train, y_train).score(X_test, y_test)
          for k in [1, 3, 5, 9, 15]}
best = max(scores, key=scores.get)
print(f"best k = {best}, accuracy = {scores[best]:.3f}. Ready to ship!")
```

It prints:

```text
best k = 1, accuracy = 1.000. Ready to ship!
```

## Your tasks

**1. Review.** List every problem you can find in `flawed.py` and in its claim, with one sentence on why each matters. Look at the columns, the order of the steps, the split, the choice of $k$, the metric and the missing comparison. There are at least five.

**2. Measure the inflation.** Using 5 folds (`shuffle=True`, `random_state=0`), $k = 15$, a pipeline with `StandardScaler`, and `scoring="average_precision"`, cross-validate three times:

1. all columns except `scooter_id` and `faulty`, with `StratifiedKFold`;
2. the same without `workshop_minutes`;
3. the same as step 2 with `StratifiedGroupKFold`, grouped by `scooter_id`.

Your scores should be close to 0.999, 0.81 and 0.71. Explain each drop. Small differences between library versions are normal.

**3. Build the detector.** Save it as `detector.py` with one function, `build(train)`. It receives the ride table from `make_rides` and returns two things: a function that takes a table of new rides and returns an array of 0s and 1s (1 means take the scooter off the street), and your estimate of the cost per 1000 rides on new scooters. Inside `build`:

- set aside a quarter of the **scooters** as a test set before doing anything else;
- choose your features and $k$ by group cross-validation on the rest;
- choose the threshold from out-of-fold scores, using the costs above;
- score the test scooters once, and return that cost as the estimate.

**4. Report.** In a few sentences, give the cost per 1000 rides next to the costs of flagging nothing and of flagging everything, the precision and recall on the test scooters, and two reasons why the real fleet might do worse.

## Check your work

Save this as `check.py` in the same folder and run `python check.py`. It builds your detector and then tries it on 4000 new scooters. For those rides `workshop_minutes` is zero, because no one has inspected them yet.

```python
"""Try your detector on a fleet it has never seen."""
import numpy as np

from detector import build
from scooters import make_rides

def cost_per_1000(actual, flag):
    missed = ((actual == 1) & (flag == 0)).sum()
    false_alarms = ((actual == 0) & (flag == 1)).sum()
    return 1000 * (8 * missed + false_alarms) / len(actual)

train = make_rides(1000, seed=5)
flag_rides, estimate = build(train.copy())

fresh = make_rides(4000, seed=2024)
actual = fresh.pop("faulty").to_numpy()
fresh["workshop_minutes"] = 0.0      # unknown until after the inspection
flag = np.asarray(flag_rides(fresh))

cost = cost_per_1000(actual, flag)
lazy = min(cost_per_1000(actual, np.zeros_like(actual)),
           cost_per_1000(actual, np.ones_like(actual)))
print(f"your estimate {estimate:.0f}   on the new fleet {cost:.0f}   best trivial rule {lazy:.0f}")
print("PASS" if cost <= 0.5 * lazy else "FAIL", "cost is at most half that of the trivial rule")
print("PASS" if abs(estimate - cost) <= 0.4 * cost else "FAIL",
      "estimate is within 40% of the new-fleet cost")
```

A sound solution passes both lines. The reference solution printed this:

```text
your estimate 190   on the new fleet 239   best trivial rule 876
PASS cost is at most half that of the trivial rule
PASS estimate is within 40% of the new-fleet cost
```

Your numbers will differ. The estimate comes from about 250 test scooters, only some of them faulty, so it is noisy, and a clean procedure can occasionally fall outside the 40% band. A detector that relies on `workshop_minutes` fails both lines. Passing does not prove that your procedure is free of leaks, so check it against your list from task 1.

## Optional

- Score each scooter instead of each ride, for example by averaging the scores of its rides. How do cost and recall change?
- Add `odometer_km` to the features. Compare random and group cross-validation again, with $k = 1$, and explain what the odometer lets the model do.
- Bootstrap the test **scooters** (not rides) to get an interval for your cost estimate. Why resample scooters?
