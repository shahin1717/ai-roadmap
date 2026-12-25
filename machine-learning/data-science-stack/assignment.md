# Assignment: A Season at the Pottery Studio

A small pottery studio runs evening and weekend sessions. The owner has three files and wants to know what earns money, who turns up, and whether the number of bookings for a session can be predicted before it is announced. You will answer with pandas and scikit-learn and check your numbers with a script. Plan on two to three hours. Back to the [topic](README.md).

## The data

The data are invented. Save this as `make_studio.py` in an empty folder and run `python make_studio.py`.

```python
"""Create the invented pottery-studio data as three CSV files in studio_data/."""
from pathlib import Path

import numpy as np
import pandas as pd


def make_studio(folder="studio_data", seed=21):
    rng = np.random.default_rng(seed)
    folder = Path(folder)
    folder.mkdir(exist_ok=True)

    member_ids = np.arange(1, 81)
    levels = rng.choice(["beginner", "regular", "advanced"], 80, p=[0.5, 0.35, 0.15])
    joined = pd.Timestamp("2030-01-01") + pd.to_timedelta(rng.integers(0, 365, 80), "D")
    members = pd.DataFrame({"member_id": member_ids, "level": levels, "joined": joined})

    n = 120
    offsets = np.sort(rng.integers(0, 84, n))
    date = pd.Series(pd.Timestamp("2031-01-06") + pd.to_timedelta(offsets, "D"))
    hour = rng.choice([10, 14, 18], n)
    technique = rng.choice(["wheel", "handbuilding", "glazing"], n)
    info = pd.DataFrame({"base": [30, 24, 18], "seats": [6, 10, 8], "pull": [1.5, 0.0, -1.0]},
                        index=["wheel", "handbuilding", "glazing"]).loc[technique]
    price = info["base"].to_numpy() + rng.choice([0, 2, 4], n)
    sessions = pd.DataFrame({
        "session_id": np.arange(1, n + 1), "date": date, "hour": hour,
        "technique": technique, "price": price, "seats": info["seats"].to_numpy(),
    })

    demand = (2.5 + 3.0 * (date.dt.dayofweek >= 5) + 1.5 * (hour == 18)
              + info["pull"].to_numpy() - 0.1 * (price - 24))
    count = np.minimum(rng.poisson(np.clip(demand, 0.2, None)), sessions["seats"])

    attend_rate = {"beginner": 0.72, "regular": 0.84, "advanced": 0.94}
    rows = []
    for session_id, booked in zip(sessions["session_id"], count):
        for member in rng.choice(member_ids, booked, replace=False):
            rate = attend_rate[levels[member - 1]]
            if rng.random() < 0.04:                       # a walk-in who is not a member
                member, rate = rng.integers(901, 906), 0.6
            days_ahead = float(rng.integers(0, 31)) if rng.random() >= 0.05 else np.nan
            rows.append((len(rows) + 1, int(member), int(session_id), days_ahead,
                         int(rng.random() < rate)))
    bookings = pd.DataFrame(rows, columns=["booking_id", "member_id", "session_id",
                                           "days_ahead", "attended"])

    for name, table in [("members", members), ("sessions", sessions), ("bookings", bookings)]:
        table.to_csv(folder / f"{name}.csv", index=False)


if __name__ == "__main__":
    make_studio()
    print("wrote studio_data/")
```

| File | One row per | Columns |
|---|---|---|
| `members.csv` | registered member | `member_id`, `level`, `joined` |
| `sessions.csv` | session offered | `session_id`, `date`, `hour`, `technique`, `price`, `seats` |
| `bookings.csv` | booked seat | `booking_id`, `member_id`, `session_id`, `days_ahead`, `attended` |

A person pays the session price when booking, whether or not they attend. `attended` is 1 or 0. Some bookings come from walk-ins whose id is not in `members.csv`.

## Look first

Before computing anything, load the three files and use `head`, `info`, `describe`, `value_counts` and `isna`. Write down which columns can be joined, which values are missing, and which joins could lose rows.

## Your task

Write `studio.py` with a function `analyse(folder)` that reads the three files from `folder` and returns a dictionary with exactly these keys.

| Key | Value |
|---|---|
| `unknown_member_bookings` | number of bookings whose `member_id` is not a registered member |
| `missing_days_ahead` | number of bookings with no `days_ahead` |
| `empty_sessions` | sorted list of `session_id` values with no booking |
| `revenue_by_technique` | dictionary from technique to the total price of its bookings, walk-ins included |
| `mean_fill_rate` | mean over **all** sessions of bookings divided by seats |
| `busiest_weekday` | name of the weekday (`"Monday"` and so on) on which sessions received most bookings in total |
| `attendance_by_level` | dictionary from level to the share of that level's bookings that were attended, registered members only |
| `top_member` | registered member with the most attended bookings; if several tie, the smallest `member_id` |
| `baseline_r2` | test score of `DummyRegressor` in the experiment below |
| `model_r2` | test score of your pipeline in the experiment below |

Pass `validate` to every `merge`.

### The experiment

1. Build a table with one row per session, sorted by `session_id`, with the number of bookings (0 for empty sessions) as the target.
2. Use the features `technique`, `weekday` (the day name), `hour` and `price`.
3. Split with `train_test_split(X, y, test_size=0.25, random_state=0)`.
4. Fit a `Pipeline`: a `ColumnTransformer` that one-hot encodes `technique` and `weekday` and standardises `hour` and `price`, followed by `LinearRegression`.
5. Fit `DummyRegressor()` on the same training data.

## Check your work

Save this as `check_studio.py` next to your files and run `python check_studio.py`. It contains the target numbers, so write your own code before reading it.

```python
"""Compare the results of analyse() in studio.py with the target numbers."""
import math

import pandas as pd

from studio import analyse

EXPECTED = {
    "unknown_member_bookings": 22,
    "missing_days_ahead": 18,
    "empty_sessions": [11, 32, 59, 84, 87],
    "revenue_by_technique": {"glazing": 3090, "handbuilding": 4376, "wheel": 4234},
    "mean_fill_rate": 0.4869,
    "busiest_weekday": "Sunday",
    "attendance_by_level": {"advanced": 0.8966, "beginner": 0.7364, "regular": 0.828},
    "top_member": 50,
    "baseline_r2": -0.0261,
    "model_r2": 0.3954,
}


def matches(got, want):
    if isinstance(want, dict):
        got = dict(got)
        return got.keys() == want.keys() and all(matches(got[k], v) for k, v in want.items())
    if isinstance(want, list):
        return list(got) == want
    if isinstance(want, float):
        return math.isclose(got, want, abs_tol=0.001)
    return got == want


bookings = pd.read_csv("studio_data/bookings.csv")
if (len(bookings), bookings["member_id"].sum()) != (457, 37933):
    raise SystemExit("Your studio_data differs from the reference data. Run make_studio.py "
                     "unchanged; a different NumPy version can also change random numbers.")

results = analyse("studio_data")
passed = 0
for key, want in EXPECTED.items():
    if key not in results:
        print(f"MISSING {key}")
        continue
    ok = matches(results[key], want)
    passed += ok
    print(f"{'ok     ' if ok else 'WRONG  '} {key}" + ("" if ok else f": got {results[key]!r}"))
print(f"{passed} of {len(EXPECTED)} correct")
```

If a number is off, print the row count after each merge and compare it with what you expected. An inner join where you needed a left join, or a session with no bookings that disappeared, explains most differences.

## What to hand in

- `studio.py`, passing all ten checks.
- `bookings_by_weekday.png`: a bar chart of total bookings per weekday, days in calendar order, with a title and labelled axes.
- A short note that answers these:
  1. Which technique earns most, and which has the most bookings per session? Are they the same?
  2. The attendance shares differ by level. What would you want to know before telling the owner that experience makes people reliable?
  3. How much better than the baseline is the model, and what could the studio do with a prediction that is this rough?
  4. Why would `days_ahead` and `attended` be unusable as features for a session that has not been announced yet?

## Stretch (optional)

- Write `WeekdayMean`, your own regressor that predicts the mean number of bookings of the session's weekday, and add its score to the comparison.
- Add a feature `weekend` to the pipeline and see whether the score changes. Explain what you find.
