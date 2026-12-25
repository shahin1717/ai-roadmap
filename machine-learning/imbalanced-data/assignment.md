# Assignment: Which Heat Pumps Get a Visit?

A company looks after home heat pumps. Each month it has readings from every unit, and it wants to send a technician to the ones likely to break down in the following month. A visit costs 1 unit. A breakdown that nobody saw coming costs 25 units. You have 8,000 past pump-months, and only a few of them ended in a breakdown. Plan on two to three hours. You need NumPy, pandas, scikit-learn and Matplotlib. Back to the [topic](README.md).

## The data

The data are invented. Save this as `pump_data.py`. The function contains the rule that made the data, so try not to study it until you have finished.

```python
import numpy as np
import pandas as pd


def make_pumps(n, seed):
    rng = np.random.default_rng(seed)
    age = rng.uniform(0, 15, n).round(1)
    starts = rng.gamma(6, 1.5, n).round(1)
    pressure = rng.normal(9, 1.0, n).round(2)
    drop = rng.normal(5, 0.8, n).round(2)
    z = (-7.0 + 0.17 * age + 0.22 * (starts - 9) - 1.3 * (drop - 5)
         + 0.55 * (pressure - 9) ** 2)
    fail = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return pd.DataFrame(dict(age_years=age, starts_per_day=starts, pressure_bar=pressure,
                             temp_drop_c=drop, failed=fail))
```

Your data are `make_pumps(8000, seed=17)`.

| Column | Meaning |
|---|---|
| `age_years` | age of the unit |
| `starts_per_day` | how often the compressor switches on per day, on average |
| `pressure_bar` | refrigerant pressure |
| `temp_drop_c` | how much the unit cools the water on the cold side, in degrees |
| `failed` | target: 1 if it broke down in the following month |

## Tasks

1. **Count.** How many breakdowns are there, and what share of rows is that? Which metrics will you report, and what would a random guesser score on each? Give the cost per 1,000 pumps of visiting nobody and of visiting everybody.
2. **Plain model.** Fit logistic regression in a pipeline with scaling. Using stratified out-of-fold probabilities, report average precision and, at threshold 0.5, precision, recall and cost. Plot cost against threshold and mark the best one.
3. **Compare remedies.** Compare at least four recipes, including a tuned threshold on the plain model, class weights, and one kind of resampling done inside the folds. Repeat with ten different fold seeds and report the mean and the range of each cost. Say what you can and cannot conclude.
4. **Probabilities.** Take one recipe that used weights or resampling. Report its mean predicted probability before and after the correction, next to the real share of breakdowns.
5. **Do better.** For each feature, cut the values into ten groups with `pd.qcut` and plot the share of breakdowns in each group. Use what you see to give the model something it could not express before.
6. **Advise.** In a few sentences, tell the service manager how many visits per 1,000 pumps your rule needs, what share of breakdowns it should catch, and what changes if a visit becomes three times as expensive.

## The checker

Save your final rule as `model.py`. It must define one function:

```python
def flag_pumps(train, new_pumps):
    """Fit on `train` (with the failed column). Return 1 (visit) or 0 for each row of `new_pumps`."""
```

`new_pumps` has the same columns as `train` except `failed`. Keep every step inside the function, including the choice of threshold. Save this as `check.py` in the same folder and run `python check.py`.

```python
import numpy as np

from model import flag_pumps
from pump_data import make_pumps

train = make_pumps(8000, seed=17)
new_pumps = make_pumps(100_000, seed=2027)
failed = new_pumps.pop("failed").to_numpy()

flags = np.asarray(flag_pumps(train.copy(), new_pumps.copy()))
if flags.shape != failed.shape or not np.isin(flags, [0, 1]).all():
    raise SystemExit(f"expected {len(failed)} values that are 0 or 1, got shape {flags.shape}")


def cost_per_1000(visit):
    missed = ((failed == 1) & (visit == 0)).sum()
    wasted = ((failed == 0) & (visit == 1)).sum()
    return (25 * missed + wasted) / len(failed) * 1000


cost = cost_per_1000(flags)
print(f"visit nobody {cost_per_1000(flags * 0):.0f}, visit everybody {cost_per_1000(flags * 0 + 1):.0f}")
print(f"your rule: cost {cost:.0f} per 1000 pumps, {1000 * flags.mean():.0f} visits, "
      f"{flags[failed == 1].mean():.0%} of breakdowns caught")
if cost <= 320:
    print("sharp: you handled the rare class and found the shape in the data")
elif cost <= 440:
    print("pass: the rare class is handled; some breakdowns follow a pattern your model cannot draw")
else:
    print("not yet: check how you choose the threshold, and on what data")
```

The targets are a cost of **440 or lower** to pass and **320 or lower** for a sharp model. A sound way of handling the rare class passes with a plain logistic regression. The sharp level needs a better model as well.

## What to hand in

`model.py`, the checker's output, and a short notebook or report with the plots, your table from task 3 and the answers to tasks 1, 4 and 6.

## Stretch (optional)

- Rerun task 3 with `make_pumps(2000, seed=17)`. How do the ranges change, and why?
- Write SMOTE yourself for this table. Explain why the features must be scaled first.
- Put a 95% interval on your final cost with a [bootstrap](../../math/probability-and-statistics/hypothesis-testing-and-confidence-intervals/README.md#10-testing-by-simulation) of the fresh rows.
