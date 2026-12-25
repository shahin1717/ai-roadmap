# Assignment: What Will the Hall Use Tomorrow?

A community sports hall buys its electricity a day ahead. The manager has 400 past days on record and asks you to predict the kilowatt hours (kWh) for a new day from four things she knows in advance: the forecast outdoor temperature, the opening hours, the expected number of visitors and what is booked. Plan on two to three hours. You need NumPy, pandas, scikit-learn and Matplotlib. Back to the [topic](README.md).

## The data

The data are invented. Save this as `hall_data.py`. The function contains the rule that made the data, so try not to study it until you have finished.

```python
import numpy as np
import pandas as pd


def make_days(n, seed):
    rng = np.random.default_rng(seed)
    temp = rng.uniform(-4, 32, n).round(1)
    event = rng.choice(["none", "training", "match"], n, p=[0.4, 0.4, 0.2])
    hours = rng.integers(8, 15, n) + np.where(event == "match", 2, 0)
    crowd = np.select([event == "match", event == "training"], [180, 60], 20)
    visitors = np.clip(crowd + 8 * (hours - 11) + rng.normal(0, 20, n), 0, None).round().astype(int)
    extra = np.select([event == "match", event == "training"], [55.0, 15.0], 0.0)
    kwh = (90 + 7 * np.maximum(14 - temp, 0) + 9 * np.maximum(temp - 19, 0)
           + 6 * hours + 0.25 * visitors + extra + rng.normal(0, 10, n)).round(1)
    return pd.DataFrame(dict(temp_c=temp, hours_open=hours, visitors=visitors, event=event, kwh=kwh))
```

Your data are `make_days(400, seed=41)`. The columns are `temp_c` (degrees Celsius), `hours_open`, `visitors`, `event` (`none`, `training` or `match`) and the target `kwh`.

## Tasks

1. **Split and look.** Keep 100 of the 400 days as a validation set (`train_test_split` with `test_size=100, random_state=0`). On the training days, report the mean and range of each column and the correlation of each numeric feature with `kwh`.
2. **Baseline and first model.** Report the validation RMSE of always predicting the training mean. Then fit a linear regression on all four features, with `event` one-hot encoded, and report its validation RMSE and $R^2$. Write down which feature you would be tempted to drop, and why.
3. **Residuals.** For the first model, plot the training residuals against the prediction and against each of the four features. Describe every shape you see.
4. **Repair.** Change or add columns until the residual plots look like level bands. Compare your candidates by validation RMSE, not by the checker.
5. **Explain.** For your final model, write one sentence per weight with its units. Say what the weight of `match` means, given that match days also have more visitors.
6. **Uncertainty.** Build a rough 95% prediction interval from the training residuals and report the share of validation days inside it.
7. **Limits.** The manager asks about a day at 40 degrees. What do you tell her?

## The checker

Save your final model as `model.py`. It must define one function:

```python
def fit_predict(train, new_days):
    """Fit on `train` (with the kwh column) and return one prediction per row of `new_days`."""
```

`new_days` has the same columns as `train` except `kwh`. Keep every step, including any added columns, inside the function. Save this as `check.py` in the same folder and run `python check.py`.

```python
import numpy as np

from hall_data import make_days
from model import fit_predict

train = make_days(400, seed=41)
new_days = make_days(1000, seed=2024)
truth = new_days.pop("kwh").to_numpy()

predictions = np.asarray(fit_predict(train.copy(), new_days.copy()), dtype=float)
if predictions.shape != truth.shape or not np.isfinite(predictions).all():
    raise SystemExit(f"expected {len(truth)} finite numbers, got shape {predictions.shape}")

rmse = np.sqrt(np.mean((truth - predictions) ** 2))
baseline = np.sqrt(np.mean((truth - train["kwh"].mean()) ** 2))
print(f"baseline RMSE {baseline:.1f} kWh, your RMSE {rmse:.1f} kWh")
if rmse <= 11.0:
    print("sharp: your model has the right shape")
elif rmse <= 15.0:
    print("pass: the main pattern is there, and the residuals still have something to say")
else:
    print("not yet: look at the residuals again")
```

The targets are **15 kWh or less** to pass and **11 kWh or less** for a sharp model. The noise in the data is about 10 kWh, so no model can be expected to do much better than that. A straight linear model on all four features does not pass.

## What to hand in

`model.py`, the checker's output, and a short notebook or report with the plots from task 3, your table of candidates with validation RMSE, and the answers to tasks 5 to 7.

## Stretch (optional)

- Refit the final model on 200 bootstrap resamples and report how much each weight moves. Which pair of features is harder to tell apart?
- Fit polynomials in temperature of degrees 1 to 8. Plot validation RMSE against degree, then ask each model about 40 degrees.
