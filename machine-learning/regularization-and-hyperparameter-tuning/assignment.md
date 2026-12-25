# Assignment: Power Bill at the Ice Rink

An ice rink logs 60 readings a day and wants to predict its electricity use in kWh, so that an unusual day stands out. You have 90 days of history. Build the best penalized linear model you can, report honestly how well it should do, and then check it on days it has never seen. Plan on two to three hours. You need NumPy, scikit-learn and Matplotlib. Back to the [topic](README.md).

All data are invented.

## The data

The columns are 10 outdoor air thermometers, 6 ice surface thermometers, 4 door counters and 40 other logged values in mixed units. Save this as `make_rink.py` in an empty folder.

```python
"""Invented daily logs of an ice rink. The target is electricity use in kWh per day."""
import numpy as np

NAMES = ([f"air_temp_{i}" for i in range(1, 11)] + [f"ice_temp_{i}" for i in range(1, 7)]
         + [f"door_count_{i}" for i in range(1, 5)] + [f"other_{i}" for i in range(1, 41)])


def make_rink(n, seed):
    rng = np.random.default_rng(seed)
    weather, ice, crowd = rng.standard_normal((3, n))              # hidden causes
    air = 9 + 6 * (weather[:, None] + 0.15 * rng.standard_normal((n, 10)))       # degrees C
    surface = -4 + 0.5 * (ice[:, None] + 0.25 * rng.standard_normal((n, 6)))     # degrees C
    doors = 900 + 250 * (crowd[:, None] + 0.4 * rng.standard_normal((n, 4)))     # people
    units = np.tile([0.1, 1.0, 10.0, 100.0], 10)                   # the loggers use mixed units
    other = rng.standard_normal((n, 40)) * units
    X = np.hstack([air, surface, doors, other])
    y = 2400 + 120 * weather - 70 * ice + 90 * crowd + 60 * rng.standard_normal(n)
    return X, y


def load_train():
    return make_rink(90, seed=21)


def load_test():
    return make_rink(2000, seed=22)
```

`load_test` is for the checker and for your one final look. Do not call it anywhere else.

## Your task

Save your model as `rink_model.py`. It must define one function:

```python
def fit_model(X_train, y_train):
    """Choose settings using only these rows and return a fitted estimator."""
```

The function does all of its choosing inside the data it receives, using cross-validation, and returns something with a `predict` method, such as a fitted `GridSearchCV`. Give every source of randomness a fixed `random_state`.

Work through these steps in a second file or a notebook, using `load_train` only.

1. **Baseline.** Cross-validate a model that always predicts the training mean (`DummyRegressor`). Express all errors as RMSE, the square root of the MSE, so that they are in kWh.
2. **No penalty.** Cross-validate `LinearRegression`. Compare its training and validation errors and say what you see.
3. **One setting.** Plot a validation curve over `alpha` for a `Pipeline` of `StandardScaler` and `Ridge`, on a logarithmic scale. Widen the range until the best value is not at an edge.
4. **Search.** Compare ridge, lasso and elastic net with `GridSearchCV` or `RandomizedSearchCV`.
5. **Smaller model.** Apply the one-standard-error rule to the lasso. List the features it keeps.
6. **More data?** Plot a learning curve for your chosen model. Would another 90 days be worth logging?
7. **Honest estimate.** Run nested cross-validation around your whole search and write the number down.
8. **One look.** Only now, run the checker.

## Check your work

Save this as `check_rink.py` beside the other two files and run `python check_rink.py`.

```python
"""Check the fit_model function in rink_model.py."""
import time

import numpy as np

from make_rink import load_test, load_train
from rink_model import fit_model


def main():
    X, y = load_train()
    X_test, y_test = load_test()

    start = time.perf_counter()
    model = fit_model(X.copy(), y.copy())
    seconds = time.perf_counter() - start
    pred = model.predict(X_test)
    error = np.sqrt(np.mean((y_test - pred) ** 2))

    factors = np.where(np.arange(X.shape[1]) % 3 == 0, 1000.0, 0.01)      # other units
    other_units = fit_model(X * factors, y.copy()).predict(X_test * factors)
    shifted = fit_model(X.copy(), y + 10_000).predict(X_test)
    again = fit_model(X.copy(), y.copy()).predict(X_test)

    checks = [
        ("fits in under 60 seconds", seconds < 60, f"{seconds:.1f} s"),
        ("test RMSE is at most 80 kWh", error <= 80, f"{error:.1f} kWh"),
        ("changing feature units changes nothing", np.abs(other_units - pred).max() < 2,
         f"largest change {np.abs(other_units - pred).max():.2f} kWh"),
        ("adding 10000 to every target adds 10000 to predictions",
         np.abs(shifted - 10_000 - pred).max() < 2,
         f"largest miss {np.abs(shifted - 10_000 - pred).max():.2f} kWh"),
        ("two fits give the same predictions", np.allclose(again, pred, rtol=0, atol=1e-6), ""),
    ]
    for name, passed, detail in checks:
        print(f"{'PASS' if passed else 'FAIL'}  {name}  {detail}".rstrip())
    print(f"{sum(passed for _, passed, _ in checks)} of {len(checks)} checks passed")


if __name__ == "__main__":
    main()
```

With a tuned, standardized model, all five lines say `PASS`. The third check fits your function again after multiplying the features by 1000 or 0.01, and fails if you forgot to standardize inside the function.

Numbers to compare with. Yours will differ with your grid, folds and library version.

| Quantity | Expected range, RMSE in kWh |
|---|---|
| baseline, cross-validation | 150 to 180 |
| plain least squares, training | 20 to 40 |
| plain least squares, cross-validation | 140 to 220 |
| nested cross-validation of a tuned penalized model | 65 to 95 |
| tuned model, test days | 65 to 80 |

The noise built into the data has a standard deviation of 60 kWh, so an RMSE far below that on new days would point to a mistake. A lasso chosen with the one-standard-error rule should keep roughly 8 to 35 of the 60 features.

## What to hand in

`rink_model.py`, your plots, and a short report that answers:

- Which model did you choose, with which settings, and how many features does it use?
- What did nested cross-validation predict, and what did the test days give?
- Which kinds of feature did the lasso keep? Would you tell the rink that a dropped thermometer is unnecessary? Explain your answer.
- What would you change if the rink replaced one logger and its readings changed units?

## Stretch (optional)

- Repeat the lasso fit on 20 resamples of the training days (rows drawn with replacement) and count how often each feature is kept.
- Compare `RidgeCV` with your grid search: pass it the same `alpha` values inside the pipeline. Note that its built-in default scores by leaving one row out, after the scaler has already seen that row.
- Remove the penalty on purpose and give the model only the three columns you believe matter most. How close can you get?
