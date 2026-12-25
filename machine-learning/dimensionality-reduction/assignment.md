# Assignment: Is the Ski Lift Behaving?

A chairlift reports eight sensor readings every minute. The operator has 1000 minutes from days when everything worked, and asks you for two things: a way to send at most three numbers per minute to the valley office and rebuild the readings there, and an alarm for minutes that do not fit the usual pattern. No example of a fault is available for training. Plan on two to three hours. You need NumPy, pandas, scikit-learn and Matplotlib. Back to the [topic](README.md).

## The data

The data are invented. Save this as `lift_data.py`. The function contains the rule that made the data, so try not to study it until you have finished.

```python
import numpy as np
import pandas as pd


def make_lift(n, seed, fault_share=0.0):
    rng = np.random.default_rng(seed)
    riders = rng.normal(0, 1, n)                  # how full the lift is
    wind = rng.normal(0, 1, n)
    cold = rng.normal(0, 1, n)
    sensors = {
        #  name              mean     riders   wind    cold   noise
        "motor_power_kw":   (310.0,   38.0,    9.0,    6.0,   6.0),
        "motor_current_a":  (520.0,   66.0,   15.0,   12.0,  11.0),
        "cable_tension_n":  (182000., 9500.,  1500., 6000.,  1700.),
        "torque_nm":        (41000.,  5200.,  1200.,  900.,  850.),
        "gearbox_temp_c":   (48.0,     2.5,    0.0,   -5.5,  0.9),
        "bearing_temp_c":   (36.0,     1.0,    0.8,   -4.8,  0.7),
        "vibration_mm_s":   (2.4,      0.20,   0.55,   0.10, 0.09),
        "tower_sway_mm":    (14.0,     0.4,    5.0,    0.3,  0.7),
    }
    data = {}
    for name, (mean, a, b, c, noise) in sensors.items():
        data[name] = mean + a * riders + b * wind + c * cold + rng.normal(0, noise, n)
    frame = pd.DataFrame(data)
    fault = rng.random(n) < fault_share
    which = rng.integers(0, frame.shape[1], n)
    push = rng.choice([-1.0, 1.0], n) * rng.uniform(1.0, 2.0, n)
    for j, (name, (mean, a, b, c, noise)) in enumerate(sensors.items()):
        hit = fault & (which == j)
        frame.loc[hit, name] += push[hit] * np.sqrt(a**2 + b**2 + c**2)
    return frame.round(3), fault
```

Your training data are `make_lift(1000, seed=31)`, which returns the table and a column of `False`, since nothing is faulty. To try your alarm, call `make_lift(1000, seed=5, fault_share=0.1)`: about one minute in ten then has one sensor that reads wrongly, and the second return value says which minutes.

## Tasks

1. **Look.** Report the mean and standard deviation of each sensor, and the correlations between them. Which sensors move together?
2. **Scale.** Run PCA on the raw table and on the standardized table. Report the variance shares and the first component for both, and say which you will use and why.
3. **How many numbers?** Draw a scree plot. Fit on the first 700 training minutes and plot the reconstruction error of the last 300 against the number of components, per sensor if you like. How many components does the data ask for?
4. **Build the model.** Save it as `model.py` with the interface below. Choose the alarm limit from healthy minutes only.
5. **Read the components.** For each component you keep, write one sentence saying which sensors it moves and what might cause that in a real lift. State how sure you are.
6. **Explain an alarm.** For five flagged minutes, show each sensor's gap between the reading and its rebuilt value, in standard deviations. Does the largest gap point at the sensor that was wrong?
7. **Limits.** Describe one kind of fault this method would miss, and one healthy situation that would set it off.

## The interface

`model.py` must define `fit(train)`, which takes a table with the eight sensor columns and returns an object with three methods:

- `encode(rows)`: an array with one row per minute and at most 3 columns;
- `decode(codes)`: an array of rebuilt readings with 8 columns, in the original units and the original column order;
- `flag(rows)`: one `True` or `False` per minute, `True` for an alarm.

Everything the object learns must be learned in `fit`. The other three methods get new minutes, in batches of any size.

## The checker

Save this as `check.py` in the same folder and run `python check.py`.

```python
import numpy as np
from sklearn.metrics import roc_auc_score

from lift_data import make_lift
from model import fit

train, _ = make_lift(1000, seed=31)
new, fault = make_lift(2000, seed=2718, fault_share=0.1)

model = fit(train.copy())
codes = np.asarray(model.encode(new.copy()), dtype=float)
if codes.ndim != 2 or len(codes) != len(new) or not 1 <= codes.shape[1] <= 3:
    raise SystemExit(f"encode must return {len(new)} rows with 1 to 3 columns, got {codes.shape}")
rebuilt = np.asarray(model.decode(codes.copy()), dtype=float)
if rebuilt.shape != new.shape or not np.isfinite(rebuilt).all():
    raise SystemExit(f"decode must return finite numbers of shape {new.shape}, got {rebuilt.shape}")
alarms = np.asarray(model.flag(new.copy()), dtype=bool)

few = new.iloc[::100]                       # the same minutes, sent in a smaller batch
same_codes = np.allclose(model.encode(few.copy()), codes[::100], rtol=1e-5, atol=1e-6)
same_alarms = np.array_equal(np.asarray(model.flag(few.copy()), dtype=bool), alarms[::100])
alone = same_codes and same_alarms

error = (((new.to_numpy() - rebuilt) / train.to_numpy().std(axis=0)) ** 2).mean(axis=1)
results = [
    ("each row is treated on its own", alone, "yes" if alone else "no"),
    ("rebuild error on healthy minutes, at most 0.04", error[~fault].mean() <= 0.04, f"{error[~fault].mean():.3f}"),
    ("ranking of faults (ROC AUC), at least 0.97", roc_auc_score(fault, error) >= 0.97, f"{roc_auc_score(fault, error):.3f}"),
    ("false alarms on healthy minutes, at most 8%", alarms[~fault].mean() <= 0.08, f"{alarms[~fault].mean():.1%}"),
    ("faulty minutes flagged, at least 85%", alarms[fault].mean() >= 0.85, f"{alarms[fault].mean():.1%}"),
]
for text, ok, value in results:
    print(f"{'pass' if ok else 'FAIL'}  {text}: {value}")
print("all checks passed" if all(ok for _, ok, _ in results) else "not yet")
```

| Check | Target | What usually causes a FAIL |
|---|---|---|
| Each row is treated on its own | yes | a scaler or PCA fitted again inside `encode` or `flag` |
| Rebuild error on healthy minutes, in squared training standard deviations | at most 0.04 | unsuitable scaling, no centring, too few components |
| Ranking of faults (ROC AUC of the checker's rebuild error) | at least 0.97 | the same |
| False alarms on healthy minutes | at most 8% | a limit set too low |
| Faulty minutes flagged | at least 85% | a limit set too high, or a poor model |

A good solution passes with room to spare. [ROC AUC](../knn-and-model-evaluation/README.md#9-thresholds-roc-and-precision-recall-curves) is the chance that a random faulty minute scores higher than a random healthy one.

## What to hand in

`model.py`, the checker's output, and a short notebook or report with the plots from tasks 2 and 3, the table from task 6, and your answers to tasks 5 and 7.

## Stretch (optional)

- Make a t-SNE map of 1000 minutes with 10% faults, coloured by fault. Do the faults form a group? Try several perplexities before you answer.
- Add a slow drift of 0.01 training standard deviations per minute to one sensor. After how many minutes does your alarm fire regularly?
- Give the alarm a second limit on the size of the scores, to catch minutes that follow the pattern but far outside the usual range.
