# Assignment: Which Lockers Need a Visit?

A company runs parcel lockers, indoor and outdoor. Each Monday a dispatcher decides which lockers get a technician this week. She wants a rule she can print on one card, so your model is **one decision tree with at most 12 leaves**. Plan on two to three hours. You need NumPy, pandas, scikit-learn 1.3 or newer and Matplotlib. Back to the [topic](README.md).

## The data

The data are invented. Save this as `locker_data.py`. The function contains the rule that made the data, so try not to study it until you have finished.

```python
import numpy as np
import pandas as pd


def make_lockers(n, seed):
    rng = np.random.default_rng(seed)
    age = rng.integers(1, 97, n)
    opens = rng.integers(40, 801, n)
    outdoor = (rng.random(n) < 0.5).astype(int)
    night_temp = np.where(outdoor == 1, rng.uniform(-12, 18, n).round(1), np.nan)
    firmware = rng.choice(list("ABCDEF"), n)
    worn = rng.random(n) < 0.18
    fail_share = np.where(worn, rng.uniform(0.05, 0.14, n), rng.uniform(0.0, 0.045, n))
    failed = rng.binomial(opens, fail_share)
    frozen = (outdoor == 1) & (np.nan_to_num(night_temp, nan=20.0) < -1) & (age > 36)
    buggy = np.isin(firmware, ["B", "E"]) & (opens > 450)
    visit = (failed / opens > 0.048) | frozen | buggy
    odd = rng.random(n) < 0.04
    return pd.DataFrame(dict(age_months=age, opens_week=opens, failed_week=failed, outdoor=outdoor,
                             night_temp=night_temp, firmware=firmware, visit=(visit ^ odd).astype(int)))
```

Your data are `make_lockers(1200, seed=31)`, one row per locker and week.

| Column | Meaning |
|---|---|
| `age_months` | age of the locker |
| `opens_week` | door openings in the past week |
| `failed_week` | openings that failed and had to be retried |
| `outdoor` | 1 if the locker stands outside |
| `night_temp` | lowest night temperature in degrees Celsius; only outdoor lockers have a sensor |
| `firmware` | software version, `A` to `F` |
| `visit` | the target: 1 if the technician found something that needed fixing |

## Tasks

1. **Split and look.** Keep 300 rows as a validation set (`train_test_split` with `test_size=300, random_state=0`, stratified). On the training rows, report the share of `visit`, the share by firmware version and by `outdoor`, and how many values are missing in each column.
2. **Baseline and first tree.** Report the validation accuracy of always predicting the majority class. Fit a tree on the raw columns, with firmware one-hot encoded and at most 12 leaves. Print it with `export_text` and write one sentence per leaf.
3. **Look at the mistakes.** For your first tree, list the validation accuracy by firmware version and by `outdoor`. In which leaves do the errors gather?
4. **Better questions.** A tree asks about one column at a time. Think about what a technician would want to know that no single column says, and build it. Compare your candidates by cross-validation on the training rows, not with the checker.
5. **Size.** For your best features, plot the cross-validation accuracy against the number of leaves from 2 to 30. How much does the limit of 12 cost? Also try `ccp_alpha` chosen by cross-validation and note how many leaves it keeps.
6. **A fair comparison.** Over 10 different splits, compare your tree with logistic regression and KNN, each tuned by cross-validation on the training part, using the same features. Would you still print the tree?
7. **The card.** Write the rule in plain words for the dispatcher, with the share of visits in each leaf. Add two sentences on what the rule does not tell her.
8. **Stability.** Refit your tree on 20 bootstrap resamples of the training rows. Which questions stay, and which change?

## The checker

Save your final model as `model.py`. It must define one function:

```python
def build(train):
    """Fit on `train`, which includes the visit column. Return (tree, prepare)."""
```

`tree` is a fitted `DecisionTreeClassifier`, and `prepare(rows)` turns a table with the same columns as `train`, except `visit`, into the input of `tree.predict`. Save this as `check.py` in the same folder and run `python check.py`.

```python
import numpy as np
from sklearn.tree import DecisionTreeClassifier

from locker_data import make_lockers
from model import build

train = make_lockers(1200, seed=31)
new_rows = make_lockers(5000, seed=2025)
truth = new_rows.pop("visit").to_numpy()

tree, prepare = build(train.copy())
if type(tree) is not DecisionTreeClassifier:
    raise SystemExit("not yet: the model must be a single DecisionTreeClassifier")
if tree.get_n_leaves() > 12:
    raise SystemExit(f"not yet: {tree.get_n_leaves()} leaves do not fit on the card, the limit is 12")

predicted = np.asarray(tree.predict(prepare(new_rows.copy())))
if predicted.shape != truth.shape:
    raise SystemExit(f"expected {len(truth)} predictions, got shape {predicted.shape}")

accuracy = np.mean(predicted == truth)
recall = np.mean(predicted[truth == 1] == 1)
print(f"leaves {tree.get_n_leaves()}, accuracy {accuracy:.3f} on {len(truth)} new rows, "
      f"found {recall:.1%} of the lockers that needed a visit")
if accuracy >= 0.945:
    print("sharp: the card asks the right questions")
elif accuracy >= 0.92:
    print("pass: the main causes are in the tree")
else:
    print("not yet: go back to task 3 and ask what a single column cannot say")
```

The targets are an accuracy of **0.92 or more** to pass and **0.945 or more** for a sharp rule. About 4% of the rows go against the rule that made them, so nothing much above 0.96 is possible. A tree on the raw columns does not pass.

## What to hand in

`model.py`, the checker's output, and a short notebook or report with your tables, the plot from task 5, the card from task 7 and a note on task 8.

## Stretch (optional)

- Missing a broken locker costs more than a wasted visit. Refit with `class_weight={0: 1, 1: 3}` and report recall, precision and accuracy.
- The `night_temp` of indoor lockers is missing on purpose. Compare leaving `NaN` in place with filling a made-up value such as 99, and explain what each does to the splits.
