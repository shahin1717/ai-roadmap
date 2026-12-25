# Assignment: A Tiny Learner and a Framing Problem

A shared workshop lets members run 3D printers, and too many prints fail halfway. You will write a small learner that predicts failures, judge it against two simpler rules, and then frame a second problem on paper. Plan on two to three hours. You need Python 3.10 or newer and NumPy. All data are invented. Back to the [topic](README.md).

## Part 1: write the learner

### The data

Each job has two features, the planned print time in hours and the steepest overhang angle in degrees (an overhang is a part with little underneath to hold it up). The target is 1 if the print failed. Save this as `make_jobs.py` in an empty folder.

```python
"""Invented 3D-print jobs for the assignment."""
import numpy as np


def make_jobs(n=600, seed=8):
    """Return X (columns: hours, overhang angle) and y (1 if the print failed)."""
    rng = np.random.default_rng(seed)
    hours = rng.uniform(0.5, 12, n).round(1)
    overhang = rng.uniform(0, 80, n).round(1)
    limit = 62 - 1.5 * hours
    failed = (overhang + rng.normal(0, 5, n) > limit).astype(int)
    return np.column_stack([hours, overhang]), failed


def split(X, y):
    """Training, validation and test parts of 200 jobs each."""
    return (X[:200], y[:200]), (X[200:400], y[200:400]), (X[400:], y[400:])
```

### What to write

Write `learner.py` with these five functions. A **stump** is a rule that looks at one feature and one threshold. Represent it as a tuple `(feature, threshold, direction)`, where `feature` is a column number and `direction` is `"above"` or `"below"`.

| Function | It must |
|---|---|
| `majority_label(y)` | return 1 if more than half of the labels are 1, otherwise 0 |
| `accuracy(y_hat, y)` | return the share of predictions that equal the labels |
| `predict_stump(X, stump)` | return an array of 0 and 1: with `"above"`, 1 where the feature is greater than the threshold; with `"below"`, 1 everywhere else |
| `fit_stump(X, y)` | return the stump with the fewest mistakes on `X, y`, trying every feature, both directions, and every threshold halfway between neighbouring distinct values |
| `fit_memorizer(X, y)` | return a function that takes rows and returns the stored label for a row seen in training, and the majority label for any other |

You may assume that each set of examples has at least one feature with two different values. If several stumps tie, any of them is fine.

### The checker

Save this as `check_learner.py` beside the other two files, and run `python check_learner.py`.

```python
import numpy as np
from make_jobs import make_jobs, split
import learner as L

results = []


def check(name, test):
    try:
        ok = bool(test())
    except Exception as error:
        ok = False
        name = f"{name} ({type(error).__name__}: {error})"
    results.append(ok)
    print("PASS" if ok else "FAIL", name)


def arr(values):
    return np.array(values, dtype=float)


(X_train, y_train), (X_val, y_val), _ = split(*make_jobs())
small_X = arr([[1, 10], [2, 20], [3, 30]])
two = arr([[5, 1], [1, 2], [4, 8], [2, 9]])

check("majority: more ones", lambda: L.majority_label(np.array([1, 1, 0])) == 1)
check("majority: a tie gives 0", lambda: L.majority_label(np.array([0, 1])) == 0)
check("accuracy", lambda: L.accuracy(np.array([1, 0, 1, 1]), np.array([1, 1, 1, 0])) == 0.5)
check("predict above", lambda: list(L.predict_stump(small_X, (1, 15.0, "above"))) == [0, 1, 1])
check("predict below", lambda: list(L.predict_stump(small_X, (1, 20.0, "below"))) == [1, 1, 0])
check("fit picks the useful feature and a halfway threshold",
      lambda: L.fit_stump(two, np.array([0, 0, 1, 1])) == (1, 5.0, "above"))
check("fit can point downwards",
      lambda: L.fit_stump(arr([[1], [2], [8], [9]]), np.array([1, 1, 0, 0])) == (0, 5.0, "below"))


def imperfect():
    X, y = arr([[1], [1], [2], [2], [3]]), np.array([0, 1, 1, 1, 1])
    return np.sum(L.predict_stump(X, L.fit_stump(X, y)) != y) == 1


check("fit handles repeated values and noise", imperfect)


def memory():
    X = arr([[1, 2], [1, 3], [4, 5]])
    predict = L.fit_memorizer(X, np.array([0, 0, 1]))
    return list(predict(X)) == [0, 0, 1] and list(predict(arr([[4, 9], [7, 7]]))) == [0, 0]


check("memorizer matches whole rows", memory)


def job_stump():
    before = X_train.copy()
    stump = L.fit_stump(X_train, y_train)
    mistakes = int(np.sum(L.predict_stump(X_train, stump) != y_train))
    validation = L.accuracy(L.predict_stump(X_val, stump), y_val)
    print(f"     stump {stump}: {mistakes} training mistakes, validation {validation:.3f}")
    return mistakes == 11 and abs(validation - 0.895) < 1e-9 and np.array_equal(before, X_train)


check("stump on the print jobs", job_stump)


def job_memorizer():
    predict = L.fit_memorizer(X_train, y_train)
    train = L.accuracy(predict(X_train), y_train)
    validation = L.accuracy(predict(X_val), y_val)
    print(f"     memorizer: training {train:.3f}, validation {validation:.3f}")
    return train == 1.0 and abs(validation - 0.7) < 1e-9


check("memorizer on the print jobs", job_memorizer)
print(f"{sum(results)} of {len(results)} checks passed")
```

A correct `learner.py` ends with `11 of 11 checks passed`.

## Part 2: judge it

A member's hand rule says: "a print longer than 6 hours will fail". Write `report.py` that makes this table for the training and validation sets: baseline, hand rule, memorizer, stump. Then answer in a few sentences.

1. How does the hand rule compare with the baseline, and what does that tell you?
2. What did the memorizer learn?
3. Which model do you choose? Only now, compute the test accuracy of your choice and of the baseline, once.
4. Among the validation jobs your stump gets wrong, is there a pattern in the print time?

<details><summary>Numbers to compare with, after you have answered</summary>

Validation accuracy is 0.700 for the baseline, 0.550 for the hand rule, 0.700 for the memorizer and 0.895 for the stump. The hand rule sounds reasonable and does worse than doing nothing. Of the stump's 21 validation mistakes, 11 are false alarms on prints shorter than 4 hours, which survive steeper overhangs than long ones. On the test set the stump scores 0.905 and the baseline 0.710.

</details>

## Part 3: frame a new problem

The workshop has another complaint: "People book a machine and do not turn up. Can machine learning fix it?" The booking system can export these columns:

member number; date and time the booking was made; booked start time; machine type; number of earlier bookings by the member; number of earlier no-shows by the member; whether the member's door badge was scanned during the booked slot; machine run time during the slot; no-show fee charged.

Write one page that answers:

1. What decision would a prediction change, and who acts on it?
2. What is one example, and what exactly is the target?
3. When is the prediction made? Sort every column into feature, part of the target, or not usable, with a reason.
4. Is it classification or regression?
5. What is the baseline?
6. What does each kind of mistake cost, and to whom?
7. How could the sample be biased, and what feedback loop could appear?
8. What would you try before any model?

<details><summary>A model answer</summary>

1. Two hours before a slot, the system sends a reminder or asks the member to confirm, so that a freed slot can be offered to someone else.
2. One booking. Target: 1 if the member did not arrive and had not cancelled before the slot began.
3. Prediction time: two hours before the start. Features: the time between making the booking and its start, the start time and weekday, machine type, and the counts of earlier bookings and no-shows as they stood at prediction time. Part of the target, or used to build it: badge scan and machine run time. They happen during the slot, so they cannot be features. The fee is charged afterwards and gives the answer away. The member number is a name; as a feature it invites memorizing individuals.
4. Classification, ideally with a probability so that staff can choose how sure to be.
5. Predict "turns up" for everyone, assuming most people do. A second baseline: flag members whose last booking was a no-show.
6. A false alarm costs an annoying message, or a lost slot if the booking is released. A missed no-show leaves a machine idle. The first matters more if slots are released automatically.
7. New members have no history. A badge that fails to scan records a present member as absent. If flagged bookings are released, the system never learns whether those members would have come.
8. A reminder to everyone, an easy way to cancel, and a short grace period after which the slot opens to others.

</details>

**Check your own page.** Tick each item that is true.

- [ ] One example is one booking by one member.
- [ ] You named the moment of prediction, and every feature exists at that moment.
- [ ] The badge scan, run time and fee are not features.
- [ ] Your target can be computed from the columns, and you said what counts as a late cancellation.
- [ ] You described an action that follows the prediction.
- [ ] You named a baseline and a way to do without a model.

## Stretch (optional)

- Look at the two features together. Make a new feature `overhang + k * hours`, fit a stump on it for `k` from 0 to 3 in steps of 0.5, and choose `k` with the validation set. Why should you not choose it with the test set?
- scikit-learn's `DecisionTreeClassifier(max_depth=1)` also learns a stump. Compare its feature and threshold with yours. It scores splits by a different measure, so the two need not agree on every dataset; [Decision Trees](../decision-trees/README.md) explains it.
