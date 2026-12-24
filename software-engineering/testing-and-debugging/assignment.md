# Assignment: Test the Repair-Shop Module

A bicycle repair shop wants to predict which jobs will be finished late. A colleague has written `jobs.py`, which reads the job list, prepares it and scores predictions. It runs without any error message. It also has seven planted bugs of different kinds. Write tests from the specification, find the bugs, fix them and keep the tests. Plan on two to three hours. You need pytest; `coverage` is optional. Back to the [topic](README.md).

## The code

Save this as `jobs.py` in an empty folder.

```python
"""Prepare repair-job data and score late/on-time predictions."""
import csv
import random


def read_jobs(path):
    jobs = []
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            late = row["late"].strip().lower()
            if not late:
                continue
            if late not in ("yes", "no"):
                raise ValueError(f"unknown label {late!r} in job {row['job_id']}")
            hours = float(row["hours"] or 0) or None
            jobs.append({"job_id": row["job_id"], "hours": hours, "late": late})
    return jobs


def fill_missing(values):
    present = [v for v in values if v is not None]
    if not present:
        raise ValueError("no values to take a mean of")
    mean = sum(present) / len(values)
    return [mean if v is None else v for v in values]


def split_jobs(jobs, test_fraction, seed):
    if not 0 <= test_fraction <= 1:
        raise ValueError(f"test_fraction {test_fraction} is outside 0 to 1")
    shuffled = list(jobs)
    random.Random(seed).shuffle(shuffled)
    n_test = round(len(shuffled) * test_fraction)
    return shuffled[:-n_test], shuffled[-n_test:]


def standardise(train_values, test_values):
    seen = train_values + test_values
    mean = sum(seen) / len(seen)
    std = (sum((v - mean) ** 2 for v in seen) / len(seen)) ** 0.5 or 1.0
    return ([(v - mean) / std for v in train_values],
            [(v - mean) / std for v in test_values])


def label_codes(labels, codes={}):
    for label in sorted(set(labels)):
        codes.setdefault(label, len(codes))
    return codes


def recall(labels, predictions, positive="yes"):
    if len(labels) != len(predictions):
        raise ValueError("labels and predictions differ in length")
    hits = sum(y == positive and p == positive for y, p in zip(labels, predictions))
    total = sum(p == positive for p in predictions)
    return hits / total if total else 0.0


def accuracy(labels, predictions, batch_size=32):
    if len(labels) != len(predictions) or not labels:
        raise ValueError("need two non-empty lists of the same length")
    scores = []
    for start in range(0, len(labels), batch_size):
        pairs = list(zip(labels[start:start + batch_size], predictions[start:start + batch_size]))
        scores.append(sum(y == p for y, p in pairs) / len(pairs))
    return sum(scores) / len(scores)
```

## The specification

This says what the code should do. Where code and specification disagree, the code is wrong.

| Function | It must |
|---|---|
| `read_jobs(path)` | return one dictionary per row with `job_id`, `hours` and `late`. The label loses surrounding spaces and capitals. A row with an empty label is skipped, and any label other than `yes` or `no` raises `ValueError`. An empty `hours` cell becomes `None`; a number, including 0, stays a number. |
| `fill_missing(values)` | return a new list in which each `None` is replaced by the mean of the other values; raise `ValueError` if there are none. The input does not change. |
| `split_jobs(jobs, test_fraction, seed)` | return `(train, test)`. `test` has `round(len(jobs) * test_fraction)` jobs, every job is in exactly one part, the same seed gives the same split, the input does not change, and a fraction outside 0 to 1 raises `ValueError`. |
| `standardise(train_values, test_values)` | return both lists as `(value - mean) / std`, where the mean and the population standard deviation come from the **training values only**. A `std` of 0 is replaced by 1. `train_values` is never empty. |
| `label_codes(labels)` | return a new dictionary giving the labels of this call, in alphabetical order, the codes 0, 1, 2 and so on. |
| `recall(labels, predictions, positive="yes")` | return the share of truly positive jobs that were predicted positive, or 0.0 if there are none; raise `ValueError` if the lengths differ. |
| `accuracy(labels, predictions, batch_size=32)` | return the share of all predictions that are correct, whatever the positive `batch_size`; raise `ValueError` for empty lists or different lengths. |

## The data

The data are invented. Save this as `make_jobs.py` and run `python make_jobs.py` to create `jobs.csv`.

```python
import csv
import random


def make_jobs(path="jobs.csv", n=200, seed=5):
    rng = random.Random(seed)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["job_id", "hours", "late"])
        for i in range(1, n + 1):
            hours = rng.choice(["", "0"]) if rng.random() < 0.15 else f"{rng.uniform(0.5, 6):.1f}"
            late = "yes" if rng.random() < 0.3 else "no"
            late = rng.choice([late, late.upper(), f" {late} ", late])
            if rng.random() < 0.03:
                late = ""
            writer.writerow([f"J{i:03d}", hours, late])


if __name__ == "__main__":
    make_jobs()
    print("wrote jobs.csv")
```

## Tasks

1. **Plan.** For each row of the specification, list a typical case, a boundary case, and an empty or invalid case where they make sense. Do this before you hunt through the code.
2. **Test.** Write `test_jobs.py`. Work out expected values by hand. Use `pytest.approx` for computed decimals, `tmp_path` for files, `parametrize` where only the data changes, and `pytest.raises` with `match` for errors. Give each test a name that says what it checks.
3. **Debug.** Take one failing test at a time. Shrink the case, write your guess as a sentence, check it with `pdb` or a print, then change one thing.
4. **Keep the evidence.** Each fix must have a test that failed before it and passes after it.
5. **Join it up.** Add one integration test that calls `make_jobs` to create a file under `tmp_path`, reads it, splits it, fills and standardises the hours, and checks properties that must hold: the sizes add up, no `job_id` is in both parts, and the training hours have mean 0.
6. **Measure.** If you installed `coverage`, run `python -m coverage run --branch -m pytest -q` and then `python -m coverage report -m`. Look at any line that never ran.

## Check your work

- All your tests pass on the fixed module.
- Put the bugs back one at a time, leaving the other six fixed. At least one test must fail every time. A bug that no test notices means a missing case.
- Your tests give the same result when you run them twice.
- If you found fewer than seven, compare each sentence of the specification with your tests.

## What to hand in

The fixed `jobs.py`, `test_jobs.py`, and a short report with one row per bug:

| Symptom | Cause | What it would have done to the project | Test that catches it |
|---|---|---|---|

Be specific in the third column: say which number would have been wrong, in which direction if you can tell, and whether anyone would have noticed.

## Stretch (optional)

- Put `jobs.py` under Git: commit the original, then make one commit per fix, and leave the test file out. Use `git bisect` to find which commit made a chosen test pass, marking commits by hand. `git bisect start --term-old=broken --term-new=fixed` lets you use words that fit.
- Add logging to `read_jobs` so that skipped rows are reported, and test the messages with `caplog`.
- Check `standardise` against NumPy's `mean` and `std` with `np.testing.assert_allclose`.
