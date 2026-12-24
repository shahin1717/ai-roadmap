# Solutions: Testing and Debugging

Worked answers to the [problems](problems.md). Back to the [topic](../README.md). Other correct solutions exist. Each solution file holds the function and its tests together, and `python -m pytest -q` with the file name runs it. Timings in your output will differ.

## 1. What runs?

pytest runs three tests. `check_length` does not start with `test`, so it is never run, although its assertion is false. `test_tenths` fails because `0.1 * 3` is `0.30000000000000004`. `test_positive` passes although `value` is negative: the parentheses make a two-item tuple, which counts as true. pytest warns about it.

The last lines of the report:

```text
FAILED test_warmup.py::test_tenths - assert (0.1 * 3) == 0.3
1 failed, 2 passed, 1 warning in 0.02s
```

## 2. The boundary

Test both sides of each boundary (49 and 50, 84 and 85), the two ends 0 and 100, and one value outside each end. Save the function from the problem and these tests in `test_grade.py`:

```python
import pytest

@pytest.mark.parametrize(
    ("score", "expected"),
    [(0, "fail"), (49, "fail"), (50, "pass"), (84, "pass"), (85, "high"), (100, "high")],
)
def test_grade(score, expected):
    assert grade(score) == expected

@pytest.mark.parametrize("score", [-1, 101])
def test_outside_range(score):
    with pytest.raises(ValueError, match="outside"):
        grade(score)
```

```text
FAILED test_grade.py::test_grade[85-high] - AssertionError: assert 'pass' == ...
1 failed, 7 passed in 0.02s
```

Only the case at exactly 85 fails. Change `score > 85` to `score >= 85`, and all 8 pass. Testing 90 alone would never have found it.

## 3. Close enough?

```text
False
True
False
True
False
```

The first is rounding. The third is off by 0.5, while the allowed gap is one millionth of 10,000, which is 0.01. The fourth is off by 0.005, inside that gap. In the last one a relative tolerance of 0.5 is half of the expected value, and half of zero is zero. Passing `rel` keeps the default absolute tolerance of `1e-12`, far smaller than 0.001.

## 4. Refusing bad input

```python
import re

import pytest

def parse_ratio(text):
    try:
        top, bottom = text.split("/")
        return int(top) / int(bottom)
    except (ValueError, ZeroDivisionError) as err:
        raise ValueError(f"not a ratio: {text!r}") from err

def test_good_ratio():
    assert parse_ratio("3/4") == 0.75

@pytest.mark.parametrize("text", ["3", "3/0", "a/b", "1/2/3", "", "1+1/2"])
def test_bad_ratio(text):
    with pytest.raises(ValueError, match=re.escape(repr(text))):
        parse_ratio(text)
```

```text
.......                                                                  [100%]
7 passed in 0.01s
```

`split` raises `ValueError` for the wrong number of parts, `int` for text that is not a number, and division by `0` raises `ZeroDivisionError`. All three become one kind of error with the input in the message. Without `re.escape`, the `+` in `1+1/2` means "one or more of the previous character", so the pattern does not match its own text:

```text
E         Expected regex: "'1+1/2'"
E         Actual message: "not a ratio: '1+1/2'"
```

## 5. A messy label file

```python
import csv
from collections import Counter

import pytest

def count_labels(path):
    with open(path, encoding="utf-8", newline="") as f:
        labels = (row["label"].strip().lower() for row in csv.DictReader(f))
        return Counter(label for label in labels if label)

@pytest.fixture
def messy_file(tmp_path):
    path = tmp_path / "labels.csv"
    path.write_text("id,label\n1,Cat\n2, dog \n3,\n4,CAT\n", encoding="utf-8")
    return path

def test_messy_labels(messy_file):
    assert count_labels(messy_file) == {"cat": 2, "dog": 1}

def test_header_only(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("id,label\n", encoding="utf-8")
    assert count_labels(path) == {}
```

```text
..                                                                       [100%]
2 passed in 0.14s
```

The labels are stripped before the empty check, so a cell holding only spaces is ignored too. `csv.DictReader` gives an empty string for an empty cell at the end or in the middle of a row.

## 6. A flaky service

With `attempts=0` the original loop never runs, and the function returns `None` without calling `fetch`. The caller would take that for data. Refusing the value is a sensible choice:

```python
import pytest

def fetch_with_retry(fetch, attempts=3):
    if attempts < 1:
        raise ValueError(f"attempts must be at least 1, got {attempts}")
    for attempt in range(1, attempts + 1):
        try:
            return fetch()
        except ConnectionError:
            if attempt == attempts:
                raise

class FlakyFetch:
    def __init__(self, failures, error=ConnectionError):
        self.failures, self.error, self.calls = failures, error, 0

    def __call__(self):
        self.calls += 1
        if self.calls <= self.failures:
            raise self.error("no answer")
        return "data"

@pytest.mark.parametrize("failures", [0, 2])
def test_succeeds(failures):
    fetch = FlakyFetch(failures)
    assert fetch_with_retry(fetch) == "data"
    assert fetch.calls == failures + 1

def test_gives_up_after_three():
    fetch = FlakyFetch(failures=10)
    with pytest.raises(ConnectionError):
        fetch_with_retry(fetch)
    assert fetch.calls == 3

def test_other_errors_are_not_retried():
    fetch = FlakyFetch(failures=1, error=KeyError)
    with pytest.raises(KeyError):
        fetch_with_retry(fetch)
    assert fetch.calls == 1

def test_zero_attempts_is_rejected():
    with pytest.raises(ValueError, match="at least 1"):
        fetch_with_retry(FlakyFetch(0), attempts=0)
```

```text
.....                                                                    [100%]
5 passed in 0.01s
```

The class is a fake: it behaves like a service that fails a few times, and it needs no network. Before the guard was added, the last test failed with `Failed: DID NOT RAISE ValueError`.

## 7. Covered but wrong

A list of even length has two middle values, and the median is their mean. The function returns the upper one.

```python
def test_even_length():
    assert median([4, 1, 3, 2]) == 2.5
```

```text
E       assert 3 == 2.5
E        +  where 3 = median([4, 1, 3, 2])
```

The fix, after which all three tests pass:

```python
def median(values):
    if not values:
        raise ValueError("median of no values")
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2
```

Coverage was complete before the fix, because every line runs for an odd-length list. No line was responsible for even lengths, so none could be reported as missed.

## 8. Find the culprit

```python
import pytest

def find_culprit(items, fails):
    while len(items) > 1:
        half = len(items) // 2
        items = items[:half] if fails(items[:half]) else items[half:]
    return items[0]

def has_negative(values):
    return any(v < 0 for v in values)

@pytest.mark.parametrize("position", [0, 4, 8])
def test_finds_the_bad_item(position):
    values = [1.0] * 9
    values[position] = -1.0
    assert find_culprit(values, has_negative) == -1.0

def test_two_items_needed():
    def both(values):
        return "a" in values and "b" in values

    items = ["a", "x", "y", "b"]
    assert both(items)
    assert find_culprit(items, both) == "b"     # an answer that does not fail by itself
    assert not both(["b"])
```

```text
....                                                                     [100%]
4 passed in 0.01s
```

When two items are needed, neither half of `["a", "x", "y", "b"]` fails. The function assumes that the second half must then be the guilty one and ends with `"b"`, which does not fail alone. Halving depends on an assumption; a safer version would check `fails` on the result and raise if it is false.

## 9. Logs you can test

```python
import logging

logger = logging.getLogger(__name__)

def clean_readings(readings):
    kept = []
    for position, value in enumerate(readings):
        if value is None:
            logger.warning("reading %d is missing", position)
        else:
            kept.append(value)
    logger.info("kept %d of %d readings", len(kept), len(readings))
    return kept

def test_result_and_messages(caplog):
    caplog.set_level(logging.INFO)
    assert clean_readings([20.5, None, 0.0, None]) == [20.5, 0.0]
    messages = [(r.levelname, r.getMessage()) for r in caplog.records]
    assert messages == [
        ("WARNING", "reading 1 is missing"),
        ("WARNING", "reading 3 is missing"),
        ("INFO", "kept 2 of 4 readings"),
    ]
```

```text
.                                                                        [100%]
1 passed in 0.01s
```

The test passes `0.0` on purpose. A version written as `if not value` would drop it as missing.

## 10. The missing example

Three properties need no hand-computed split: every item appears in exactly one part (which covers both "nothing lost" and "nothing shared"), and the same seed gives the same split.

```python
import numpy as np
import pytest

# split_three from the problem goes here

@pytest.mark.parametrize("n", [0, 1, 7, 10, 20, 101])
def test_every_item_lands_in_exactly_one_part(n):
    parts = split_three(list(range(n)), 0.15, 0.15, np.random.default_rng(0))
    assert sorted(parts[0] + parts[1] + parts[2]) == list(range(n))

def test_same_seed_same_split():
    first = split_three(list(range(20)), 0.15, 0.15, np.random.default_rng(3))
    again = split_three(list(range(20)), 0.15, 0.15, np.random.default_rng(3))
    assert first == again
```

```text
FAILED test_split.py::test_every_item_lands_in_exactly_one_part[1] - assert [...
FAILED test_split.py::test_every_item_lands_in_exactly_one_part[7] - assert [...
FAILED test_split.py::test_every_item_lands_in_exactly_one_part[10] - assert ...
FAILED test_split.py::test_every_item_lands_in_exactly_one_part[101] - assert...
4 failed, 3 passed in 0.14s
```

`int` cuts off the fraction of all three sizes, so up to two items belong to no part. Size 20 happens to divide cleanly and passes, which is why the test tries several sizes. Let the training set take whatever is left, by replacing the last four lines of the function:

```python
    val = [items[i] for i in order[:n_val]]
    test = [items[i] for i in order[n_val:n_val + n_test]]
    train = [items[i] for i in order[n_val + n_test:]]
    return train, val, test
```

Now all 7 tests pass.
