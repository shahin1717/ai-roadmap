# Exercises: Testing and Debugging

Ten problems, easy to harder. For the first three, write down your answer before running anything. Worked answers are in [solutions.md](solutions.md). Give each problem a real attempt before you open them.

Work in an empty folder. When a problem gives a function, put it in the test file or in a module beside it, and run `python -m pytest -q` with the file name. Back to the [topic](../README.md).

## Warm up

**1. What runs?** Save this as `test_warmup.py`. How many tests will pytest run, and which pass?

```python
def test_total():
    assert sum([1, 2, 3]) == 6

def check_length():
    assert len("abc") == 4

def test_tenths():
    assert 0.1 * 3 == 0.3

def test_positive():
    value = -5
    assert (value > 0, "value must be positive")
```

**2. The boundary.** The rules say: below 50 is `"fail"`, from 50 up to but not including 85 is `"pass"`, from 85 is `"high"`, and a score outside 0 to 100 raises `ValueError`. Which cases would you test? Write them down, then write a parametrized test and find the bug.

```python
def grade(score):
    if not 0 <= score <= 100:
        raise ValueError(f"score {score} is outside 0 to 100")
    if score > 85:
        return "high"
    if score >= 50:
        return "pass"
    return "fail"
```

**3. Close enough?** Predict the five printed values.

```python
import pytest

print(0.7 + 0.1 == 0.8)
print(0.7 + 0.1 == pytest.approx(0.8))
print(10_000.5 == pytest.approx(10_000.0))
print(10_000.005 == pytest.approx(10_000.0))
print(0.001 == pytest.approx(0.0, rel=0.5))
```

## Core

**4. Refusing bad input.** Write `parse_ratio(text)` that turns `"3/4"` into `0.75` and raises a `ValueError` containing the original text for anything else, including a zero denominator. Test it with `parametrize` and `pytest.raises(..., match=...)`. Include the bad input `"1+1/2"` and check that your `match` really compares that text. The function `re.escape` helps.

**5. A messy label file.** Write `count_labels(path)` that reads a CSV file with a `label` column and counts the labels, ignoring surrounding spaces, capital letters and empty cells. Test it with a fixture that writes a small messy file under `tmp_path`, and with a file that has only the header.

**6. A flaky service.** This function calls `fetch` again after a `ConnectionError`.

```python
def fetch_with_retry(fetch, attempts=3):
    for attempt in range(1, attempts + 1):
        try:
            return fetch()
        except ConnectionError:
            if attempt == attempts:
                raise
```

Write a fake `fetch` that fails a chosen number of times and counts its calls. Test success on the first and third try, giving up after three, and that a `KeyError` is not retried. Then decide what `attempts=0` should do, test it, and fix the function.

**7. Covered but wrong.** These two tests give full coverage of `median`. Find an input for which the function is wrong, write the failing test, fix the code and keep the test.

```python
import pytest

def median(values):
    if not values:
        raise ValueError("median of no values")
    ordered = sorted(values)
    return ordered[len(ordered) // 2]

def test_odd_length():
    assert median([3, 1, 2]) == 2

def test_empty():
    with pytest.raises(ValueError):
        median([])
```

## Harder

**8. Find the culprit.** Write `find_culprit(items, fails)`: `items` is a list containing one item that makes `fails(some_list)` return `True`, and the function returns that item by halving the list. Test it with the bad item at the start, middle and end. Then give an example where the failure needs two particular items together, and say what your function does.

**9. Logs you can test.** Write `clean_readings(readings)` that returns the readings that are not `None`. It should log a `WARNING` with the position of every dropped reading, and one `INFO` line saying how many were kept. Test both the result and the messages with pytest's built-in `caplog` fixture: call `caplog.set_level(logging.INFO)`, then look at `caplog.records`, where each record has `levelname` and `getMessage()`.

**10. The missing example.** This splits a list into training, validation and test parts.

```python
def split_three(items, val_fraction, test_fraction, rng):
    order = rng.permutation(len(items))
    n_val = int(len(items) * val_fraction)
    n_test = int(len(items) * test_fraction)
    n_train = int(len(items) * (1 - val_fraction - test_fraction))
    train = [items[i] for i in order[:n_train]]
    val = [items[i] for i in order[n_train:n_train + n_val]]
    test = [items[i] for i in order[n_train + n_val:n_train + n_val + n_test]]
    return train, val, test
```

Without working out any expected split by hand, write tests for properties that must always hold, and run them on several list sizes. Then fix the function.
