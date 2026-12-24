# Testing and Debugging

**Course:** [Software Engineering](../README.md) · **Hands-on:** [notebook.ipynb](notebook.ipynb) · **Practice:** [exercises](exercises/problems.md), [assignment](assignment.md)

Some bugs crash the program, and you find them the same day. Others return a plausible number: an accuracy a little too high, an average that silently drops the last value. This topic shows how to make the computer check your code for you, and how to track down a bug methodically once a check fails.

## Learning goals

By the end of this topic you can:

- write tests with `pytest`, run them, and read a failure report;
- choose typical, boundary, empty and invalid cases, and compare decimal numbers and arrays with a tolerance;
- reuse setup with fixtures, run one test on many inputs, and control randomness, time and data sources;
- explain what code coverage measures and what it misses;
- find a bug by reproducing it, shrinking the case and testing one guess at a time, with help from `pdb`, `logging` and `git bisect`.

## Prerequisites

- [Python Basics](../../getting-started/python-basics/README.md): [functions](../../getting-started/python-basics/README.md#5-functions), [reading errors](../../getting-started/python-basics/README.md#1-running-code-and-reading-errors) and [debugging habits](../../getting-started/python-basics/README.md#9-debugging-habits).
- [Python Beyond the Basics](../python-beyond-the-basics/README.md): [files](../python-beyond-the-basics/README.md#6-files-csv-and-json), [exceptions](../python-beyond-the-basics/README.md#7-exceptions) and [modules and packages](../python-beyond-the-basics/README.md#8-modules-packages-and-scripts). Section 9 also uses [Git and GitHub](../git-and-github/README.md), for `git bisect`.
- Python 3.10 or newer, NumPy, and pytest. Install pytest into your environment with `python -m pip install pytest` ([how pip works](../../getting-started/setup/README.md#4-how-pip-works)).

## Outline

Testing: [why](#1-why-write-tests), [first tests](#2-your-first-tests-with-pytest), [choosing cases](#3-choosing-the-cases), [decimals and arrays](#4-decimal-numbers-and-arrays), [parametrize and fixtures](#5-many-cases-and-shared-setup), [outside influences](#6-randomness-time-and-outside-services), [kinds and coverage](#7-kinds-of-tests-and-what-coverage-tells-you). Debugging: [method](#8-debugging-as-a-method), [tools](#9-tools-the-debugger-logging-and-git-bisect). Then a [mini-project](#10-mini-project-a-metric-that-flatters-the-model).

> [!NOTE]
> **Concept ownership.** This topic teaches unit tests, pytest, fixtures, parametrization, coverage, the debugging method, `pdb`, logging levels and `git bisect` in full. Later topics recap them and link back (see the [ownership map](../../docs/design-notes.md)).

| Left for later | Where |
|---|---|
| Running tests on every push | [Docker, Deployment and CI/CD](../docker-deployment-and-ci-cd/README.md) |
| Designing code that is easy to test | [Software Design and Patterns](../software-design-and-patterns/README.md) |
| Measuring how good a model is | [KNN and Model Evaluation](../../machine-learning/knn-and-model-evaluation/README.md) |
| Watching a model in production | [MLOps](../../deep-learning/mlops/README.md) |

## Key intuition

| Word | Meaning |
|---|---|
| test | code that runs your code on a known case and checks the result |
| assertion | a statement that must be true, written with `assert` |
| bug | a difference between what the code does and what it should do |

### 1. Why write tests

You already test by hand: run a function, look at the output, decide that it seems right. Then you change something and do not look again. A written test keeps the question and the expected answer together, so the computer can check them again after every later change. The [`assert` line from Python Basics](../../getting-started/python-basics/README.md#9-debugging-habits) is enough to write one.

```python
def to_celsius(fahrenheit):
    return (fahrenheit - 32) * 5 / 9

assert to_celsius(32) == 0          # silent when true
assert to_celsius(212) == 100
```

Passing tests do not prove that code is correct, because every input you did not try is still unchecked. Tests can show that bugs are present, never that none are left (a point usually credited to the computer scientist Edsger Dijkstra). Their value depends on choosing cases that are likely to break.

**Check yourself:** (1) What three things does a test need? (2) All 40 tests pass. Is the program free of bugs?

<details><summary>Answers</summary>

(1) Code to run, a known input, and a check of the result against what you expect. (2) Unknown. It behaves as expected on those 40 cases.

</details>

### 2. Your first tests with pytest

**pytest** finds your tests, runs them, and reports which failed and why. By default it collects files named `test_*.py` or `*_test.py`, and inside them functions whose names start with `test`. You write plain `assert` statements.

Make a folder `practice` holding a package `runkit` (with an empty `__init__.py`) and, beside it, a folder `tests`. Save this as `runkit/timing.py`. It has a small mistake.

```python
def format_duration(seconds):
    """For example, 125 seconds becomes '2m 05s'."""
    minutes, secs = divmod(seconds, 60)      # quotient and remainder
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"
```

Save this as `tests/test_timing.py`:

```python
from runkit.timing import format_duration

def test_seconds_only():
    assert format_duration(42) == "42s"

def test_minutes_and_seconds():
    assert format_duration(65) == "1m 05s"
```

In a terminal, from the `practice` folder, run the file. `-q` asks for quiet output, and the middle of the report describes the failure.

```bash
python -m pytest -q tests/test_timing.py
```

```text
    def test_minutes_and_seconds():
>       assert format_duration(65) == "1m 05s"
E       AssertionError: assert '1m 5s' == '1m 05s'
E         
E         - 1m 05s
E         ?    -
E         + 1m 5s

tests/test_timing.py:7: AssertionError
```

`>` marks the line that failed and the `E` lines explain it. Here `-` is the right-hand side of `==` (expected) and `+` is what your code produced. The last line gives the file and line number. The seconds lost their leading zero.

In the `if minutes:` branch, change `{secs}s` to `{secs:02d}s` and run again. The report shrinks to `2 passed`.

`python -m pytest` also puts the current folder on the list of places `import` searches. With this layout, the shorter command `pytest` fails with `ModuleNotFoundError: No module named 'runkit'`. Without a file name, pytest runs every test under the folder.

**Check yourself:** (1) Would pytest collect a function called `check_hours`? (2) Which lines of the report describe the difference?

<details><summary>Answers</summary>

(1) No. The name must start with `test`. (2) The lines that start with `E`.

</details>

### 3. Choosing the cases

One input that works says little. Bugs gather at the edges, so pick cases on purpose.

| Kind | For cutting a list into batches | What it catches |
|---|---|---|
| typical | 5 items, size 2 | mistakes in the basic logic |
| boundary | 4 items, size 2 (divides exactly) | off-by-one errors, an empty last batch |
| empty | no items | crashes such as division by zero |
| invalid | size 0 | bad input accepted silently |

A test often has three steps, called **arrange, act, assert**: prepare the input, call the code, check the result. To check that bad input is refused, use `pytest.raises`: the test passes only if the block inside raises that exception. `match` is a [regular expression](https://docs.python.org/3/howto/regex.html) that must be found in the message; plain words work as they are.

To keep the next examples short, each file holds a function and its tests together. In a project, the function would live in `runkit`. Save this as `tests/test_batching.py`:

```python
import pytest

def split_batches(items, size):
    if size < 1:
        raise ValueError(f"size must be at least 1, got {size}")
    return [items[i:i + size] for i in range(0, len(items), size)]

def test_typical():
    items = [1, 2, 3, 4, 5]                    # arrange
    batches = split_batches(items, 2)          # act
    assert batches == [[1, 2], [3, 4], [5]]    # assert

def test_exact_multiple_gives_no_empty_batch():
    assert split_batches([1, 2, 3, 4], 2) == [[1, 2], [3, 4]]

def test_empty_list():
    assert split_batches([], 3) == []

def test_size_zero_is_rejected():
    with pytest.raises(ValueError, match="at least 1"):
        split_batches([1, 2], 0)
```

`python -m pytest -q tests/test_batching.py` reports `4 passed`.

Test **behaviour** through the **public interface**, meaning the functions a caller is meant to use. These tests only look at what comes out, so you can rewrite the inside of `split_batches` and they still apply. A test that inspects internal steps or private helpers (names starting with `_`) breaks on harmless changes.

**Check yourself:** (1) Name a boundary case for "a score of 50 or more passes". (2) Why keep only one call inside `with pytest.raises(...)`?

<details><summary>Answers</summary>

(1) Exactly 50, with 49 next to it. (2) If an earlier line raised the same exception, the test would pass without reaching the call you meant to check.

</details>

### 4. Decimal numbers and arrays

A `float` is stored in binary with a limited number of digits. Just as 1/3 has no exact decimal form, 0.1 has no exact binary form, so tiny rounding errors appear and `==` is too strict. [`pytest.approx`](https://docs.pytest.org/en/stable/reference/reference.html#pytest-approx) compares with a **tolerance**, a difference you accept. By default that is one millionth of the expected value (**relative** tolerance) or `1e-12` (**absolute** tolerance), whichever is larger. For arrays, `np.testing.assert_allclose` requires `abs(actual - desired) <= atol + rtol * abs(desired)` for every entry, with defaults `rtol=1e-7` and `atol=0`.

```python
import numpy as np
import pytest

print(0.1 + 0.2, 0.1 + 0.2 == 0.3)
print(0.1 + 0.2 == pytest.approx(0.3))
print(1e-9 == pytest.approx(0.0))              # near zero only 1e-12 is allowed
print(1e-9 == pytest.approx(0.0, abs=1e-8))

x = np.array([2.0, 4.0, 6.0, 8.0])
z = (x - x.mean()) / x.std()                   # standardise
np.testing.assert_allclose([z.mean(), z.std()], [0.0, 1.0], atol=1e-12)
```

```text
0.30000000000000004 False
True
False
True
```

To **choose a tolerance**, ask how accurate the result ought to be. A 64-bit float carries about 16 significant digits and a 32-bit float about 7, so `float32` results need something looser, such as `rtol=1e-5`. When the expected value is zero, a relative tolerance allows nothing, so set `atol`. If a test fails, find out why before you loosen it.

**Check yourself:** (1) Why does `assert_allclose(1e-17, 0.0)` fail? (2) The expected loss is 2500.0. Roughly what gap does `approx` allow?

<details><summary>Answers</summary>

(1) The allowed gap is `atol + rtol * 0`, which is 0. Pass `atol`. (2) About 0.0025.

</details>

### 5. Many cases and shared setup

**Parametrizing** runs one test function once for each row of a list, and reports each row as its own test, with a name such as `test_format_duration[60-1m 00s]`. Save this as `tests/test_timing_cases.py`:

```python
import pytest

from runkit.timing import format_duration

@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(0, "0s"), (59, "59s"), (60, "1m 00s"), (125, "2m 05s")],
)
def test_format_duration(seconds, expected):
    assert format_duration(seconds) == expected
```

A **fixture** is a function marked `@pytest.fixture` that prepares something a test needs. A test asks for it by having a parameter with the same name. By default pytest calls the fixture again for every test, so one test's changes cannot leak into the next. The built-in fixture `tmp_path` gives each test its own empty temporary folder as a `Path`. Save this as `tests/test_logs.py`:

```python
import pytest

def read_losses(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    return [float(line) for line in lines if line]

@pytest.fixture
def log_file(tmp_path):
    path = tmp_path / "losses.txt"
    path.write_text("0.9\n\n0.4\n", encoding="utf-8")
    return path

def test_blank_lines_are_skipped(log_file):
    assert read_losses(log_file) == [0.9, 0.4]

def test_empty_file(log_file):
    log_file.write_text("", encoding="utf-8")      # changes this test's file only
    assert read_losses(log_file) == []
```

`python -m pytest -q tests/test_timing_cases.py tests/test_logs.py` reports `6 passed`.

Fixtures placed in a file named `conftest.py` are available to the tests in that folder and below, without an import. A fixture declared with `scope="module"` is built once per file and shared, which saves time for slow setup but lets changes leak. The values listed in `parametrize` are not copied either, so do not change them inside a test.

**Check yourself:** (1) How many times does `log_file` run above? (2) Why write test files under `tmp_path`?

<details><summary>Answers</summary>

(1) Twice, once for each test that asks for it. (2) Each test starts from an empty folder of its own, and your project stays clean.

</details>

### 6. Randomness, time and outside services

A test should give the same answer every time. Random numbers, the current time, and data from a network or database get in the way. The simplest cure is to **pass them in** as arguments, so the test can choose them: a [seeded generator](../../getting-started/python-basics/README.md#77-random-numbers-and-seeds), a function for the clock, a function that loads data. A **fake** is a simple stand-in that you write yourself. Save this as `tests/test_outside.py`:

```python
from datetime import datetime, timedelta

import numpy as np

def shuffled(n, rng):
    return rng.permutation(n)

def is_stale(last_seen, clock):
    return clock() - last_seen > timedelta(minutes=10)

def best_run(load_runs):
    return max(load_runs(), key=lambda run: run["accuracy"])["name"]

def test_same_seed_same_order():
    first = shuffled(10, np.random.default_rng(0))
    assert np.array_equal(first, shuffled(10, np.random.default_rng(0)))
    assert sorted(first) == list(range(10))        # nothing lost or repeated

def test_stale_only_after_ten_minutes():
    last = datetime(2026, 5, 1, 12, 0)
    assert not is_stale(last, clock=lambda: datetime(2026, 5, 1, 12, 10))
    assert is_stale(last, clock=lambda: datetime(2026, 5, 1, 12, 11))

def test_best_run_with_a_fake_loader():
    runs = [{"name": "base", "accuracy": 0.81}, {"name": "wide", "accuracy": 0.86}]
    assert best_run(lambda: runs) == "wide"                 # no file, no database
```

The real program passes `datetime.now` as the clock. When you cannot change a function's arguments, pytest's `monkeypatch` fixture replaces an attribute or environment variable for one test and then restores it. The standard library's [`unittest.mock`](https://docs.python.org/3/library/unittest.mock.html) builds **mocks**, stand-ins that also record how they were called. Replace the name where your code looks it up. Use both sparingly: if you replace most of what a function does and then assert that you got back what you told the mock to return, you have tested the mock.

**Check yourself:** (1) Why pass `clock` in instead of calling `datetime.now()` inside `is_stale`? (2) What is risky about a test full of mocks?

<details><summary>Answers</summary>

(1) The test can choose the time, including the exact ten-minute boundary. (2) It can pass while the real pieces fail to work together.

</details>

### 7. Kinds of tests and what coverage tells you

A **unit test** checks one function or class on its own. An **integration test** checks several parts together, such as reading a file and then summarising it. An **end-to-end test** runs the whole program the way a user would. A **regression test**, of any of these sizes, checks that a fixed bug has not come back. Write many unit tests and a few large ones: when a unit test fails, you know where to look.

**Coverage** records which lines of your code ran during the tests. It comes from a separate tool, installed with `python -m pip install coverage`. With `--branch` it also checks that each `if` went both ways. Save this as `tests/test_grading.py`:

```python
def pass_rate(scores, threshold):
    """Fraction of scores that are at least threshold."""
    passed = 0
    for score in scores:
        if score > threshold:
            passed += 1
    return passed / len(scores)

def test_pass_rate():
    assert pass_rate([0.2, 0.6, 0.9, 0.4], 0.5) == 0.5
```

```bash
python -m coverage run --branch -m pytest -q tests/test_grading.py
python -m coverage report --include="tests/test_grading.py"
```

```text
Name                    Stmts   Miss Branch BrPart  Cover
---------------------------------------------------------
tests/test_grading.py       8      0      4      0   100%
```

Every line and branch ran, and the function is still wrong: a score equal to the threshold should pass, so `>` should be `>=`. Coverage shows what **never ran**, which is useful to know. It cannot tell you whether the checks were good.

In **test-driven development** you write a failing test first, then just enough code to pass it, then tidy the code while the test stays green. It suits tasks where you can state the expected behaviour in advance, such as a parser or a metric. It suits a first exploration of a new dataset much less.

**Check yourself:** (1) A file has 40% coverage. What do you learn? (2) Which assertion would expose the bug in `pass_rate`?

<details><summary>Answers</summary>

(1) Much of it never runs in any test, so nothing checks it. (2) `assert pass_rate([0.5], 0.5) == 1.0`, a boundary case.

</details>

### 8. Debugging as a method

[Python Basics](../../getting-started/python-basics/README.md#9-debugging-habits) gave you the habits. Here they are as a procedure.

1. **Reproduce.** Find a command or input that makes the bug happen every time. Write it down.
2. **Shrink.** Cut the input and the code until removing anything more makes the bug vanish.
3. **Read the evidence.** Read the [traceback from the bottom](../../getting-started/python-basics/README.md#1-running-code-and-reading-errors), or compare the wrong value with the expected one.
4. **Guess, then test the guess.** Say it as a sentence that could be false: "the list has one item too few". Check it with a print, an assert or the debugger.
5. **Change one thing** and run again. If it did not help, undo it.
6. **Fix, then add a regression test** that fails without the fix and passes with it.

Halving is a fast way to shrink. If one value among thousands breaks a calculation, try each half and keep the one that still fails. Below, that takes 14 checks instead of up to 10,000, and it works when a single item causes the failure on its own.

```python
rows = ["0.5"] * 10_000
rows[7_321] = "0,7"               # one bad value, somewhere

while len(rows) > 1:
    half = len(rows) // 2
    first_half_fails = any("," in row for row in rows[:half])    # your failing check goes here
    rows = rows[:half] if first_half_fails else rows[half:]
print(rows)
```

```text
['0,7']
```

**Check yourself:** (1) Why reproduce a bug before changing code? (2) You changed three things and the bug is gone. What is the problem?

<details><summary>Answers</summary>

(1) Otherwise you cannot tell whether your change fixed it. (2) You do not know which change mattered, and the others may have added new bugs.

</details>

### 9. Tools: the debugger, logging and git bisect

#### 9.1 Pausing a program with pdb

Put `breakpoint()` on a line, and Python pauses there and starts **pdb**, its built-in debugger. At its `(Pdb)` prompt, `l` lists the code around the current line, `p expr` prints a value, and `w` shows where you are, as the chain of calls with the newest at the bottom. `n` runs the current line without pausing inside the functions it calls, `s` steps into the function called on it, `c` continues to the next breakpoint or the end, and `q` quits and stops the program.

Save this as `average.py`. It should print three moving averages and prints two.

```python
def moving_average(values, window):
    averages = []
    breakpoint()
    for start in range(len(values) - window):
        averages.append(sum(values[start:start + window]) / window)
    return averages

print(moving_average([2, 4, 6, 8], 2))
```

Run `python average.py`. This session is from Python 3.11, with the folder path trimmed. From Python 3.13 the debugger first stops on the `breakpoint()` line itself, so type `n` once before you start.

```text
> average.py(4)moving_average()
-> for start in range(len(values) - window):
(Pdb) p list(range(len(values) - window))
[0, 1]
(Pdb) n
> average.py(5)moving_average()
-> averages.append(sum(values[start:start + window]) / window)
(Pdb) c
[3.0, 5.0]
```

The windows should start at 0, 1 and 2, and the range offers only two starts. It should be `range(len(values) - window + 1)`.

**Post-mortem** debugging means looking around after a crash, at the line that raised. Use `python -m pytest --pdb` to open the debugger on a failing test, `python -m pdb script.py` and then `c` for a script, or `%debug` in a notebook cell after an error. Editors such as VS Code and PyCharm offer the same stepping with clickable breakpoints.

#### 9.2 Logging instead of print

A `print` is fine for a quick look, but you have to delete it afterwards. The `logging` module lets messages stay in the code, each with a **level** saying how important it is: `DEBUG` (detail for hunting a bug), `INFO` (normal progress), `WARNING` (something odd, but the program carries on), `ERROR` (an operation failed) and `CRITICAL` (the program may not be able to continue). Messages below the threshold you set are dropped, and the default threshold is `WARNING`.

```python
import logging
import sys

logger = logging.getLogger("trainer")
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s",
                    stream=sys.stdout)

logger.debug("batch %d loss %.3f", 3, 0.412)
logger.info("epoch %d finished", 1)
logger.warning("loss went up from %.3f to %.3f", 0.41, 0.55)
```

```text
INFO trainer: epoch 1 finished
WARNING trainer: loss went up from 0.410 to 0.550
```

The debug line stays hidden until you lower the level to `logging.DEBUG`. In a module, write `logger = logging.getLogger(__name__)`, and call `basicConfig` once, in the script you run. It does nothing if logging is already set up, as it may be in a notebook; `force=True` replaces the old setup. Inside an `except` block, `logger.exception(...)` logs the message with the traceback.

#### 9.3 Finding the guilty commit with git bisect

It worked last week, it fails now, and there are many commits in between. **`git bisect`** halves the history: it checks out a commit in the middle, you say whether it is good or bad, and it repeats. With a script that exits with code 0 for good and 1 for bad, Git can do all the answering.

The [notebook](notebook.ipynb) builds eight commits of a file `scores.py`, in which `mean([1, 2])` should give 1.5. Its script `check.py` exits with 0 if it does and with 1 if not. The script is left out of the commits, so it stays in place while Git switches between them.

```bash
git bisect start
git bisect bad                    # the current commit is broken
git bisect good HEAD~7            # the commit seven steps back worked
git bisect run python -B check.py
git bisect reset                  # go back to where you were
```

After testing three commits, `git bisect run` names the culprit. These lines are from its output, with Git 2.55:

```text
b936ab4c2b9711a10633f34b02266ba2b44cddbc is the first 'bad' commit
    Tidy up mean
```

`-B` stops Python saving compiled copies of your files, which can go stale when files are swapped within a second. [Small commits](../git-and-github/README.md#3-useful-commits-and-gitignore) make the answer far more useful.

**Check yourself:** (1) In pdb, what is the difference between `n` and `s`? (2) About how many commits does bisect test among 1,000?

<details><summary>Answers</summary>

(1) `s` goes inside the function being called; `n` runs the call and stops on the next line. (2) About 10, since each test halves the range.

</details>

### 10. Mini-project: a metric that flatters the model

A photo classifier answers "cat" or "dog", and you score it with **macro F1**. For one class, count the true positives (TP: predicted the class, correctly), false positives (FP: predicted it, wrongly) and false negatives (FN: missed it). Then `F1 = 2TP / (2TP + FP + FN)`, from 0 to 1. Macro F1 is the plain mean over the classes, so a rare class counts as much as a common one.

In a new folder, save this as `metrics.py`:

```python
def f1(labels, predictions, cls):
    tp = sum(y == cls and p == cls for y, p in zip(labels, predictions))
    fp = sum(y != cls and p == cls for y, p in zip(labels, predictions))
    fn = sum(y == cls and p != cls for y, p in zip(labels, predictions))
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0

def macro_f1(labels, predictions):
    """Plain mean of F1 over every class in the labels or the predictions."""
    classes = sorted(set(predictions))
    return sum(f1(labels, predictions, c) for c in classes) / len(classes)
```

Write the tests from the definition, working out each expected number by hand. Save this as `test_metrics.py`:

```python
import pytest
from metrics import macro_f1

def test_model_that_never_says_dog():
    labels      = ["cat", "cat", "cat", "dog"]
    predictions = ["cat", "cat", "cat", "cat"]
    # cat: TP 3, FP 1, FN 0 gives 6/7. dog: never found, so 0.
    assert macro_f1(labels, predictions) == pytest.approx(3 / 7)
```

Run `python -m pytest -q`. The test fails, although one with two perfect predictions would pass. The report includes:

```text
E         Obtained: 0.8571428571428571
E         Expected: 0.42857142857142855 ± 4.3e-07
```

The failing test reproduces the bug. Obtained is exactly double the expected value, as if only one class were averaged. Shrink to two examples, where the definition gives (2/3 + 0) / 2, or 1/3. Guess: "dog" is missing from `classes`. On the shrunk case, `macro_f1(["cat", "dog"], ["cat", "cat"])` returns 0.667 and `set(["cat", "cat"])` is `{'cat'}`, so the guess holds. Change one line to `classes = sorted(set(labels) | set(predictions))` and run the test again. It passes.

Keep the test, which is now a regression test. With the bug in place, a model that never finds a dog would have been reported at 0.86 instead of 0.43.

## Common mistakes

- **Copying the output into the expected value.** The test then confirms whatever the code does today, bugs included. Work the answer out yourself.
- **`assert (value > 0, "message")`.** A non-empty tuple is always true. Write `assert value > 0, "message"`.
- **Tests that depend on each other.** Each one should pass when run alone and in any order.
- **Using `assert` to check user input in the program.** Python skips `assert` lines when run with `-O`. Raise an exception there.

## Why this matters for AI/ML

Wrong training code often runs without any error. A shuffled label column or a metric that skips a class still produces numbers, and you may trust them for weeks.

### Tests for data

For a feature array `X` with four columns and a label array `y`, a few lines inside `test_` functions catch most loading mistakes:

| Check | Assertion |
|---|---|
| shape | `assert X.shape == (len(y), 4)` |
| missing values | `assert not np.isnan(X).any()` |
| label set | `assert set(y.tolist()) <= {0, 1, 2}` |
| value range | `assert X.min() >= 0 and X.max() <= 1` |
| no shared examples | `assert not {tuple(r) for r in X_train} & {tuple(r) for r in X_test}` |

The last one compares rows by content, because the same example can be stored twice in different positions.

### Tests for training code

On a tiny batch you can demand things that must be true of correct code: the output has the right shape, the loss falls, the model can **overfit** (memorise) a few examples, and the same seed gives the same result. A hand-written gradient can be compared with [finite differences](../../math/calculus-and-optimization/multivariable-calculus/README.md#curvature-saddle-points-and-gradient-checking), the slope measured by nudging one weight up and down.

```python
import numpy as np

rng = np.random.default_rng(1)
X, y = rng.normal(size=(4, 6)), rng.normal(size=4)    # a tiny batch

def loss(w):
    return np.mean((X @ w - y) ** 2)

def grad(w):
    return 2 * X.T @ (X @ w - y) / len(y)

w, h = np.zeros(6), 1e-5
assert (X @ w).shape == y.shape     # one prediction per example
numeric = [(loss(w + h * e) - loss(w - h * e)) / (2 * h) for e in np.eye(6)]
np.testing.assert_allclose(grad(w), numeric, rtol=1e-6)

for _ in range(500):              # can it memorise four examples?
    w -= 0.1 * grad(w)
assert loss(w) < 1e-6
```

"Same result" means on the same machine with the same library versions. Other setups may differ in the last digits or more, and some GPU operations vary from run to run unless you ask your framework for deterministic ones.

### Testing code is not evaluating a model

A test asks whether the code does what it says, on tiny inputs with known answers, and it passes or fails. [Evaluation](../../machine-learning/knn-and-model-evaluation/README.md) asks how good the predictions are on data the model did not learn from, and it gives a score. A model can score poorly while every test passes. A high score can also come from a bug, such as test examples leaking into training.

## Summary

A test runs code on a known case and checks the result; pytest finds and runs such tests and shows where one failed. Choose typical, boundary, empty and invalid cases, compare computed decimals with a tolerance, and pass in anything that varies. Coverage shows what never ran. When something breaks, reproduce it, shrink it, test one guess at a time, and leave a regression test behind. `pdb`, logging and `git bisect` help you see what happened and when. Next comes [Software Design and Patterns](../software-design-and-patterns/README.md).

## Further reading

Official documentation and free books are listed in [resources.md](resources.md).

## Practice

- [Notebook](notebook.ipynb): run and change the ideas on this page.

  | Lesson section | Notebook section |
  |---|---|
  | 2 to 5. Tests, cases, tolerances, fixtures | 1. First tests, 2. A failing report, 3. Boundary cases, 4. Tolerances, 5. Parametrize, 6. Fixtures |
  | 6 and 7. Outside influences, coverage | 7. Seeds, 8. A fake loader, 9. Full coverage, one bug |
  | 8, 9 and AI/ML | 10. pdb, 11. Logging, 12. git bisect, 13. Tiny batch, 14. Gradient check |

- [Exercises](exercises/problems.md) (with [solutions](exercises/solutions.md)): ten problems, easy to harder.
- [Assignment](assignment.md): write tests from a specification and find the bugs planted in a small data and metrics module.

---

[← Previous: Clean Code and Refactoring](../clean-code-and-refactoring/README.md) | [Next: Software Design and Patterns →](../software-design-and-patterns/README.md)
