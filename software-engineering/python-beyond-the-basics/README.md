# Python Beyond the Basics

**Course:** [Software Engineering](../README.md) · **Hands-on:** [notebook.ipynb](notebook.ipynb) · **Practice:** [exercises](exercises/problems.md), [assignment](assignment.md)

A script that works on ten tidy rows often breaks on a real file. A row is cut short, a list changes when nobody meant to change it, or the data no longer fits in memory. This topic covers the parts of Python that deal with these problems, and ends with a small command-line tool that turns a messy log of training runs into a report.

## Learning goals

By the end of this topic you can:

- predict whether changing one variable will change another, and copy data when you need to;
- pick a list, tuple, set or dictionary for a job, and write comprehensions that stay readable;
- write functions with flexible arguments and type hints, and generators that produce one item at a time;
- read and write text, CSV and JSON files without losing data by accident;
- handle the errors you expect and let the others surface;
- split code into modules and run it as a command-line script.

## Prerequisites

- [Python Basics](../../getting-started/python-basics/README.md), especially its sections on [containers](../../getting-started/python-basics/README.md#3-lists-tuples-and-dictionaries), [loops](../../getting-started/python-basics/README.md#4-decisions-and-loops), [functions](../../getting-started/python-basics/README.md#5-functions) and [imports](../../getting-started/python-basics/README.md#6-modules-and-imports).
- Python 3.10 or newer, and a [terminal](../../getting-started/setup/README.md#1-the-terminal-in-ten-minutes) for section 8 and the assignment.

## Outline

The data itself: [names and mutability](#1-names-objects-and-mutability), [containers](#2-choosing-a-container), [comprehensions](#3-comprehensions), [functions](#4-functions-in-more-depth), [generators](#5-iterators-and-generators). The outside world: [files](#6-files-csv-and-json), [exceptions](#7-exceptions), [modules](#8-modules-packages-and-scripts), then a [mini-project](#9-mini-project-a-run-report).

> [!NOTE]
> **Concept ownership.** This topic teaches mutability, sets, comprehensions, generators, file handling, CSV and JSON, exceptions, modules and packages, and type hints in full. Later topics recap them and link back (see the [ownership map](../../docs/design-notes.md)).

| Left for later | Where |
|---|---|
| Classes and objects of your own | [Object-Oriented Programming](../object-oriented-programming/README.md) |
| Tests and the debugger | [Testing and Debugging](../testing-and-debugging/README.md) |
| Code style and refactoring | [Clean Code and Refactoring](../clean-code-and-refactoring/README.md) |
| Threads and `asyncio` | [Concurrency in Python](../concurrency-in-python/README.md) |

## Key intuition

| Word | Meaning |
|---|---|
| object | a value living in memory, such as one particular list |
| name | a label that points at an object (what you have been calling a variable) |
| mutable | can be changed after it is created: lists, dictionaries, sets |
| immutable | cannot be changed: numbers, strings, tuples |

Many surprises in this topic come from one fact: **assignment never copies**. It points a name at an object that already exists. Blocks within a section share one session, and some create files, so run them in an empty practice folder.

### 1. Names, objects and mutability

Python Basics showed that [`b = a` does not copy a list](../../getting-started/python-basics/README.md#3-lists-tuples-and-dictionaries). `==` asks whether two objects have **equal contents**. `is` asks whether two names point at **the very same object**; keep it for checks such as `x is None`.

A **shallow** copy (`a.copy()`, `a[:]`, `list(a)`) is a new outer list holding the same inner objects; `copy.deepcopy` also copies what is inside.

```python
import copy

a = [["cnn"], ["vit"]]
b = a                        # a second name for the same list
shallow, deep = a.copy(), copy.deepcopy(a)
print(b is a, shallow is a, shallow == a)
a[0].append("augmented")     # change an inner list
print(shallow[0])
print(deep[0])
```

```text
True False True
['cnn', 'augmented']
['cnn']
```

A parameter is one more name for the object you passed in, so **changing that object** is visible to the caller, while assigning to the parameter only moves the local name. A default value is created **once**, when the `def` line runs, and calls that rely on it share it. This is the **mutable default trap**: below, both `record` calls return the same list. Default to `None` instead.

```python
def add_bias(features):
    features.append(1.0)          # changes the caller's list
    features = [0.0]              # moves the local name only

def record(loss, history=[]):     # trap: one list shared by all calls
    history.append(loss)
    return history

def record_fixed(loss, history=None):
    if history is None:
        history = []              # a new list each time
    history.append(loss)
    return history

row = [0.5, 0.2]
add_bias(row)
print(row)
print(record(0.9), record(0.7))
print(record_fixed(0.9), record_fixed(0.7))
```

```text
[0.5, 0.2, 1.0]
[0.9, 0.7] [0.9, 0.7]
[0.9] [0.7]
```

**Check yourself:** (1) After `point = (1, [2])` and `point[1].append(3)`, what is `point`? (2) Why can a function never change the number held by the caller's variable?

<details><summary>Answers</summary>

(1) `(1, [2, 3])`. The tuple still holds the same two objects, and one of them is a list, which can change. (2) Numbers are immutable, so the function can only point its local name at another number.

</details>

### 2. Choosing a container

Use a **list** for items in order, a **tuple** for a small fixed group such as `(height, width)`, a **dictionary** to look values up by key, and a **set** for unique items. Set operations mirror the ones in math: `&` (in both), `|` (in either), `-` (in the first only) and `^` (in exactly one). An empty set is `set()`, because `{}` is an empty dictionary.

```python
train_ids = {"img01", "img02", "img03", "img04"}
test_ids = {"img04", "img05"}
print(sorted(train_ids & test_ids))
```

```text
['img04']
```

The shared ID means test data has leaked into training. The `collections` module has two more helpers: `Counter` counts items, and `defaultdict` creates a starting value the first time you touch a missing key.

```python
from collections import Counter, defaultdict

labels = ["cat", "dog", "cat", "bird", "cat", "dog"]
print(Counter(labels).most_common(2))
positions = defaultdict(list)            # a missing key starts as []
for i, label in enumerate(labels):
    positions[label].append(i)
print(dict(positions))
```

```text
[('cat', 3), ('dog', 2)]
{'cat': [0, 2, 4], 'dog': [1, 5], 'bird': [3]}
```

Set items and dictionary keys must be **hashable**: Python computes a number from the value, its hash, to decide where to store it. Strings, numbers and tuples of these work; lists do not. `x in some_list` compares items one by one, while `x in some_set` jumps to where the hash points and on average takes about the same time at any size.

```python
import timeit

ids = [f"img{i:06d}" for i in range(100_000)]
id_set, wanted = set(ids), "img099999"     # the last item: worst case for the list
for name, box in [("list", ids), ("set", id_set)]:
    seconds = timeit.timeit("wanted in box", globals=globals(), number=1000)
    print(f"{name}: {seconds:.5f} s for 1000 lookups")
```

```text
list: 0.91375 s for 1000 lookups
set: 0.00002 s for 1000 lookups
```

Your numbers will differ. A gap of thousands of times is typical at this size, not guaranteed. Building the set costs time and memory, so it pays off when you look things up many times.

**Check yourself:** (1) Which container should hold millions of already processed image IDs? (2) Why print `sorted(...)` and not the set itself?

<details><summary>Answers</summary>

(1) A set, because each membership test stays fast as it grows. (2) A set has no guaranteed order, so strings can print in a different order on the next run.

</details>

### 3. Comprehensions

You have seen [list comprehensions](../../getting-started/python-basics/README.md#4-decisions-and-loops). The same pattern builds dictionaries and sets. An `if` at the end **filters** items out; `x if condition else y` at the front **chooses a value** for every item.

```python
scores = {"resnet_small": 0.81, "resnet_large": 0.86, "vit_small": 0.84}
good = {name: acc for name, acc in scores.items() if acc > 0.83}
families = {name.split("_")[0] for name in scores}
verdicts = ["keep" if acc > 0.83 else "drop" for acc in scores.values()]

print(good)
print(sorted(families))
print(verdicts)
```

```text
{'resnet_large': 0.86, 'vit_small': 0.84}
['resnet', 'vit']
['drop', 'keep', 'keep']
```

Several `for` parts read left to right like nested loops: `[v for batch in batches for v in batch]` flattens a list of lists. Past one `for` and one `if`, a plain loop is often easier to follow. Choose the loop too when each item needs several steps, when something can fail and needs its own message, or when the point is an action such as saving a file.

**Check yourself:** (1) What is `{n % 3 for n in range(10)}`? (2) Write one line that lower-cases every non-empty string in `words`.

<details><summary>Answers</summary>

(1) `{0, 1, 2}`, since a set keeps each remainder once. (2) `[w.lower() for w in words if w]`

</details>

### 4. Functions in more depth

Beyond [default and keyword arguments](../../getting-started/python-basics/README.md#5-functions), `*args` collects extra positional arguments into a tuple and `**kwargs` collects extra keyword arguments into a dictionary. At a call the stars work the other way: `**config` unpacks a dictionary into keyword arguments.

A **lambda** is a small unnamed function written as one expression, mostly used as the `key` of `sorted`, `min` and `max` to say what to compare. A key that returns a tuple sorts by its first part and breaks ties with the next.

```python
def report(title, *metrics, **details):
    print(title, metrics, details)

config = {"seed": 7, "optimizer": "adam"}
report("run 3", 0.81, **config)

runs = [("baseline", 0.81, 12.5), ("augmented", 0.86, 30.0), ("small", 0.81, 4.0)]
ranked = sorted(runs, key=lambda run: (-run[1], run[2]))  # accuracy down, minutes up
best, *others = ranked           # first item, then the rest as a list
print(best)
```

```text
run 3 (0.81,) {'seed': 7, 'optimizer': 'adam'}
('augmented', 0.86, 30.0)
```

**Type hints** note what a function expects and returns, as in `list[str]` and `-> float` below. With a docstring, they tell a reader how to call it without reading the body.

```python
def accuracy(predictions: list[str], labels: list[str]) -> float:
    """Return the fraction of predictions that match their labels."""
    correct = sum(p == t for p, t in zip(predictions, labels, strict=True))
    return correct / len(labels)

print(accuracy(["cat", "dog"], ["cat", "cat"]))
print(accuracy("cat", "cot"))
```

```text
0.5
0.6666666666666666
```

The last line passes plain strings and still runs, because Python **does not enforce hints**. Editors and checkers such as mypy read them and can warn you beforehand. `float | None` means "a float or `None`". `strict=True` makes `zip` raise an error if the lengths differ, where plain `zip` silently drops the extras.

**Check yourself:** (1) Inside `report`, what type is `metrics`? (2) What does `accuracy((1, 2), (1, 3))` return, given the hints say lists?

<details><summary>Answers</summary>

(1) A tuple. `details` is a dictionary. (2) `0.5`. The hints do not stop or convert anything.

</details>

### 5. Iterators and generators

A `for` loop calls `iter()` on an object to get an **iterator**, then calls `next()` on it until the iterator raises `StopIteration` to say nothing is left. A **generator** is the easy way to write your own: a function that uses `yield`. Calling it runs none of its code. Each `next` runs it up to the following `yield`, hands out that value and pauses there.

```python
def batches(items, size):
    for start in range(0, len(items), size):
        yield items[start:start + size]

loader = batches(["a", "b", "c", "d", "e"], 2)
print(next(loader))
print(list(loader))
print(list(loader))

squares = (n * n for n in range(4))     # a generator expression
print(sum(squares), sum(squares))
```

```text
['a', 'b']
[['c', 'd'], ['e']]
[]
14 0
```

A generator can be used **only once**, hence the empty results. A **generator expression** looks like a list comprehension in round brackets and computes each value only when asked. For a million squares, `sys.getsizeof` reports over 8 million bytes for the list's slots alone and a few hundred bytes for the generator. This laziness lets you **process a file larger than your memory**. A file object is already an iterator over lines, so `for line in f:` holds only a small piece of the file at a time, and a generator can clean each line and pass it on. The [mini-project](#9-mini-project-a-run-report) does this with CSV rows.

**Check yourself:** (1) When is a list the better choice? (2) A function contains `yield`. What do you get when you call it?

<details><summary>Answers</summary>

(1) When you need the length, indexing, or more than one pass. (2) A generator object. The body starts when something asks for the first value.

</details>

### 6. Files, CSV and JSON

A `Path` from `pathlib` names a file or folder, `/` joins its parts, and a `with open(...)` block closes the file when it ends, even after an error. The **mode** says what you will do: `"r"` reads (the default), `"a"` appends, `"x"` creates a file and fails if it exists, and `"w"` writes. `"w"` **erases an existing file the moment it opens**. Add `b`, as in `"rb"`, for raw bytes such as images. In text mode Python converts between characters and bytes using an **encoding**. Pass `encoding="utf-8"` every time: before Python 3.15 the default depended on the computer's settings.

```python
from pathlib import Path

Path("experiments").mkdir(exist_ok=True)
log = Path("experiments") / "notes.txt"
with open(log, "w", encoding="utf-8") as f:
    f.write("run 1 started\n")
with open(log, "a", encoding="utf-8") as f:
    f.write("run 1 finished\n")
print(log.read_text(encoding="utf-8").splitlines())

open(log, "w", encoding="utf-8").close()             # open for writing, write nothing
print(repr(log.read_text(encoding="utf-8")))
```

```text
['run 1 started', 'run 1 finished']
''
```

**CSV** is a table as plain text. Use the `csv` module, because a value may itself contain a comma or a line break, and open the file with `newline=""` so the module can handle line endings. **JSON** stores nested dictionaries, lists, strings, numbers, booleans and `null`, which suits settings and reports.

```python
import csv, json

with open("runs.csv", "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["run", "accuracy", "note"])
    writer.writeheader()
    writer.writerow({"run": "base", "accuracy": 0.81, "note": "first, rough"})
with open("runs.csv", encoding="utf-8", newline="") as f:
    print(next(csv.DictReader(f)))

text = json.dumps({"layers": (64, 32), "resume": None, "augment": True})
print(text)
```

```text
{'run': 'base', 'accuracy': '0.81', 'note': 'first, rough'}
{"layers": [64, 32], "resume": null, "augment": true}
```

The accuracy came back from CSV as the string `'0.81'`: CSV has no types, so convert each field yourself. JSON keeps numbers and booleans, but a tuple becomes a list. Its `loads` reads a string back, and `dump` and `load` work with open files.

**Check yourself:** (1) A program opens `results.csv` with `"w"` and crashes before writing. What is in the file? (2) A CSV field says `10`. What is `row["epochs"] * 2`?

<details><summary>Answers</summary>

(1) Nothing. The old contents were erased on opening. (2) The string `'1010'`. Convert with `int(row["epochs"])` first.

</details>

### 7. Exceptions

When an operation cannot continue, Python raises an exception, and unhandled ones end the program with a traceback, which you [read from the bottom up](../../getting-started/python-basics/README.md#1-running-code-and-reading-errors). In a `try` statement, `except` runs when that kind of error happens, `else` when there was none, and `finally` in every case, for cleanup. `raise` reports a problem yourself: say what arrived and what was expected.

```python
def check_accuracy(text):
    try:
        value = float(text)
    except ValueError:
        print(f"not a number: {text!r}")
    else:
        if not 0 <= value <= 1:
            raise ValueError(f"accuracy {value} is outside 0 to 1")
        print("ok", value)
    finally:
        print("checked")

check_accuracy("n/a")
try:
    check_accuracy("81")
except ValueError as err:
    print(err)
```

```text
not a number: 'n/a'
checked
checked
accuracy 81.0 is outside 0 to 1
```

**Catch the narrowest exception you can handle**, such as `FileNotFoundError`, or a tuple: `except (KeyError, ValueError):`. A bare `except:` catches everything, including your typos and the `KeyboardInterrupt` sent when you try to stop a program.

```python
def mean_score(scores):
    try:
        return sum(scores) / len(scroes)     # typo
    except:                                  # hides the typo
        return 0.0

print(mean_score([0.8, 0.9]))
```

```text
0.0
```

You get a score of zero and no error, so you might blame the model. With `except ZeroDivisionError:`, the case it was meant for, Python would have raised a `NameError` pointing at the typo. `except Exception:` is narrower than a bare `except:` but still swallows that `NameError`.

**Check yourself:** (1) Does `finally` run if the `try` block executes `return`? (2) Which exception fits `open(path)` for a file that may not exist?

<details><summary>Answers</summary>

(1) Yes, on the way out. (2) `FileNotFoundError`.

</details>

### 8. Modules, packages and scripts

Any `.py` file is a module, and a folder of modules with an `__init__.py` file (it can be empty) is a **package**. Put an empty `__init__.py` and this `labels.py` in a folder `cleaning/`:

```python
def normalise(label: str) -> str:
    """Strip surrounding spaces and lower-case a label."""
    return label.strip().lower()


if __name__ == "__main__":
    print(normalise("  Cat "))
```

Code run from the folder above `cleaning/` can now import it with `from cleaning.labels import normalise`. Python sets `__name__` to `"__main__"` in the file you run, and to the module's name in a file you import. Code under that `if` therefore runs with `python cleaning/labels.py` (it prints `cat`) and stays quiet on import. The [mini-project](#9-mini-project-a-run-report) adds the other half of a command-line tool, reading settings with `argparse`.

Apart from modules built into the interpreter, `import` searches the folders in `sys.path` in order. The first is the folder of the script you ran (the current folder in an interactive session or with `python -m`), ahead of the standard library and installed packages. So your own `csv.py` or `random.py` can hide the standard module. A module is loaded once per session: restart a notebook kernel after editing one. List third-party packages with exact versions in `requirements.txt`, one per line, such as `numpy==2.4.6`. [Setup](../../getting-started/setup/README.md#4-how-pip-works) explains `pip` and environments.

**Check yourself:** (1) What is `__name__` inside `labels.py` when another file imports it? (2) Why can a file of yours named `json.py` cause trouble?

<details><summary>Answers</summary>

(1) `"cleaning.labels"`, so its test line does not print. (2) Its folder is searched before the standard library, so `import json` can pick up your file.

</details>

### 9. Mini-project: a run report

You keep one CSV line per training run, and the file has collected damage: text for a number, a missing model name, a duplicate, an impossible accuracy and a truncated line. This command-line tool reads one row at a time, logs why it skips a row, and writes a JSON summary.

Save this as `runs_log.csv`:

```text
run_id,model,accuracy
r001,baseline,0.812
r002,baseline,n/a
r003,augmented,0.861
r004,,0.840
r001,baseline,0.812
r005,small,1.7
r006,small
r007, Augmented ,0.874
```

Save this as `run_report.py`:

```python
"""Summarise a messy CSV of training runs as JSON."""
import argparse
import csv
import json
import logging
from collections import Counter, defaultdict


def parse_row(row: dict, seen: set[str]) -> tuple[str, str, float]:
    """Return (run_id, model, accuracy), or raise ValueError."""
    if None in row or None in row.values():   # extra or missing fields
        raise ValueError("wrong number of columns")
    run_id, model = row["run_id"].strip(), row["model"].strip().lower()
    if not run_id or not model:
        raise ValueError("missing run_id or model")
    if run_id in seen:
        raise ValueError(f"duplicate run_id {run_id}")
    accuracy = float(row["accuracy"])         # ValueError for text
    if not 0 <= accuracy <= 1:
        raise ValueError(f"accuracy {accuracy} is outside 0 to 1")
    return run_id, model, accuracy


def read_runs(path: str, skipped: list[int]):
    """Yield good rows one at a time and log the bad ones."""
    seen = set()
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                run_id, model, accuracy = parse_row(row, seen)
            except ValueError as err:
                logging.warning("line %d skipped: %s", reader.line_num, err)
                skipped.append(reader.line_num)
            else:
                seen.add(run_id)
                yield model, accuracy


def main():
    parser = argparse.ArgumentParser(description="Summarise training runs.")
    parser.add_argument("input", help="CSV file with one run per row")
    parser.add_argument("--out", default="summary.json", help="report file")
    args = parser.parse_args()
    logging.basicConfig(format="%(levelname)s: %(message)s")

    skipped, runs, best = [], Counter(), defaultdict(float)
    for model, accuracy in read_runs(args.input, skipped):
        runs[model] += 1
        best[model] = max(best[model], accuracy)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"runs": runs, "best_accuracy": best, "skipped_lines": skipped}, f)
    print(f"{len(runs)} models, {len(skipped)} rows skipped")


if __name__ == "__main__":
    main()
```

The `argparse` module reads what you type after the script name: `input` is required, `--out` is optional with a default, and `--help` is written for you. `logging.warning` writes to the error stream, apart from normal output. Save both files in one folder and run:

```bash
python run_report.py runs_log.csv
```

```text
WARNING: line 3 skipped: could not convert string to float: 'n/a'
WARNING: line 5 skipped: missing run_id or model
WARNING: line 6 skipped: duplicate run_id r001
WARNING: line 7 skipped: accuracy 1.7 is outside 0 to 1
WARNING: line 8 skipped: wrong number of columns
2 models, 5 rows skipped
```

The file `summary.json` holds one line, wrapped here to fit. `Counter` and `defaultdict` are kinds of dictionary, so `json` can write them.

```json
{"runs": {"baseline": 1, "augmented": 2},
 "best_accuracy": {"baseline": 0.812, "augmented": 0.874},
 "skipped_lines": [3, 5, 6, 7, 8]}
```

## Common mistakes

- **`backup = data` as a backup.** It is the same object. Copy it, deeply if it is nested.
- **`history=[]` in a `def` line.** Use `None` and create the list inside.
- **`x = items.sort()`.** `sort` changes the list and returns `None`. `sorted(items)` returns a new list.
- **Looping over a generator twice.** The second pass is empty.
- **Opening with `"w"` to add a line.** Use `"a"`.
- **Trusting CSV types.** Every value arrives as a string.
- **A bare `except:`.** The error still happened; you have only hidden it.

## Why this matters for AI/ML

### Data loaders and shared data

Training code feeds a model one small group of examples, a **batch**, at a time. A loader that yields batches reads files as it goes, so the dataset can be far larger than memory, and you loop over PyTorch's `DataLoader` in the same way. Shared lists cause quiet data bugs: if an augmentation function appends flipped images to the list it receives, and that list is the training set, the set grows on every pass over the data. Return a new list instead.

### Scripts, logs and configs

Training is often run as `python train.py --lr 0.001 --epochs 20`, with `argparse` reading the values. Saving settings as JSON and appending a row of metrics per run to a CSV file lets you compare and reproduce experiments. Check labels while loading and raise `ValueError` on an unknown one: a misspelling such as `dgo` can otherwise become a third class that you find only after training.

## Summary

Names point at objects, so a change to a mutable object is seen through every name for it. Sets and dictionaries find things by hash, and generators produce values on demand, once. With files, name the encoding and remember that `"w"` erases. Catch specific exceptions, and split code into modules that run as tools. Next comes [Git and GitHub](../git-and-github/README.md), for keeping the history of your code.

## Further reading

Official documentation and free books are listed in [resources.md](resources.md).

## Practice

- [Notebook](notebook.ipynb): run and change the ideas on this page.

  | Lesson section | Notebook section |
  |---|---|
  | 1. Names and mutability | 1. Aliases and copies, 2. The default trap |
  | 2 and 3. Containers and comprehensions | 3. Sets, 4. Lookup timing, 5. Counting labels, 6. Comprehensions |
  | 4 and 5. Functions and generators | 7. Arguments and hints, 8. Batches and memory |
  | 6 to 8. Files, errors, modules | 9. CSV and JSON, 10. Exceptions, 11. A module and a script |

- [Exercises](exercises/problems.md) (with [solutions](exercises/solutions.md)): ten problems, easy to harder.
- [Assignment](assignment.md): build a package and a command-line tool that cleans sensor logs.

---

[← Previous: Review and Project](../../math/probability-and-statistics/review-and-project/README.md) | [Next: Git and GitHub →](../git-and-github/README.md)
