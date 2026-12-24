# Solutions: Python Beyond the Basics

Worked answers to the [problems](problems.md). Back to the [topic](../README.md). Other correct solutions exist.

## 1. Three rows of weights

`[[0.0] * 3] * 2` repeats **one** inner list twice. Both rows are the same object, so a change through `weights[0]` shows in `weights[1]`. A comprehension builds a new inner list on every pass.

```python
weights = [[0.0] * 3] * 2
weights[0][0] = 1.0
print(weights, weights[0] is weights[1])

weights = [[0.0] * 3 for _ in range(2)]
weights[0][0] = 1.0
print(weights, weights[0] is weights[1])
```

```text
[[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]] True
[[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]] False
```

The inner `[0.0] * 3` is harmless because numbers are immutable.

## 2. A tag that will not leave

Both lines print `['baseline', 'augmented']`. The default list is created once, and `first` and `second` are two names for it.

```python
def tag_run(name, tags=None):
    if tags is None:
        tags = []
    tags.append(name)
    return tags

print(tag_run("baseline"))
print(tag_run("augmented"))
print(tag_run("extra", ["kept"]))
```

```text
['baseline']
['augmented']
['kept', 'extra']
```

## 3. Three annotators

"At least two" is the union of the three pairwise overlaps.

```python
ann = {"a1", "a2", "a3", "a5"}
bo = {"a2", "a3", "a4"}
cy = {"a3", "a5", "a6"}

print(sorted(ann & bo & cy))
print(sorted(ann - bo - cy))
print(sorted((ann & bo) | (ann & cy) | (bo & cy)))
```

```text
['a3']
['a1']
['a2', 'a3', 'a5']
```

## 4. Mean scores

The `if scores` part drops the empty list before the division, since an empty list counts as false.

```python
results = {"cat": [0.9, 0.7], "dog": [0.6], "bird": []}
means = {name: sum(scores) / len(scores) for name, scores in results.items() if scores}
print(means)
```

```text
{'cat': 0.8, 'dog': 0.6}
```

## 5. Majority vote

`zip(*predictions)` unpacks the list of lists into three arguments, so each step gives the three votes for one image. With three models and two labels there can be no tie. With more labels, `most_common` would give a tie to the label seen first.

```python
from collections import Counter

def vote(predictions):
    return [Counter(votes).most_common(1)[0][0] for votes in zip(*predictions, strict=True)]

print(vote([["cat", "dog", "dog", "cat"],
            ["cat", "cat", "dog", "dog"],
            ["dog", "dog", "dog", "cat"]]))
```

```text
['cat', 'dog', 'dog', 'cat']
```

## 6. Leaderboard

A tuple key compares the first part, then the second. The minus sign turns "high to low" into the normal ascending order.

```python
models = [("wide", 0.91, 90), ("tiny", 0.88, 4), ("deep", 0.91, 45), ("base", 0.88, 12)]
ranked = sorted(models, key=lambda m: (-m[1], m[2]))
best, *others = [name for name, _, _ in ranked]
print(best)
print(others)
```

```text
deep
['wide', 'tiny', 'base']
```

## 7. Running mean

A total and a count are all the memory needed.

```python
def running_mean(values):
    total = 0.0
    for count, value in enumerate(values, start=1):
        total += value
        yield total / count

print(list(running_mean(v for v in [4, 8, 6, 2])))
print(list(running_mean([])))
```

```text
[4.0, 6.0, 6.0, 5.0]
[]
```

## 8. Coldest and warmest

`defaultdict(list)` would work, but it keeps every temperature. Updating a minimum and a maximum keeps memory proportional to the number of cities.

```python
import csv
import json

def summarise(csv_path, json_path):
    result = {}
    with open(csv_path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if not row["temp_c"]:
                continue
            temp = float(row["temp_c"])
            entry = result.setdefault(row["city"], {"min": temp, "max": temp})
            entry["min"] = min(entry["min"], temp)
            entry["max"] = max(entry["max"], temp)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f)

with open("temps.csv", "w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["city", "temp_c"])
    writer.writerows([["Oslo", -3], ["Washington, D.C.", 8], ["Oslo", ""], ["Oslo", 2]])

summarise("temps.csv", "temps.json")
with open("temps.json", encoding="utf-8") as f:
    print(json.load(f))
```

```text
{'Oslo': {'min': -3.0, 'max': 2.0}, 'Washington, D.C.': {'min': 8.0, 'max': 8.0}}
```

`setdefault` returns the entry for the key, inserting the given one first if the key is new.

## 9. A careful config loader

`json.JSONDecodeError` is a kind of `ValueError`. Catching it and raising with `from err` adds the file name and keeps the line and column details. A missing file is the only error that means "use the defaults".

```python
import json

def load_config(path, defaults):
    config = dict(defaults)               # a copy, never the caller's dictionary
    try:
        with open(path, encoding="utf-8") as f:
            config.update(json.load(f))
    except FileNotFoundError:
        pass
    except json.JSONDecodeError as err:
        raise ValueError(f"{path} is not valid JSON") from err
    return config

defaults = {"lr": 0.001, "epochs": 10}
config = load_config("missing.json", defaults)
config["epochs"] = 99
print(config, defaults)

with open("good.json", "w", encoding="utf-8") as f:
    f.write('{"epochs": 3}')
print(load_config("good.json", defaults))

with open("broken.json", "w", encoding="utf-8") as f:
    f.write('{"epochs": 3,}')
try:
    load_config("broken.json", defaults)
except ValueError as err:
    print(err)
    print(type(err.__cause__).__name__)
```

```text
{'lr': 0.001, 'epochs': 99} {'lr': 0.001, 'epochs': 10}
{'lr': 0.001, 'epochs': 3}
broken.json is not valid JSON
JSONDecodeError
```

If the function returned `defaults` itself, the line `config["epochs"] = 99` would change the defaults for every later call. `dict(defaults)` is a shallow copy, which is enough while the values are numbers and strings. Use `copy.deepcopy` if they are lists or dictionaries.

## 10. A small pipeline

Each generator asks the one before it for a single item at a time, so only one batch is in memory.

```python
def lines(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                yield line

def parse(lines, bad):
    for line in lines:
        try:
            yield float(line)
        except ValueError:
            bad.append(line)

def batches(values, size):
    batch = []
    for value in values:
        batch.append(value)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch

with open("losses.txt", "w", encoding="utf-8") as f:
    print("# run 7", "0.9", "0.8", "", "oops", "0.7", "0.6", "0.5", "0,4", "0.3",
          sep="\n", file=f)

bad = []
for batch in batches(parse(lines("losses.txt"), bad), 3):
    print(batch, round(sum(batch) / len(batch), 3))
print("unreadable:", bad)
```

```text
[0.9, 0.8, 0.7] 0.8
[0.6, 0.5, 0.3] 0.467
unreadable: ['oops', '0,4']
```
