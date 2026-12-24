# Solutions: Clean Code and Refactoring

Worked answers to the [problems](problems.md). Back to the [topic](../README.md). Other good answers exist, especially for names. Each block runs on its own.

## 1. Names

The function counts the scores that reach a threshold.

```python
def count_confident(scores, threshold):
    """Return how many scores are at least the threshold."""
    return sum(score >= threshold for score in scores)

assert count_confident([0.2, 0.9, 0.5], 0.5) == 2
assert count_confident([], 0.5) == 0
print("check passed")
```

```text
check passed
```

`True` counts as 1 in a sum. The score equal to the threshold is counted, as before, because the test is still `>=`.

## 2. Guard clauses

```python
def check_sample(label, pixels):
    if pixels is None:
        return "missing image"
    if len(pixels) == 0:
        return "empty image"
    if not label:
        return "no label"
    return "ok"

cases = [("cat", None), ("cat", []), ("", [1]), (None, [1]), ("cat", [1]), ("", [])]
recorded = ["missing image", "empty image", "no label", "no label", "ok", "empty image"]
assert [check_sample(label, pixels) for label, pixels in cases] == recorded
print("check passed")
```

```text
check passed
```

The order of the guards matters. A sample with no label and no pixels must still report the image problem, and the last case checks that. Writing `if not pixels` for the first guard would merge "missing" and "empty", which changes the behaviour.

## 3. Mystery numbers

```python
import math

SECONDS_PER_IMAGE = 0.004
SECONDS_PER_HOUR = 3600
CHECKPOINT_OVERHEAD = 1.1     # 10 percent extra for saving checkpoints

def training_hours(image_count, epochs):
    seconds = image_count * epochs * SECONDS_PER_IMAGE
    return seconds / SECONDS_PER_HOUR * CHECKPOINT_OVERHEAD

assert math.isclose(training_hours(50_000, 10), 0.6111111111111112)
assert math.isclose(training_hours(1, 1), 1.2222222222222222e-06)
print("check passed")
```

```text
check passed
```

If you regroup the arithmetic, for example by combining two constants first, the last digits of a result can change. `math.isclose` accepts that and still catches a wrong factor. When you rename `t`, update the check too.

## 4. Comments that mislead

```python
MIN_SCORE = 0.6

def confident(predictions):
    """Return the labels whose score is at least MIN_SCORE."""
    return [label for label, score in predictions if score >= MIN_SCORE]

sample = [("cat", 0.95), ("dog", 0.55), ("owl", 0.6)]
assert confident(sample) == ["cat", "owl"]
assert confident.__doc__ and confident.__doc__.splitlines()[0].endswith(".")
print("check passed")
```

```text
check passed
```

The old comment said 0.5 and the code used 0.6. The check pins what the code **does**, so 0.6 stays. Ask whoever owns the threshold which value was meant, and if it was 0.5, change it in a separate commit. The commented-out line is deleted, since Git has the old version.

## 5. Separate calculation from printing

```python
import contextlib
import io

def parse_losses(text):
    """Return (epoch, loss) pairs, ignoring blank and comment lines."""
    pairs = []
    for line in text.splitlines():
        if line.strip() == "" or line.startswith("#"):
            continue
        epoch, loss = line.split(",")
        pairs.append((int(epoch), float(loss)))
    return pairs

def best_epoch(pairs):
    """Return the first pair with the lowest loss, or None if there are no pairs."""
    return min(pairs, key=lambda pair: pair[1], default=None)

def main(text):
    pairs = parse_losses(text)
    print(f"{len(pairs)} epochs read")
    best = best_epoch(pairs)
    if best is not None:
        print(f"best epoch {best[0]} with loss {best[1]:.3f}")

def printed(text):
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        main(text)
    return buffer.getvalue()

assert printed("# epoch,loss\n1,0.9\n2,0.4\n\n3,0.4\n") == "3 epochs read\nbest epoch 2 with loss 0.400\n"
assert printed("") == "0 epochs read\n"
print("check passed")
```

```text
check passed
```

Epochs 2 and 3 tie. The old loop kept the first one because it used `<`, and `min` also returns the first of equal items. `parse_losses` and `best_epoch` can now be checked without capturing any output.

## 6. Merge or keep apart?

```python
def loss_line(split, losses):
    return f"{split}: last {losses[-1]:.3f}, lowest {min(losses):.3f}"

def accuracy_line(values):
    return f"accuracy: last {values[-1]:.3f}, highest {max(values):.3f}"

assert loss_line("train", [0.9, 0.4, 0.5]) == "train: last 0.500, lowest 0.400"
assert loss_line("val", [1.1, 0.8]) == "val: last 0.800, lowest 0.800"
assert accuracy_line([0.5, 0.8, 0.7]) == "accuracy: last 0.700, highest 0.800"
print("check passed")
```

```text
check passed
```

Training and validation losses are reported by one rule. Accuracy improves upwards, so its line follows a different one. A single function could take `min` or `max` and a word as parameters, but with three short lines that is harder to read than two functions.

## 7. A parameter group

```python
from dataclasses import dataclass
from itertools import product

def old_job_line(model, batch_size, epochs, augment):
    name = f"{model}-bs{batch_size}-e{epochs}"
    if augment:
        name += "-aug"
    return name

@dataclass(frozen=True)
class JobConfig:
    model: str
    batch_size: int
    epochs: int
    augment: bool = False

def job_line(config: JobConfig) -> str:
    suffix = "-aug" if config.augment else ""
    return f"{config.model}-bs{config.batch_size}-e{config.epochs}{suffix}"

for values in product(["cnn", "vit"], [16, 64], [1, 20], [False, True]):
    assert job_line(JobConfig(*values)) == old_job_line(*values)
print("check passed")
```

```text
check passed
```

`product` yields every combination, 16 here, so both branches are checked. After the check passes, change the callers to pass a `JobConfig` and delete `old_job_line`.

## 8. A refactoring that was not one

The value `0` is the missing case. `or` replaces every **falsy** value (`0`, `None`, an empty string), while the old code replaced only a missing key or `None`.

```python
def old_limit(config):
    if "max_steps" in config and config["max_steps"] is not None:
        return config["max_steps"]
    return 1000

def shortened(config):
    return config.get("max_steps") or 1000

def new_limit(config):
    limit = config.get("max_steps")
    return 1000 if limit is None else limit

print(old_limit({"max_steps": 0}), shortened({"max_steps": 0}))
for config in [{}, {"max_steps": 50}, {"max_steps": None}, {"max_steps": 0}]:
    assert old_limit(config) == new_limit(config), config
print("check passed")
```

```text
0 1000
check passed
```

A setting of 0 steps, perhaps meant as "evaluate only", would have trained for 1000.

## 9. Measure the nesting

```python
import ast

SOURCE = """
def count_bad(rows):
    bad = 0
    for row in rows:
        bad += sum(value < 0 for value in row or [])
    return bad
"""

BLOCKS = (ast.If, ast.For, ast.While, ast.With, ast.Try)

def max_depth(node):
    deepest = 0
    for child in ast.iter_child_nodes(node):
        depth = max_depth(child) + isinstance(child, BLOCKS)
        deepest = max(deepest, depth)
    return deepest

assert max_depth(ast.parse(SOURCE)) <= 2
namespace = {}
exec(SOURCE, namespace)
assert namespace["count_bad"]([[1, -2], [], [-3, -4, 5]]) == 3
print(max_depth(ast.parse(SOURCE)), "check passed")
```

```text
1 check passed
```

The `or []` keeps what `if row:` did for a row that is `None`: skip it. Dropping the `if` without it would turn such a row into a `TypeError`, a change that the given check would not notice. In `max_depth`, `isinstance` gives `True`, which adds as 1. An `elif` is stored as an `if` inside the previous `else`, so this function counts it as one level deeper.

## 10. Split a class

```python
from dataclasses import dataclass, field

class Tracker:
    def __init__(self):
        self.runs = {}

    def load(self, text):
        for line in text.splitlines():
            if line:
                run, loss = line.split()
                self.runs.setdefault(run, []).append(float(loss))

    def best(self, run):
        return min(self.runs[run])

    def csv(self):
        rows = ["run,steps,best"]
        for run in sorted(self.runs):
            rows.append(f"{run},{len(self.runs[run])},{self.best(run)}")
        return "\n".join(rows)

def old_report(text):
    tracker = Tracker()
    tracker.load(text)
    return tracker.csv()

@dataclass
class Run:
    name: str
    losses: list[float] = field(default_factory=list)

    @property
    def best(self) -> float:
        return min(self.losses)

def parse_log(text: str) -> list[Run]:
    runs = {}
    for line in text.splitlines():
        if line:
            name, loss = line.split()
            runs.setdefault(name, Run(name)).losses.append(float(loss))
    return [runs[name] for name in sorted(runs)]

def to_csv(runs: list[Run]) -> str:
    rows = [f"{run.name},{len(run.losses)},{run.best}" for run in runs]
    return "\n".join(["run,steps,best", *rows])

def new_report(text):
    return to_csv(parse_log(text))

for text in ["", "b 0.5\na 0.9\nb 0.3\n\na 0.7", "solo 2"]:
    assert new_report(text) == old_report(text), repr(text)
print(new_report("b 0.5\na 0.9\nb 0.3"))
```

```text
run,steps,best
a,1,0.9
b,2,0.3
```

Reading, storing and writing can now change separately. A JSON writer would be one more function next to `to_csv`. Once the check passes, delete `Tracker` and `old_report`, and keep the recorded strings as the expected values.
