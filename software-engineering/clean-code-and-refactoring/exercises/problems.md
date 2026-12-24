# Exercises: Clean Code and Refactoring

Ten problems, easy to harder. Each comes with code that runs and a check written with `assert`. Save each block as its own file, such as `ex01.py`, run it, change the code and run it again. A check that passes prints a line, and one that fails stops with an error. In problems 4, 7, 9 and 10 the check fails until you have written your part. Worked answers are in [solutions.md](solutions.md). Give each problem a real attempt before you open them.

Back to the [topic](../README.md).

## Warm up

**1. Names.** This function works, but its names say nothing. Work out what it does, then rename the function, its parameters and its variables. Update the names in the check, and leave the expected values alone.

```python
def f(a, b):
    c = 0
    for d in a:
        if d >= b:
            c += 1
    return c

assert f([0.2, 0.9, 0.5], 0.5) == 2
assert f([], 0.5) == 0
print("check passed")
```

**2. Guard clauses.** Rewrite `check_sample` with early returns, so that no `if` sits inside another.

```python
def check_sample(label, pixels):
    if pixels is not None:
        if len(pixels) > 0:
            if label:
                result = "ok"
            else:
                result = "no label"
        else:
            result = "empty image"
    else:
        result = "missing image"
    return result

cases = [("cat", None), ("cat", []), ("", [1]), (None, [1]), ("cat", [1]), ("", [])]
recorded = ["missing image", "empty image", "no label", "no label", "ok", "empty image"]
assert [check_sample(label, pixels) for label, pixels in cases] == recorded
print("check passed")
```

**3. Mystery numbers.** The function estimates training time: 0.004 seconds per image, plus 10 percent for saving checkpoints. Replace the bare numbers with named constants. The check uses `math.isclose`; why is that safer than `==` here?

```python
import math

def t(n, e):
    return n * e * 0.004 / 3600 * 1.1

assert math.isclose(t(50_000, 10), 0.6111111111111112)
assert math.isclose(t(1, 1), 1.2222222222222222e-06)
print("check passed")
```

## Core

**4. Comments that mislead.** One comment here is wrong, one repeats the code and some code is commented out. Clean it up, give the number a name and add a docstring. The last assertion fails until you do.

```python
def confident(predictions):
    # make an empty list
    out = []
    # loop over predictions
    for label, score in predictions:
        # keep scores above 0.5
        if score >= 0.6:
            # out.append((label, score))
            out.append(label)
    return out

sample = [("cat", 0.95), ("dog", 0.55), ("owl", 0.6)]
assert confident(sample) == ["cat", "owl"]
assert confident.__doc__ and confident.__doc__.splitlines()[0].endswith(".")
print("check passed")
```

**5. Separate calculation from printing.** Split `main` into a function that parses the text, one that finds the best epoch and a short `main` that prints. The check records what is printed, so it works whatever you do inside.

```python
import contextlib
import io

def main(text):
    best = None
    count = 0
    for line in text.splitlines():
        if line.strip() == "" or line.startswith("#"):
            continue
        epoch, loss = line.split(",")
        count += 1
        if best is None or float(loss) < best[1]:
            best = (int(epoch), float(loss))
    print(f"{count} epochs read")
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

**6. Merge or keep apart?** Two of these functions share a rule and one only looks similar. Merge what belongs together. You may change the function names in the check, but not the expected strings.

```python
def train_line(losses):
    return f"train: last {losses[-1]:.3f}, lowest {min(losses):.3f}"

def val_line(losses):
    return f"val: last {losses[-1]:.3f}, lowest {min(losses):.3f}"

def accuracy_line(values):
    return f"accuracy: last {values[-1]:.3f}, highest {max(values):.3f}"

assert train_line([0.9, 0.4, 0.5]) == "train: last 0.500, lowest 0.400"
assert val_line([1.1, 0.8]) == "val: last 0.800, lowest 0.800"
assert accuracy_line([0.5, 0.8, 0.7]) == "accuracy: last 0.700, highest 0.800"
print("check passed")
```

**7. A parameter group.** Write a frozen dataclass `JobConfig` and a function `job_line(config)` that gives the same text as `old_job_line`. Put your code where the comment is. Keep `old_job_line` until the check passes.

```python
from dataclasses import dataclass
from itertools import product

def old_job_line(model, batch_size, epochs, augment):
    name = f"{model}-bs{batch_size}-e{epochs}"
    if augment:
        name += "-aug"
    return name

# write JobConfig and job_line here

for values in product(["cnn", "vit"], [16, 64], [1, 20], [False, True]):
    assert job_line(JobConfig(*values)) == old_job_line(*values)
print("check passed")
```

## Harder

**8. A refactoring that was not one.** Someone shortened `old_limit` to `new_limit`, and the check passes. Add cases until it fails, explain the difference and fix `new_limit`.

```python
def old_limit(config):
    if "max_steps" in config and config["max_steps"] is not None:
        return config["max_steps"]
    return 1000

def new_limit(config):
    return config.get("max_steps") or 1000

for config in [{}, {"max_steps": 50}, {"max_steps": None}]:
    assert old_limit(config) == new_limit(config), config
print("check passed")
```

**9. Measure the nesting.** `max_depth` should return how many `if`, `for`, `while`, `with` and `try` blocks are nested inside each other in the deepest place. Fill in its body. Then reduce the depth of the function in `SOURCE` to 2 or less without changing what it returns.

```python
import ast

SOURCE = """
def count_bad(rows):
    bad = 0
    for row in rows:
        if row:
            for value in row:
                if value < 0:
                    bad += 1
    return bad
"""

BLOCKS = (ast.If, ast.For, ast.While, ast.With, ast.Try)

def max_depth(node):
    ...  # your code; ast.iter_child_nodes(node) gives the nodes inside a node

assert max_depth(ast.parse(SOURCE)) == 4
namespace = {}
exec(SOURCE, namespace)
assert namespace["count_bad"]([[1, -2], [], [-3, -4, 5]]) == 3
print("check passed")
```

When your rewrite is in `SOURCE`, change `== 4` in the check to `<= 2`.

**10. Split a class.** `Tracker` reads text, stores losses, calculates and writes CSV. Write `parse_log(text)`, a small class or dataclass that holds one run's losses and knows its best value, and `to_csv(runs)`. Join them in `new_report(text)`. The check compares it with the old class.

```python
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

# write parse_log, a class for one run, to_csv and new_report here

for text in ["", "b 0.5\na 0.9\nb 0.3\n\na 0.7", "solo 2"]:
    assert new_report(text) == old_report(text), repr(text)
print(new_report("b 0.5\na 0.9\nb 0.3"))
```
