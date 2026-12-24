# Clean Code and Refactoring

**Course:** [Software Engineering](../README.md) · **Hands-on:** [notebook.ipynb](notebook.ipynb) · **Practice:** [exercises](exercises/problems.md), [assignment](assignment.md)

Your training script works. Three weeks later a teammate asks you to count the failed runs too, and you spend an hour working out what `res2` holds before you dare to touch it. This topic is about writing code that can be changed safely, and improving existing code without breaking what it does. It ends with a messy report script cleaned up in five checked, committed steps.

## Learning goals

By the end of this topic you can:

- choose names that say what a value means, including its unit;
- write functions that do one job, return early and keep calculation apart from input and output;
- write comments and docstrings that explain why;
- run a formatter and a linter, and say what they cannot judge;
- spot common code smells and pick a named move to fix each one;
- refactor in small steps, with a recorded check that shows the behaviour stayed the same.

## Prerequisites

- [Python Beyond the Basics](../python-beyond-the-basics/README.md): [functions](../python-beyond-the-basics/README.md#4-functions-in-more-depth), [exceptions](../python-beyond-the-basics/README.md#7-exceptions) and [modules](../python-beyond-the-basics/README.md#8-modules-packages-and-scripts).
- [Object-Oriented Programming](../object-oriented-programming/README.md), mainly [dataclasses](../object-oriented-programming/README.md#6-dataclasses) and [composition](../object-oriented-programming/README.md#8-composition).
- [Git and GitHub](../git-and-github/README.md): commits, branches and pull requests.
- Python 3.10 or newer. Section 6 also uses Ruff (`pip install ruff`).

## Outline

[Why clean code](#1-what-clean-code-buys-you), [names](#2-names), [functions](#3-functions), [comments](#4-comments-and-docstrings), [constants and duplication](#5-constants-and-duplication), [style tools](#6-style-and-tools), [code smells](#7-code-smells), [refactoring](#8-refactoring-in-small-steps), [review and maintenance](#9-code-review-debt-and-maintenance), then the [mini-project](#mini-project-cleaning-up-a-report-script).

> [!NOTE]
> **Concept ownership.** This topic teaches naming, function design, comments, style tools, code smells, refactoring, technical debt and code review in full. Later topics recap them and link back (see the [ownership map](../../docs/design-notes.md)).

| Left for later | Where |
|---|---|
| pytest and the debugger | [Testing and Debugging](../testing-and-debugging/README.md) |
| SOLID, coupling and design patterns | [Software Design and Patterns](../software-design-and-patterns/README.md) |
| Running the linter automatically | [Docker, Deployment and CI/CD](../docker-deployment-and-ci-cd/README.md) |

## Key intuition

| Word | Meaning |
|---|---|
| behaviour | what someone using the code can observe: results, output, files, errors |
| refactoring | changing the structure of code without changing its behaviour |
| code smell | a visible sign that something may be hard to change |
| characterization check | a check that records what the code does now |
| formatter, linter | tools that fix the layout of code, and that report likely mistakes |
| technical debt | extra work later, caused by a shortcut or a muddle now |

### 1. What clean code buys you

Code is read much more often than it is written, a point [PEP 8](https://peps.python.org/pep-0008/), Python's style guide, starts from. You read it to fix a bug, to add a feature, or to work out which formula produced a number in your report.

So judge code by one practical question: **how easily can a reader change it safely?** That reader, often you a month later, has to find the place to edit, understand what it does now and tell what else the edit will affect. Readability is partly a matter of judgement. Two careful programmers may disagree about a name or about splitting a function. The guidelines below are strong defaults, and you should break one when following it would make the code harder to understand.

**Check yourself:** (1) A script is short and clever, and its author cannot explain one line of it a week later. Is it clean? (2) Two versions give the same results. What could make one better?

<details><summary>Answers</summary>

(1) No. Nobody can change that line with confidence. (2) How easily the next person can understand and change it.

</details>

### 2. Names

A good name answers "what is this?" without sending the reader elsewhere.

| Instead of | Write | What the new name adds |
|---|---|---|
| `t` | `timeout_s` | the meaning and the unit (seconds) |
| `flag` | `has_converged` | a boolean that reads as a yes or no question |
| `data2` | `validation_losses` | which data; the plural says "many" |
| `process()` | `drop_empty_rows()` | the action, as a verb |

Put the **unit** in the name whenever a number could be read two ways: `size_mb`, `delay_ms`, `angle_deg`. For booleans, prefixes such as `is_`, `has_` and `should_` help, and positive names avoid puzzles like `if not is_not_ready`.

The further a name reaches, the more it must say. `i` in a two-line loop is clear, `x` and `y` are fine inside a formula, and `_` marks a value you ignore. A module-level `n` used in twenty places is a riddle. Avoid names that hide built-ins, such as `list`, `id` or `sum`.

```python
def images_per_second(image_count: int, elapsed_ms: float) -> float:
    elapsed_s = elapsed_ms / 1000
    return image_count / elapsed_s

print(images_per_second(image_count=640, elapsed_ms=2500))
```

```text
256.0
```

**Check yourself:** (1) What would you rename in `lr = 0.001; t = 30; f = True`? (2) Is `i` a bad name?

<details><summary>Answers</summary>

(1) `lr` is a well-known short form for learning rate and can stay. `t` and `f` need names such as `timeout_s` and `should_shuffle`. (2) Not for a loop index used over a few lines.

</details>

### 3. Functions

Give a function **one job**. If the honest name needs "and", as in `load_and_plot_and_save`, split it.

A **side effect** is anything a function does besides returning a value: changing an argument or a global variable, writing a file, printing. Some are the whole point, but a **hidden** one surprises the caller. A function called `shares(counts)` that also overwrites `counts` will catch someone out. If changing the argument is intended, say so in the name and return `None`, as `list.sort` does.

**Return early.** A **guard clause** handles one special case at the top and returns, so the normal case is not buried under layers of `if`.

```python
def batch_status(batch, labels):
    if batch:
        if len(batch) == len(labels):
            return "ready"
        else:
            return "length mismatch"
    else:
        return "empty"

def batch_status_flat(batch, labels):
    if not batch:
        return "empty"
    if len(batch) != len(labels):
        return "length mismatch"
    return "ready"

for batch, labels in [([], []), ([1], []), ([1], [0])]:
    assert batch_status(batch, labels) == batch_status_flat(batch, labels)
    print(batch_status_flat(batch, labels))
```

```text
empty
length mismatch
ready
```

**Take few arguments.** A call like `run_name("cnn", 0.001, 32, 7)` is unreadable, and swapping two numbers raises no error. When values travel together, group them in a [dataclass](../object-oriented-programming/README.md#6-dataclasses). A `*` in a parameter list, as in `def save(path, *, overwrite=False)`, also helps: callers have to write `overwrite=True` by name.

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class TrainConfig:
    lr: float = 0.01
    batch_size: int = 32
    seed: int = 0

def run_name(model: str, config: TrainConfig) -> str:
    return f"{model}-lr{config.lr}-bs{config.batch_size}-s{config.seed}"

print(run_name("cnn", TrainConfig(lr=0.001, seed=7)))
```

```text
cnn-lr0.001-bs32-s7
```

**Separate calculation from input and output.** A function that reads a file, computes a mean and prints it can be checked only with a file and your eyes. A function that takes a list and returns the mean can be checked in one line and reused. Keep reading and printing in a thin outer layer, as the [mini-project](#mini-project-cleaning-up-a-report-script) does.

**Check yourself:** (1) Why is `total = add_item(cart, item)` suspicious if `add_item` also changes `cart`? (2) Where do the error cases go in a function with guard clauses?

<details><summary>Answers</summary>

(1) The line reads as computing a total, so the change to `cart` is easy to miss. (2) First, each with its own `return` or `raise`.

</details>

### 4. Comments and docstrings

The code already says **what** happens. A comment earns its place by saying **why**: a reason, a warning, a source, a unit. `count += 1  # add one to count` repeats the code, and the next edit can make such a comment false.

A **docstring** is a string placed first inside a module, class or function. It tells a caller how to use it, and `help()` shows it. [PEP 257](https://peps.python.org/pep-0257/) asks for triple double quotes and a summary line that ends in a period and reads as a command ("Return", not "Returns").

```python
POWER_CUT_READING = -999.0

def mean_temperature(readings_c: list[float]) -> float | None:
    """Return the mean of the valid readings, or None if there are none."""
    # The logger writes -999.0 after a power cut. It is not a temperature.
    valid = [r for r in readings_c if r != POWER_CUT_READING]
    if not valid:
        return None
    return sum(valid) / len(valid)

print(mean_temperature([20.0, -999.0, 22.0]))
```

```text
21.0
```

Fix or delete a **stale** comment as soon as you see it, because readers believe comments. Delete **commented-out code** too. Git keeps every committed version, and `git log -S "some text"` lists the commits that added or removed that text.

**Check yourself:** (1) Is `# loop over the rows` useful? (2) You remove a function you might want again. Must you keep it as a comment?

<details><summary>Answers</summary>

(1) No, the `for` line says it. (2) No. If it was committed, Git has it.

</details>

### 5. Constants and duplication

A **magic number** is a bare value whose meaning the reader has to guess. Give it a name, written in capitals to show that it is not meant to change, and say where it comes from.

```python
import math

CLASS_COUNT = 100
CHANCE_LOSS = math.log(CLASS_COUNT)   # cross-entropy of a uniform guess
print(round(CHANCE_LOSS, 3), 4.2 < CHANCE_LOSS)
```

```text
4.605 True
```

`if loss < 4.6` would hide both the reason and the link to the number of classes. Numbers whose role is obvious, such as the `0` in a running total, need no name.

**Duplication** is risky because someone will fix one copy and miss the other. Before merging two pieces, ask whether they express **the same rule**. If they must always change together, merge them: the pixel scaling used for training and for prediction is one rule ([example below](#one-preprocessing-step-two-copies)). If they only look alike today, keep them apart. A batch size limit of 512 set by GPU memory and an upload limit of 512 files set by a web form will change for different reasons. A shared function that keeps growing flags such as `if for_upload` has probably joined two rules. When you cannot tell yet, waiting for a third copy is a reasonable rule of thumb.

**Check yourself:** (1) Should `IMAGE_SIZE = 224` and `LOG_EVERY = 224` share a constant? (2) Two files compute accuracy with identical lines. Merge them?

<details><summary>Answers</summary>

(1) No. The equal values are a coincidence. (2) Yes, if both mean the same accuracy. A fix to one definition should reach both.

</details>

### 6. Style and tools

[PEP 8](https://peps.python.org/pep-0008/) in brief: indent with 4 spaces; keep lines at 79 characters or fewer (teams often choose another limit); use `snake_case` for functions and variables, `CapWords` for classes and `UPPER_CASE` for constants; put imports at the top; compare with `is None`. A project's own consistent style takes priority.

Let tools handle the mechanical part. A **formatter** rewrites layout. A **linter** reads code without running it and reports likely mistakes. [Ruff](https://docs.astral.sh/ruff/) does both, and its settings go in `pyproject.toml`, the project's configuration file:

```toml
[tool.ruff.lint]
select = ["E", "F", "B", "I"]
```

`select` lists the rule families: `E` for style errors, `F` for mistakes such as unused names, `B` for common bug patterns and `I` for import order. Choose them explicitly, since Ruff's default set has changed between releases. Save this as `messy.py` beside that file:

```python
import sys, math

def area( r,history=[] ):
    tau=6.283
    history.append( r )
    return math.pi*r**2
```

```text
$ ruff check --output-format concise messy.py
messy.py:1:1: E401 [*] Multiple imports on one line
messy.py:1:1: I001 [*] Import block is un-sorted or un-formatted
messy.py:1:8: F401 [*] `sys` imported but unused
messy.py:3:21: B006 Do not use mutable data structures for parameter defaults
messy.py:4:5: F841 Local variable `tau` is assigned to but never used
Found 5 errors.
[*] 3 fixable with `--fix` (2 unsafe fixes available with `--fix --unsafe-fixes`).
```

That output is from Ruff 0.17.8. The command `ruff format messy.py` rewrites the layout (add `--diff` to preview it). It turns the `def` line into `def area(r, history=[]):` and spaces out the body, but leaves `sys` and the mutable default as they were. The command `ruff check --fix` applies the fixes Ruff considers safe. Read the diff afterwards, and commit reformatting separately from other changes so that reviewers can see the real ones.

The tools cannot tell whether a name is honest, a function does one job or the formula is right. With the settings above, `ruff check` passes the ugly script in the mini-project. A **type checker** such as [mypy](../python-beyond-the-basics/README.md#4-functions-in-more-depth) is a third tool: it reads type hints and reports values of the wrong type before you run anything.

**Check yourself:** (1) Which tool removes the unused `import sys`? (2) Does a clean `ruff check` mean the code is correct?

<details><summary>Answers</summary>

(1) The linter, with `ruff check --fix`. The formatter only changes layout. (2) No. It means that no selected rule matched.

</details>

### 7. Code smells

A **code smell** is a hint that code may be hard to change. It is a reason to look closer, and sometimes the code turns out to be fine.

| Smell | Sign | Usual remedy |
|---|---|---|
| duplication | the same fix is needed in two places | one shared function |
| long function | you scroll to read it, or it needs section comments | extract functions |
| long parameter list | calls are a row of unlabelled values | group them in a dataclass |
| deep nesting | the main work sits several indents in | guard clauses, extract a function |
| mystery number | `* 0.85` with no explanation | named constant |
| unclear name | `tmp`, `data2`, `do_it` | rename |
| dead code | never called, or commented out | delete it |
| class that does everything | loads, computes, plots and saves | split the class |

**Check yourself:** (1) Is a 60-line function always a problem? (2) Which smell is `calculate(a, b, c, d, e, f)`?

<details><summary>Answers</summary>

(1) No. A flat list of 60 simple settings may be perfectly clear. (2) A long parameter list, plus unclear names.

</details>

### 8. Refactoring in small steps

**Refactoring** changes the internal structure of code to make it easier to understand and cheaper to modify, **without changing its observable behaviour**. Adding a feature or fixing a bug changes behaviour, so it is a different job and belongs in a different commit.

Work in a loop: make one small change, check that the behaviour is the same, and commit. If the check fails, undo the change and try a smaller one.

The safety net comes first. A **characterization check** records what the code does **now**, whether or not that is what it should do. Its value depends on the inputs you give it.

```python
def old_label(name, tags):
    s = name
    for t in tags:
        if t != "":
            s = s + "_" + t
    return s.lower()

def new_label(name, tags):            # looks equivalent
    return "_".join([name, *tags]).lower()

cases = [("CNN", []), ("CNN", ["aug", "v2"]), ("ViT", ["", "v2"])]
for name, tags in cases:
    before, after = old_label(name, tags), new_label(name, tags)
    print(before, after, "same" if before == after else "DIFFERENT")
```

```text
cnn cnn same
cnn_aug_v2 cnn_aug_v2 same
vit_v2 vit__v2 DIFFERENT
```

Without the third case, the change would have passed. Include empty values, boundaries and odd inputs, and aim to reach every branch.

Refactorings have names, mostly from [Martin Fowler's catalog](https://refactoring.com/catalog/), and the names make good commit messages.

| Move | What you do |
|---|---|
| rename | change a name everywhere it is used |
| extract function | move a block into a function named for its purpose |
| introduce a constant | replace an unexplained value with a name |
| guard clauses | replace nested conditionals with early returns |
| introduce a parameter object | replace values that travel together with a dataclass |
| split a class | move one group of related attributes and methods into its own class |

To split a class, look for methods that use only some of the attributes. Move that group into a new class, or into plain functions, and let the old class hold one if it still needs it ([composition](../object-oriented-programming/README.md#8-composition)). Your editor's "rename symbol" command is safer than find and replace, which also hits strings and unrelated words.

**Check yourself:** (1) You notice a bug while refactoring. What do you do? (2) The check passes. Is the behaviour certainly unchanged?

<details><summary>Answers</summary>

(1) Note it, finish the step, and fix it later in its own commit. (2) Only for the inputs and outputs the check covers.

</details>

### 9. Code review, debt and maintenance

Leave code alone when it is about to be deleted, when it works and nobody needs to read or change it, when you have no way to check its behaviour and cannot build one, or when a release is hours away. Refactoring pays off where changes happen.

**Technical debt** is Ward Cunningham's [metaphor](https://martinfowler.com/bliki/TechnicalDebt.html) for muddled code: each later change costs extra, like interest, until you clean it up. **Legacy code** is inherited code that is risky to change; Michael Feathers uses the term for code without tests.

Changing software after it is in use is **maintenance**, often sorted into four kinds: **corrective** (fix a crash on an empty file), **adaptive** (replace a function that a library removed), **perfective** (improve it for its users, such as a new report column) and **preventive** (restructure a module before it causes trouble).

**Code review** means another person reads your change before it is merged, usually in a [pull request](../git-and-github/README.md#8-working-with-other-people). A reviewer asks whether it does what the description says, including the awkward cases; whether it is more complicated than the problem needs; whether names are clear and comments explain why; and whether some check would fail if it broke.

As the author, keep pull requests small and about one thing, and say what changed, why, and how you checked it. As the reviewer, comment on **the code, not the person**, and give a reason: "This reads the file twice; could `load` return both values?" is useful, and "you always overcomplicate things" is not. Mark small preferences as optional, and say what was done well. If a reviewer is confused, improve the code before explaining it in the thread.

**Check yourself:** (1) Why is a 40-line pull request easier to review than a 900-line one? (2) Rewrite: "You forgot the empty case."

<details><summary>Answers</summary>

(1) The reviewer can hold all of it in mind and check each line. (2) "This raises `ZeroDivisionError` for an empty list. Should it return `None`?"

</details>

## Mini-project: cleaning up a report script

A script summarises training results. The data are invented. In an empty folder, run `git init` and save this as `runs.py`:

```python
RUNS = [("baseline", "0.70", "done"), ("baseline", "0.74", "done"),
        ("augment", "0.86", "done"), ("augment", "0.91", "done"),
        ("augment", "", "done"), ("wide", "0.95", "failed"),
        ("wide", "0.82", "done"), ("wide", "8.3", "done"),
        ("tiny", "0.80", "done")]
```

Save this as `report.py`. It works.

```python
from runs import RUNS


def f(d):
    res = {}
    for r in d:
        if r[1] != "":
            if r[2] == "done":
                if float(r[1]) <= 1:
                    if r[0] not in res:
                        res[r[0]] = []
                    res[r[0]].append(float(r[1]))
    out = []
    for k in res:
        s = 0
        for v in res[k]:
            s = s + v
        m = s / len(res[k])
        if m >= 0.8:
            out.append([k, len(res[k]), m, max(res[k]), "ok"])
        else:
            out.append([k, len(res[k]), m, max(res[k]), "low"])
    out.sort(key=lambda x: -x[2])
    print("model     runs  mean   best   verdict")
    for x in out:
        print("%-9s %4d  %.3f  %.3f  %s" % (x[0], x[1], x[2], x[3], x[4]))
    n = 0
    for k in res:
        n = n + len(res[k])
    print(str(len(d) - n) + " rows skipped")


f(RUNS)
```

### Pin the behaviour

Save this as `check.py`. The first run records what `report.py` prints; later runs compare with that record. It runs the script from outside, so renaming things inside cannot break the check.

```python
import subprocess
import sys
from pathlib import Path

done = subprocess.run([sys.executable, "report.py"],
                      capture_output=True, text=True, check=True)
record = Path("expected.txt")
if not record.exists():                              # the first run records
    record.write_text(done.stdout, encoding="utf-8")
assert done.stdout == record.read_text(encoding="utf-8"), "output changed:\n" + done.stdout
print("output matches the record")
```

Run `python check.py` once. The record in `expected.txt` reads:

```text
model     runs  mean   best   verdict
augment      2  0.885  0.910  ok
wide         1  0.820  0.820  ok
tiny         1  0.800  0.800  ok
baseline     2  0.720  0.740  low
3 rows skipped
```

Put `__pycache__/` in `.gitignore` and commit everything, including `expected.txt`, with the message "Record the report output before refactoring". After each step below, run `python check.py` again, and commit only when it prints `output matches the record`.

### Five small steps

1. "Rename f and its one-letter variables". `f` becomes `report`, `res` becomes `accuracies`, and `r[0]`, `r[1]`, `r[2]` become `for model, text, status in runs`.
2. "Name the pass mark". Add `PASS_MARK = 0.8` and use it in the comparison.
3. "Extract usable_accuracy with early returns". The three nested `if` statements become a function with a guard clause.
4. "Separate summarising from printing". A new `summarise(runs)` groups and calculates, and `report` becomes `print_report`, which only prints. The adding loop becomes `sum(values)`.
5. "Return ModelSummary objects from summarise". Readers no longer have to remember what `row[2]` is. This is the final file, after `ruff format`:

```python
from dataclasses import dataclass

from runs import RUNS

PASS_MARK = 0.8


@dataclass(frozen=True)
class ModelSummary:
    model: str
    runs: int
    mean: float
    best: float

    @property
    def verdict(self) -> str:
        return "ok" if self.mean >= PASS_MARK else "low"


def usable_accuracy(text: str, status: str) -> float | None:
    """Return the accuracy of a finished run, or None to skip the row."""
    if text == "" or status != "done":
        return None
    accuracy = float(text)
    return accuracy if accuracy <= 1 else None


def summarise(runs: list[tuple[str, str, str]]) -> list[ModelSummary]:
    """Group usable rows by model and return summaries, highest mean first."""
    accuracies = {}
    for model, text, status in runs:
        accuracy = usable_accuracy(text, status)
        if accuracy is not None:
            accuracies.setdefault(model, []).append(accuracy)
    summaries = [
        ModelSummary(model, len(values), sum(values) / len(values), max(values))
        for model, values in accuracies.items()
    ]
    return sorted(summaries, key=lambda s: -s.mean)


def print_report(summaries: list[ModelSummary], total_rows: int) -> None:
    """Print one line per model and the number of rows skipped."""
    print("model     runs  mean   best   verdict")
    for s in summaries:
        print(f"{s.model:<9} {s.runs:>4}  {s.mean:.3f}  {s.best:.3f}  {s.verdict}")
    print(f"{total_rows - sum(s.runs for s in summaries)} rows skipped")


if __name__ == "__main__":
    print_report(summarise(RUNS), len(RUNS))
```

The last line of `usable_accuracy` keeps the original test `<= 1`. Writing `if accuracy > 1: return None` looks equivalent, but both comparisons are false for `nan` ("not a number"), so it would let `nan` through. In `summarise`, `setdefault` returns the list stored under `model`, creating an empty one first if needed.

Now make a mistake on purpose: change `>=` to `>` in `verdict` and run the check. It stops with `AssertionError: output changed:` and prints the new table, where `tiny` reads `low`. The mistake was caught because `tiny` sits exactly on the pass mark. Restore the file with `git restore report.py`. The check says nothing about inputs that `runs.py` lacks, such as a negative accuracy, which both versions accept. Report that as a bug and fix it in a separate commit.

## Common mistakes

- **Refactoring and changing behaviour in one commit.** When the output differs, you cannot tell which change did it.
- **One giant rewrite.** Nothing runs for a day, and there is no good point to go back to.
- **Editing the record to make the check pass.** A changed output is the warning you wanted.
- **Merging code that only looks alike.** The shared function fills up with flags.

## Why this matters for AI/ML

### From a messy notebook to a module

A notebook keeps every variable in memory, whatever order you ran the cells in. A cell run twice can halve your data twice, and a deleted cell's variables live on until the kernel restarts. Before trusting a result, **restart the kernel and run all cells**. Then move stable code into functions in a `.py` module, import it into the notebook, and leave only exploration and plots in the cells.

### One preprocessing step, two copies

When training code and serving code (the program that answers real requests) each have their own preprocessing, the copies drift apart. Nothing crashes, but the model receives different numbers.

```python
def scale_for_training(pixel):
    return (pixel - 127.5) / 127.5

def scale_for_serving(pixel):       # copied, later "tidied"
    return pixel / 255

print(scale_for_training(255), scale_for_serving(255))
print(scale_for_training(0), scale_for_serving(0))
```

```text
1.0 1.0
-1.0 0.0
```

The white pixel agrees, so a quick look would miss it. Keep one function in one module and import it in both places.

### Settings, names and arrays

Keep learning rates, paths and seeds in one place, such as the `TrainConfig` above, and save it with each run. For arrays, let names or comments carry shape and unit: `images  # (batch, height, width, channels)`, `audio_16khz`.

### Refactoring numerical code

Floating-point addition can give different last digits when you change the order, so a "harmless" rearrangement can change results.

```python
import math

a, b, c = 0.7, 0.8, 0.9
together = (a + b + c) / 3
separately = a / 3 + b / 3 + c / 3
print(together, separately, math.isclose(together, separately))
print(together >= 0.8, separately >= 0.8)
```

```text
0.7999999999999999 0.8 True
False True
```

Compare numerical results with a tolerance, using [`math.isclose`](https://docs.python.org/3/library/math.html#math.isclose) or [`np.isclose`](https://numpy.org/doc/stable/reference/generated/numpy.isclose.html), and choose the tolerance for your scale: their defaults differ. Fix the [random seed](../../getting-started/python-basics/README.md#77-random-numbers-and-seeds) so that both versions see the same numbers. Thresholds need care, as the last line shows. Even replacing an adding loop with `sum` can change final digits, because Python 3.12 made `sum` of floats more accurate.

## Summary

Write for the person who has to change the code. Say what things are in their names, give each function one job, explain reasons in comments and let tools handle layout. To improve existing code, record what it does, change one thing, check and commit. Smells tell you where to look, and review gives you a second reader. Next comes [Testing and Debugging](../testing-and-debugging/README.md), which turns checks like `check.py` into proper tests.

## Further reading

Style guides, tool documentation and free books are listed in [resources.md](resources.md).

## Practice

- [Notebook](notebook.ipynb): run and change the ideas on this page.

  | Lesson section | Notebook section |
  |---|---|
  | 2 to 5 | 1. Early returns, 2. Extracting functions, 3. A parameter group |
  | 6 and 7 | 4. Running Ruff, 5. Measuring functions with `ast` |
  | 8 and AI/ML | 6. A characterization check, 7. Hidden state, 8. Floating-point order |

- [Exercises](exercises/problems.md) (with [solutions](exercises/solutions.md)): ten refactoring problems, easy to harder.
- [Assignment](assignment.md): refactor a usage report for a shared GPU server.

---

[← Previous: Object-Oriented Programming](../object-oriented-programming/README.md) | [Next: Testing and Debugging →](../testing-and-debugging/README.md)
