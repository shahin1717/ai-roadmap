# Assignment: Clean Up the GPU Usage Report

A small team shares a GPU server. Once a month a script reads the job log and prints how much each person used and what it cost. It works, nobody enjoys reading it, and next month the team wants a third kind of GPU. Your job is to make that change easy without changing a single character of the output. Plan on two to three hours. It needs only the standard library, plus Ruff for one check. Back to the [topic](README.md).

## The data and the script

The data are invented. In a new folder outside this repository, save this as `make_jobs.py`. Run `python make_jobs.py` to write `jobs.csv`, or add a number such as `python make_jobs.py 7` for a different log.

```python
import csv
import random
import sys


def make_jobs(seed=4, path="jobs.csv", count=40):
    """Write an invented job log for a shared GPU server."""
    rng = random.Random(seed)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["job_id", "user", "gpu", "minutes", "status"])
        for number in range(1, count + 1):
            user = rng.choice(["amira", "bruno", "chen", "dana"])
            gpu = rng.choice(["a100", "t4", "t4"])
            minutes = rng.choice([0, 7, 15, 22, 30, 45, 52, 60, 90, 118, 240])
            status = rng.choice(["done"] * 7 + ["failed"] * 2 + ["cancelled"])
            if rng.random() < 0.08:          # still running: no duration yet
                minutes, status = "", "running"
            writer.writerow([f"j{number:03d}", user, gpu, minutes, status])


if __name__ == "__main__":
    make_jobs(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
```

Save this as `usage.py`:

```python
import csv

data = []
tot = {}
x = open("jobs.csv")
for l in csv.reader(x):
    data.append(l)
x.close()

def proc():
    for i in range(1, len(data)):
        if data[i][3] != "":
            if data[i][4] != "cancelled":
                if data[i][1] not in tot:
                    tot[data[i][1]] = [0, 0, 0, 0]
                b = int(int(data[i][3]) / 15) + 1
                if data[i][2] == "a100":
                    c = b * 15 / 60 * 2.4
                else:
                    c = b * 15 / 60 * 0.8
                tot[data[i][1]][0] = tot[data[i][1]][0] + 1
                tot[data[i][1]][1] = tot[data[i][1]][1] + b * 15 / 60
                tot[data[i][1]][2] = tot[data[i][1]][2] + c
                if data[i][4] == "failed":
                    tot[data[i][1]][3] = tot[data[i][1]][3] + 1
    print("user     jobs  hours    cost  failed")
    l = list(tot.items())
    l.sort(key=lambda y: y[1][2], reverse=True)
    for k, v in l:
        print("%-8s %4d %6.2f %7.2f %7d" % (k, v[0], v[1], v[2], v[3]))
    # gpu totals
    h = 0
    n = 0
    for i in range(1, len(data)):
        if data[i][3] != "" and data[i][4] != "cancelled" and data[i][2] == "a100":
            n = n + 1
            h = h + (int(int(data[i][3]) / 15) + 1) * 15 / 60
    print("a100: " + str(n) + " jobs, " + str(round(h, 2)) + " h")
    h = 0
    n = 0
    for i in range(1, len(data)):
        if data[i][3] != "" and data[i][4] != "cancelled" and data[i][2] == "t4":
            n = n + 1
            h = h + (int(int(data[i][3]) / 15) + 1) * 15 / 60
    print("t4: " + str(n) + " jobs, " + str(round(h, 2)) + " h")
    # print("average", total / len(data))
    if len(l) > 0:
        print("top user: " + l[0][0])

proc()
```

With the default log, `python usage.py` prints:

```text
user     jobs  hours    cost  failed
chen       15  22.00   22.00       3
bruno      10   9.75    7.80       3
amira       6   4.75    4.60       0
dana        3   1.75    3.40       0
a100: 9 jobs, 4.5 h
t4: 25 jobs, 33.75 h
top user: chen
```

A `failed` job is charged like a finished one, a `cancelled` job is not charged, and a `running` job has no duration yet, so it is left out.

## Tasks

1. **Start a repository.** Run `git init` and commit the two files.
2. **Pin the behaviour.** Write `check.py`. For several seeds it should create the log, run `usage.py` and compare the output with a recorded file. Add a log that has a header and no jobs. Commit the check and its recorded outputs.
3. **Prove the check works.** Change a price in `usage.py`, see the check fail, and undo it with `git restore usage.py`.
4. **Read before you edit.** List the smells you find, each with a line that shows it. Note anything in the behaviour that looks wrong. **Do not fix it.** Preserve it and report it.
5. **Refactor in at least four commits.** Run the check before each commit. By the end, names should say what they mean, prices and the block length should be constants, repeated code should be gone, calculation should be separate from reading and printing, and no results should live in module-level variables.
6. **Run Ruff.** Add a `pyproject.toml` with `select = ["E", "F", "B", "I"]` under `[tool.ruff.lint]`, then make `ruff check` pass and run `ruff format`.
7. **Write a note for your reviewer**, `REVIEW.md`, of 10 to 15 lines: what changed and why, how you checked it, and what looks wrong in the behaviour, with one example job and what you think it should cost.

## Check your work

- `check.py` passes, and its recorded outputs have not changed since the commit in task 2.
- `git log --oneline` reads as a list of small steps.
- Calling your report function twice on the same jobs gives the same text both times.
- No function is longer than about 20 lines.
- Adding a GPU type with its own price and its own line in the report now takes a change in one or two places. Try it on a branch, where the output is meant to change.

## What to hand in

The refactored `usage.py`, `check.py` with its recorded outputs, the output of `git log --oneline` and `REVIEW.md`.

## Stretch (optional)

- Fix the behaviour you reported, in its own commit, and update the recorded outputs in that same commit. Say in the message which numbers change and why.
- Move the prices to a settings file, and fail with a clear message when the log names a GPU that has no price. Is that a refactoring?
