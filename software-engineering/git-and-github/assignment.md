# Assignment: Tidy Up the Greenhouse Repository

A small project cleans humidity readings from a greenhouse sensor. Its repository is a mess, and you are asked to fix it **without rewriting any existing commit**, as if your teammates already had them. It takes about 45 to 60 minutes and needs Git and Python. Back to the [topic](README.md).

The project and its data are invented.

## Set it up

Make an empty folder outside any repository. Save this script there as `make_mess.py` and run `python make_mess.py`. It creates the folder `greenhouse`. Set up your name and email as in [section 1](README.md#1-why-version-control) first.

```python
import os
import subprocess
from pathlib import Path

repo = Path("greenhouse")
repo.mkdir()                          # fails if it already exists
env = dict(os.environ, GIT_AUTHOR_NAME="Sam Example", GIT_AUTHOR_EMAIL="sam@example.com",
           GIT_COMMITTER_NAME="Sam Example", GIT_COMMITTER_EMAIL="sam@example.com")
day = 0


def git(*args):
    subprocess.run(["git", *args], cwd=repo, env=env, check=True)


def write(name, *lines):
    path = repo / name
    path.parent.mkdir(exist_ok=True)
    path.write_text("".join(line + "\n" for line in lines), newline="\n")


def commit(message):
    global day
    day += 1
    env["GIT_AUTHOR_DATE"] = env["GIT_COMMITTER_DATE"] = f"2025-04-0{day}T10:00:00 +0000"
    git("add", "-A")
    git("commit", "-q", "-m", message)


git("init", "-q")
git("symbolic-ref", "HEAD", "refs/heads/main")
git("config", "core.autocrlf", "false")

write("config.py", "MIN_HUMIDITY = 0", "MAX_HUMIDITY = 100")
write("clean.py",
      "import config", "", "",
      "def load(path='data/readings.csv'):",
      "    with open(path) as f:",
      "        rows = f.read().split()[1:]",
      "    return [float(row.split(',')[1]) for row in rows]", "", "",
      "def keep(values):",
      "    return [v for v in values if config.MIN_HUMIDITY <= v <= config.MAX_HUMIDITY]")
write("report.py",
      "from clean import keep, load", "",
      "values = keep(load())",
      "print('kept', len(values), 'readings, mean', round(sum(values) / len(values), 1))")
commit("Add cleaning and report scripts")

readings = [45.0, 52.5, -5.0, 61.0, 999.0, 8.0, 97.0, 58.5, 120.0, 49.0]
write("data/readings.csv", "hour,humidity", *[f"{h},{v}" for h, v in enumerate(readings)])
commit("stuff")

text = (repo / "clean.py").read_text()
(repo / "clean.py").write_text(
    text.replace("config.MIN_HUMIDITY <= v <= config.MAX_HUMIDITY", "v >= config.MIN_HUMIDITY"),
    newline="\n")
commit("Simplify the filter")

write("NOTES.md", "The sensor reports relative humidity in percent, once an hour.")
commit("Describe the sensor")

git("switch", "-q", "-c", "feature/tighter-limits")
write("config.py", "MIN_HUMIDITY = 10", "MAX_HUMIDITY = 95")
commit("Tighten humidity limits")
git("switch", "-q", "main")
write("config.py", "MIN_HUMIDITY = 0", "MAX_HUMIDITY = 99")
commit("Allow readings up to 99")

with open(repo / "report.py", "a", newline="\n") as f:
    f.write("print('DEBUG', values)\n")
write(".env", "SENSOR_TOKEN=fake-token-for-practice")
print("Created", repo)
```

## Tasks

Work inside `greenhouse`, and stay on `main` throughout. (After task 3, switching to the old branch would overwrite your copy of the data file, and switching back would delete it. If that happens, delete the folder and run the script again.)

1. **Look around.** Run `git status`, `git log --oneline --graph --all`, `git diff` and `python report.py`. Write down every problem you can see before you fix anything.
2. **The stray edit.** The debugging line in `report.py` should go. Check the diff, then discard it.
3. **What should never be tracked.** Make Git ignore `.env`, the `data/` folder and the `__pycache__/` folder that Python creates when one file imports another. Stop tracking the data file but keep it on disk. Commit with a message that says what you did.
4. **The bad commit.** `python report.py` prints an impossible average. Find the commit that caused it, using `git log --oneline` and `git show ID`, and undo it with a new commit.
5. **The waiting branch.** Merge `feature/tighter-limits`. The team has agreed on a minimum of 10 and a maximum of 99. Resolve the conflict, run the report, finish the merge and delete the branch.
6. **Write it down.** Add three or four lines to `NOTES.md` saying what was wrong and what you changed. Commit them.
7. **Check.** Save the script below as `check.py` next to `make_mess.py`, not inside the repository, and run `python check.py` from that folder.

```python
import subprocess
import sys
from pathlib import Path

repo = Path("greenhouse")


def run(*cmd):
    done = subprocess.run(cmd, cwd=repo, capture_output=True, text=True)
    return done.returncode, done.stdout.strip()


def git(*args):
    return run("git", *args)[1]


subjects = git("log", "--format=%s").splitlines()
config = (repo / "config.py").read_text().split()
checks = {
    "on main": git("branch", "--show-current") == "main",
    "working folder is clean": git("status", "--porcelain") == "",
    "data file is kept but untracked": (repo / "data/readings.csv").exists()
                                       and git("ls-files", "data") == "",
    ".env and data are ignored": run("git", "check-ignore", "-q", ".env")[0] == 0
                                 and run("git", "check-ignore", "-q", "data/readings.csv")[0] == 0,
    ".env was never committed": git("log", "--all", "--format=%h", "--", ".env") == "",
    "old commits are still there": {"Add cleaning and report scripts", "stuff",
                                    "Simplify the filter", "Allow readings up to 99"} <= set(subjects),
    "bad commit was reverted": any(s.startswith("Revert") for s in subjects),
    "branch is merged and deleted": "Tighten humidity limits" in subjects
                                    and git("branch", "--list", "feature/*") == "",
    "agreed limits": config == ["MIN_HUMIDITY", "=", "10", "MAX_HUMIDITY", "=", "99"],
    "report is right": run(sys.executable, "report.py")[1] == "kept 6 readings, mean 60.5",
    "notes were committed": git("log", "--format=%h", "-1", "--", "NOTES.md")
                            != git("log", "--format=%h", "--grep=^Describe the sensor"),
}
for name, passed in checks.items():
    print("PASS" if passed else "FAIL", name)
print(sum(checks.values()), "of", len(checks), "checks passed")
```

## What to hand in

The output of `check.py`, the output of `git log --oneline --graph`, and two sentences on what `reset` would have done to your teammates that `revert` does not.

## Optional: with a real GitHub repository

This part needs a GitHub account and one of the sign-in methods from [section 7](README.md#7-remotes-and-github).

1. On GitHub, create a new **private**, empty repository. Add it as `origin` and push `main`.
2. Open an issue titled "Report the lowest reading".
3. Make a branch, add the lowest kept value to the report, commit and push the branch.
4. Open a pull request whose description includes `Fixes #N`, with your issue's number. Read your own diff on the "Files changed" tab.
5. Merge it, pull `main`, delete the branch, and check that the issue closed.

The old commit "stuff" still contains the data file, so your push uploads it. The readings here are invented. With real data you would have to deal with the history before pushing.
