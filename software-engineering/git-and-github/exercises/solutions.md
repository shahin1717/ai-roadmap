# Solutions: Git and GitHub

Worked answers to the [problems](problems.md). Commit IDs and dates on your computer will differ. Back to the [topic](../README.md).

## 1. Read the status

| Line | Meaning |
|---|---|
| `M  a.py` | modified and staged, with no later edits |
| ` M b.py` | modified but not staged |
| `MM c.py` | staged, then edited again |
| `A  d.py` | a new file, staged |
| `?? e.py` | untracked |

## 2. A lab notebook

```bash
git init -q lab-notes
cd lab-notes
echo "day 1: set up" > log.md
git add log.md
git commit -qm "Start the lab notes"
echo "day 2: first run" >> log.md
git commit -qam "Note the first run"
git log --oneline
```

```text
e2c1e15 Note the first run
ac9eaac Start the lab notes
```

```bash
git show --oneline HEAD
```

```text
e2c1e15 Note the first run
diff --git a/log.md b/log.md
index 89f32b3..4107eb2 100644
--- a/log.md
+++ b/log.md
@@ -1 +1,2 @@
 day 1: set up
+day 2: first run
```

`git show` prints a commit and the change it made. The line starting with `+` is the new one.

## 3. What goes in?

The commit has `alpha` and `beta`, because that is what was staged. `gamma` was written after `git add`, so it is only in the working folder.

```bash
git init -q staging
cd staging
echo "alpha" > notes.txt
git add notes.txt
git commit -qm "Add notes"
echo "beta" >> notes.txt
git add notes.txt
echo "gamma" >> notes.txt
git commit -qm "Extend notes"
git show HEAD:notes.txt
```

```text
alpha
beta
```

```bash
cat notes.txt
```

```text
alpha
beta
gamma
```

## 4. Ignore with one exception

Ignore the **contents** of `data` with `data/*`, then un-ignore one file with a line that starts with `!`. Writing `data/` would not work: Git does not look inside an ignored folder, so it cannot bring a file back from it.

```bash
git init -q ignoring
cd ignoring
mkdir data
echo "x,y" > data/raw.csv
echo "Get the data from the team drive." > data/README.md
echo "weights" > model.pt
echo "print('train')" > train.py
echo "data/*" > .gitignore
echo "!data/README.md" >> .gitignore
echo "*.pt" >> .gitignore
git status -s -uall
```

```text
?? .gitignore
?? data/README.md
?? train.py
```

## 5. Pick the command

- (a) `git restore train.py`. The edits are lost.
- (b) `git restore --staged .env`, then add `.env` to `.gitignore`. In a repository with no commits yet, use `git rm --cached .env`.
- (c) `git commit --amend -m "New message"`.
- (d) `git revert ID`, then `git push`.
- (e) `git reflog` to find where `HEAD` was, then `git reset --hard "HEAD@{1}"` if the reset was your last move. Commit any new work first, or use `git branch rescued ID`, which changes no files.

## 6. The leaked key

```bash
git init -q leak
cd leak
echo "API_KEY=fake-key-do-not-use" > .env
git add .env
git commit -qm "Add settings"
git rm --cached -q .env
echo ".env" > .gitignore
git add .gitignore
git commit -qm "Stop tracking .env"
git status -s
git show HEAD~1:.env
```

```text
API_KEY=fake-key-do-not-use
```

The working folder is clean and `.env` is still on disk, but the earlier commit holds the key. If it was pushed, **revoke the key** and create a new one. Rewriting history is a second step and does not replace the first.

## 7. Fast-forward or merge commit?

(a) Fast-forward. (b) Merge commit. (c) Neither: Git answers that `main` is already up to date. Here is (c), followed by (a).

```bash
git init -q shapes
cd shapes
echo "one" > a.txt
git add a.txt
git commit -qm "One"
git branch topic
echo "two" >> a.txt
git commit -qam "Two"
git merge topic
```

```text
Already up to date.
```

```bash
git switch -q topic
git merge main
```

```text
Updating 3e398f2..f4de5a6
Fast-forward
 a.txt | 1 +
 1 file changed, 1 insertion(+)
```

In the last command the roles are swapped: `topic` had not moved, so merging `main` into it is a fast-forward.

## 8. Keep both

```bash
git init -q both
cd both
echo "epochs = 5" > config.py
git add config.py
git commit -qm "Add config"
git switch -q -c feature/seed
echo "seed = 7" >> config.py
echo "print(epochs, seed)" >> config.py
git commit -qam "Add a seed"
git switch -q main
echo "batch = 32" >> config.py
echo "print(epochs, batch)" >> config.py
git commit -qam "Add a batch size"
git merge feature/seed
```

```text
Auto-merging config.py
CONFLICT (content): Merge conflict in config.py
Automatic merge failed; fix conflicts and then commit the result.
```

```bash
cat config.py
```

```text
epochs = 5
<<<<<<< HEAD
batch = 32
print(epochs, batch)
=======
seed = 7
print(epochs, seed)
>>>>>>> feature/seed
```

```bash
echo "epochs = 5" > config.py
echo "batch = 32" >> config.py
echo "seed = 7" >> config.py
echo "print(epochs, batch, seed)" >> config.py
python config.py
```

```text
5 32 7
```

```bash
git add config.py
git commit -q --no-edit
```

"Keep both" needed a new line, `print(epochs, batch, seed)`, that neither side had. Deleting only the three marker lines would have left two `print` lines. The code would run, but it would not be what you meant.

## 9. The deleted branch

The branch name is gone, but its commit is not. The deletion message shows the ID, and the reflog has it too.

```bash
git init -q lost
cd lost
echo "base" > a.txt
git add a.txt
git commit -qm "Base"
git switch -q -c experiment
echo "clever idea" > idea.txt
git add idea.txt
git commit -qm "Try the clever idea"
git switch -q main
git branch -D experiment
```

```text
Deleted branch experiment (was e65d36d).
```

```bash
git reflog -2
```

```text
e440273 HEAD@{0}: checkout: moving from experiment to main
e65d36d HEAD@{1}: commit: Try the clever idea
```

```bash
git branch experiment "HEAD@{1}"
git log --oneline experiment
```

```text
e65d36d Try the clever idea
e440273 Base
```

`HEAD@{1}` is where `HEAD` was before the switch to `main`: the tip of `experiment`.

## 10. An honest run log

`git status --porcelain` prints one line per changed or untracked file in a format meant for programs, and nothing when everything is committed.

```bash
git init -q honest
cd honest
cat > run_log.py <<'EOF'
import subprocess


def git(*args):
    done = subprocess.run(["git", *args], capture_output=True, text=True, check=True)
    return done.stdout.strip()


def record(accuracy):
    if git("status", "--porcelain"):
        raise RuntimeError("commit your changes before recording a run")
    return {"commit": git("rev-parse", "--short", "HEAD"), "accuracy": accuracy}


print(record(0.8))
try:
    with open("settings.txt", "w") as f:
        f.write("rate=0.5")
    record(0.9)
except RuntimeError as error:
    print("Refused:", error)
EOF
git add run_log.py
git commit -qm "Add the run log"
python run_log.py
```

```text
{'commit': '0719f48', 'accuracy': 0.8}
Refused: commit your changes before recording a run
```

The second call is refused because `settings.txt` is untracked, which counts as uncommitted. A real project would ignore its output files, or every run would make the next one look dirty. Running a script directly creates no `__pycache__`, but importing a module does, so ignore that folder too.
