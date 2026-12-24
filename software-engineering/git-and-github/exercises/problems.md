# Exercises: Git and GitHub

Ten problems, easy to harder. Worked answers are in [solutions.md](solutions.md). Give each problem a real attempt before you open them.

Work in a new, empty practice folder that is **not** inside another repository. You need the name, email and default branch settings from [section 1](../README.md#1-why-version-control). Each problem that runs commands makes its own repository. When a problem ends, go back up with `cd ..`.

Back to the [topic](../README.md).

## Commits

**1. Read the status.** `git status -s` prints two columns in front of each name: the first is about the staging area, the second about the working folder. Describe the state of each file.

```text
M  a.py
 M b.py
MM c.py
A  d.py
?? e.py
```

**2. A lab notebook.** Make a repository called `lab-notes`. Add `log.md` with the line `day 1: set up` and commit it. Add the line `day 2: first run` and commit again. Then show the history with one line per commit, and show what the second commit changed.

**3. What goes in?** Predict the content of `notes.txt` in the new commit and in the working folder. Then check with `git show HEAD:notes.txt` (the file as the commit has it) and `cat notes.txt`.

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
```

**4. Ignore with one exception.** A project has `data/raw.csv`, `data/README.md`, `model.pt` and `train.py`. Write a `.gitignore` so that Git ignores the data and the weights, but still tracks `data/README.md`. Check with `git status -s -uall` (`-uall` lists every file inside new folders).

```bash
git init -q ignoring
cd ignoring
mkdir data
echo "x,y" > data/raw.csv
echo "Get the data from the team drive." > data/README.md
echo "weights" > model.pt
echo "print('train')" > train.py
```

## Undoing

**5. Pick the command.** Which command or commands would you use?

- (a) You edited `train.py`, have not staged it, and want the last committed version back.
- (b) You ran `git add .env` by mistake and have not committed.
- (c) Your last commit, not yet pushed, has a typo in its message.
- (d) A commit you pushed yesterday broke the training script.
- (e) Ten minutes ago you ran `git reset --hard HEAD~1` and now want that commit back.

**6. The leaked key.** Run this. Then make Git stop tracking `.env` while keeping the file, and ignore it from now on. Finally, show that the key is still in the history. What else must happen if this repository was pushed?

```bash
git init -q leak
cd leak
echo "API_KEY=fake-key-do-not-use" > .env
git add .env
git commit -qm "Add settings"
```

## Branches

**7. Fast-forward or merge commit?** For each case, say which you get when you run `git merge topic` on `main`, then check one of them in a repository.

- (a) `topic` has two new commits; `main` has not changed.
- (b) `topic` has one new commit; `main` has one new commit in another file.
- (c) `main` has moved on; `topic` has no new commits.

**8. Keep both.** Run this. The merge conflicts. Resolve it so that the script keeps **both** new settings, then run `python config.py`.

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

**9. The deleted branch.** A branch with unmerged work is force-deleted with `git branch -D`. Bring the work back.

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

## From Python

**10. An honest run log.** In a new repository, write `run_log.py` with a function `record(accuracy)` that returns a dictionary with the short commit ID and the accuracy. It must raise a `RuntimeError` if anything is uncommitted. Commit the script, call the function once, then change a file and call it again, catching the error.
