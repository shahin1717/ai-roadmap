# Git and GitHub

**Course:** [Software Engineering](../README.md) · **Hands-on:** [notebook.ipynb](notebook.ipynb) · **Practice:** [exercises](exercises/problems.md), [assignment](assignment.md)

Your script worked on Tuesday. You changed a few things, it broke, and your folder now holds `train_v2.py`, `train_final.py` and `final_v2_really_final.py`. Git records the history of a project, so you can see what changed, go back, and try ideas safely. GitHub is a website that hosts Git projects so you can back them up and work with others.

## Learning goals

By the end of this topic you can:

- record a project's history with commits that each do one thing;
- keep unwanted files out with `.gitignore`;
- undo changes, and say which commands can destroy work for good;
- work on branches and resolve a merge conflict;
- take a feature through a pull request;
- respond correctly when a secret has been committed.

## Prerequisites

- [Python Basics](../../getting-started/python-basics/README.md) and the [terminal commands](../../getting-started/setup/README.md#1-the-terminal-in-ten-minutes) from Setup.
- Git 2.28 or newer (`git --version` shows yours). [Setup](../../getting-started/setup/README.md#10-get-the-repo-with-git) had you use `git clone` and `git pull`; this topic explains them. On Windows, type the commands in **Git Bash**, which is installed with Git.

## Outline

Why version control, the three places, good commits, undoing, branches, conflicts, remotes, teamwork, secrets. This topic owns version control, commits, branches, merging, remotes, pull requests and `.gitignore`.

| Left for later | Where |
|---|---|
| Automatic checks on each push | [Docker, Deployment and CI/CD](../docker-deployment-and-ci-cd/README.md) |
| Reviewing code for quality | [Clean Code and Refactoring](../clean-code-and-refactoring/README.md) |
| Versioning experiments and models | [MLOps](../../deep-learning/mlops/README.md) |

## Key intuition

| Word | Meaning |
|---|---|
| repository (repo) | a project folder together with its recorded history |
| commit | one saved snapshot of the project, with a message |
| staging area | the changes chosen for the next commit |
| branch | a movable name that points at a commit |
| merge | combining the work of two branches |
| remote | another copy of the repository, often on GitHub |
| pull request | a request on GitHub to merge one branch into another |

The sections build one invented project, `birdsong`, which will some day classify bird calls. Start in an empty practice folder and type the commands in order. Where Git prints something worth reading, it follows in a second block (from Git 2.55). Your IDs, names and dates will differ.

### 1. Why version control

Copies such as `final_v2` do not say what changed, why, or which one produced last week's result. Git keeps one folder and stores its history inside it, in a hidden `.git` folder.

The unit of history is the **commit**. It holds a snapshot of all **tracked** files (files Git has been told to follow), a message, the author, a date, and the ID of the commit before it, called its **parent**. The parent links chain the snapshots together.

First tell Git who you are. `--global` means "for all my repositories", and the last line names the first branch of new repositories `main`, as GitHub does.

```bash
git config --global user.name "Sam Example"
git config --global user.email "sam@example.com"
git config --global init.defaultBranch main
```

> [!IMPORTANT]
> Your email goes into every commit, where anyone who can read the repository can see it. GitHub offers a `noreply` address to use instead, of the form `ID+USERNAME@users.noreply.github.com` (Settings, then Emails).

**Check yourself:** (1) What does a commit's parent tell you? (2) You change your email in the config. Do old commits change?

<details><summary>Answers</summary>

(1) Which commit it was built on. (2) No. The author is stored inside each commit.

</details>

### 2. The three places

You edit files in the **working folder**. `git add` copies a change into the **staging area**. `git commit` turns what is staged into a commit in the **repository**. The staging area lets you choose what goes into each commit.

```mermaid
flowchart LR
    W[Working folder] -- git add --> S[Staging area]
    S -- git commit --> R[Repository]
```

*A change needs both steps to become part of the history.*

`git init` turns a folder into a repository (`-q`, for quiet, hides routine messages). `echo` writes a line into a file: `>` replaces the file and `>>` adds to its end. In `git status -s`, `??` marks an **untracked** file.

```bash
mkdir birdsong
cd birdsong
git init -q
echo "LEARNING_RATE = 0.1" > rate.py
echo "EPOCHS = 5" > settings.py
git status -s
```

```text
?? rate.py
?? settings.py
```

Stage both files and commit them. Then make two changes and stage only the first. `git diff` shows what is **not yet staged**, and `git diff --staged` shows what the next commit will contain (`-U0` hides the unchanged lines around a change).

```bash
git add rate.py settings.py
git commit -qm "Add learning rate and epochs"
echo "BATCH_SIZE = 32" >> settings.py
git add settings.py
echo "SEED = 7" >> settings.py
git diff -U0
git diff --staged -U0
```

```text
diff --git a/settings.py b/settings.py
index 09817e1..d0d6eda 100644
--- a/settings.py
+++ b/settings.py
@@ -2,0 +3 @@ BATCH_SIZE = 32
+SEED = 7
diff --git a/settings.py b/settings.py
index 100bc8a..09817e1 100644
--- a/settings.py
+++ b/settings.py
@@ -1,0 +2 @@ EPOCHS = 5
+BATCH_SIZE = 32
```

Commit what is staged, then the rest (`-a` stages every change to tracked files first). `git log --oneline` lists the history, newest first.

```bash
git commit -qm "Set batch size"
git commit -qam "Fix the random seed"
git log --oneline
```

```text
c2bf35d Fix the random seed
790a234 Set batch size
ad84f8a Add learning rate and epochs
```

**Check yourself:** (1) You edit a file after `git add`. What goes into the commit? (2) `git diff` prints nothing, yet the file is modified. Why?

<details><summary>Answers</summary>

(1) The version you staged. The later edit stays in the working folder. (2) The change is staged; use `git diff --staged`.

</details>

### 3. Useful commits and `.gitignore`

Give each commit **one purpose**, so it can be understood and undone on its own; `git add -p` stages a file piece by piece. Start the message with a short instruction of about 50 characters, such as "Fix empty-file crash". A second `-m` adds a paragraph saying **why**.

Data, model weights, secret keys and generated files should stay out. List them in a file called `.gitignore`. A name ending in `/` matches a folder, `*.pt` matches every file ending in `.pt`, and `git check-ignore -v FILE` shows which rule ignores a file.

```bash
mkdir data
echo "file,species" > data/calls.csv
echo "API_KEY=not-a-real-key" > .env
git status -s
echo ".env" > .gitignore
echo "data/" >> .gitignore
git status -s
```

```text
?? .env
?? data/
?? .gitignore
```

`.gitignore` has **no effect on files that are already tracked**. Suppose `run.log` is committed before anyone thinks of ignoring it.

```bash
echo "epoch,loss" > run.log
git add .gitignore run.log
git commit -qm "Add ignore rules"
echo "*.log" >> .gitignore
echo "1,0.93" >> run.log
git status -s
```

```text
 M .gitignore
 M run.log
```

The log still shows as modified (`M`) although the new rule matches it. `git rm --cached` stops tracking a file and keeps it on your disk. Older commits still contain it.

```bash
git rm --cached -q run.log
git commit -qam "Stop tracking the run log"
```

**Check yourself:** (1) Should a bug fix and a new feature share a commit? (2) Does adding `.env` to `.gitignore` remove it from an earlier commit?

<details><summary>Answers</summary>

(1) No. Each commit has one purpose. (2) No. Ignore rules only affect untracked files.

</details>

### 4. Undoing safely

First ask whether the change is committed, and whether anyone else has the commit.

**Not committed.** `git restore --staged FILE` takes a file out of the staging area and keeps your edit. `git restore FILE` throws the unstaged edit away. Below, the first `git status -s` shows the edit, no longer staged, and the second prints nothing because the edit is gone.

```bash
echo "EPOCHS = 5000" >> settings.py
git add settings.py
git restore --staged settings.py
git status -s
git restore settings.py
git status -s
```

```text
 M settings.py
```

**Committed, not shared.** `git commit --amend` replaces the last commit, to fix its message or add a forgotten file. The replacement has a new ID.

**Committed and shared.** Do not rewrite history that others have. `git revert` makes a **new** commit that applies the opposite change.

```bash
echo "AUGMENT = True" >> settings.py
git commit -qam "Add augmentaton flag"
git commit -q --amend -m "Add augmentation flag"
echo "EPOCHS = 0" >> settings.py
git commit -qam "Skip training"
git revert --no-edit HEAD
```

**Moving a branch back.** `git reset ID` moves your branch to the commit `ID` and keeps your files; `HEAD~1` means "one commit before here", where `HEAD` is the commit you are on. With `--soft` the staging area is kept too, and with `--hard` your files are **overwritten**.

> [!CAUTION]
> These can lose uncommitted work **for good**: `git restore FILE` (and the older `git checkout -- FILE`), `git reset --hard`, `git clean -f` (deletes untracked files), and forced forms such as `git switch -f` and `git rm -f`.

Committed work is safer. The **reflog** is a local diary of where `HEAD` has been, so you can find commits you dropped. `HEAD@{1}` means "where `HEAD` was one move ago". By default, entries expire after 90 days, or after 30 for commits no longer on the branch.

```bash
git reset -q --hard HEAD~2
git reflog -2
```

```text
e3d6ed9 HEAD@{0}: reset: moving to HEAD~2
4f86440 HEAD@{1}: revert: Revert "Skip training"
```

`git reset --hard "HEAD@{1}"` would now bring both commits back.

**Check yourself:** (1) A bad commit is already on GitHub. Which command? (2) Can the reflog recover edits you never committed?

<details><summary>Answers</summary>

(1) `git revert`, then push. (2) No. It records commits, so commit early when in doubt.

</details>

### 5. Branches

A **branch** is a name that points at one commit. When you commit, the current branch moves forward. `HEAD` records which branch you are on. `git switch -c NAME` creates a branch and moves to it (older guides use `git checkout -b`).

```bash
git switch -q -c feature/notes
echo "Recordings are 5 s long." > notes.md
git add notes.md
git commit -qm "Add project notes"
git switch -q main
git merge -q feature/notes
```

This was a **fast-forward**: `main` had not moved, so Git only slid the name `main` forward. When **both** branches have new commits, Git creates a **merge commit**, which has two parents.

```bash
git switch -q -c feature/early-stop
echo "PATIENCE = 3" > early_stop.py
git add early_stop.py
git commit -qm "Add early stopping patience"
git switch -q main
echo "Labels are species names." >> notes.md
git commit -qam "Describe the labels"
git merge -q --no-edit feature/early-stop
```

```mermaid
gitGraph
    commit id: "notes"
    branch early-stop
    commit id: "patience"
    checkout main
    commit id: "labels"
    merge early-stop id: "merge"
```

*The merge commit joins two lines of work and keeps both histories.*

`git branch -d NAME` deletes a merged branch name. The commits stay.

**Check yourself:** (1) Which branch changes when you run `git merge topic`? (2) Why was the second merge not a fast-forward?

<details><summary>Answers</summary>

(1) The one you are on. (2) `main` had its own new commit.

</details>

### 6. Merge conflicts

Git combines changes to different files, or to different parts of a file, by itself. When two branches change the **same lines** differently, it cannot know which you want, so it stops and asks.

```bash
git switch -q -c try/slow-rate
echo "LEARNING_RATE = 0.01" > rate.py
git commit -qam "Try a slower rate"
git switch -q main
echo "LEARNING_RATE = 0.3" > rate.py
git commit -qam "Try a faster rate"
git merge try/slow-rate
cat rate.py
```

```text
Auto-merging rate.py
CONFLICT (content): Merge conflict in rate.py
Automatic merge failed; fix conflicts and then commit the result.
<<<<<<< HEAD
LEARNING_RATE = 0.3
=======
LEARNING_RATE = 0.01
>>>>>>> try/slow-rate
```

Between `<<<<<<<` and `=======` is your current branch's version (`HEAD`), and between `=======` and `>>>>>>>` is the incoming one. `git status` lists such files as "both modified". Edit each into the content you want (either side or something new), delete all three marker lines, run the code, then `git add` the file and `git commit`.

```bash
echo "LEARNING_RATE = 0.03" > rate.py
git add rate.py
git commit -q --no-edit
```

To back out of a merge instead, run `git merge --abort` before committing. Commit your own work before you merge, or the abort may not be able to rebuild it.

**Check yourself:** (1) Does a conflict mean something is broken? (2) What if you `git add` a file that still has markers?

<details><summary>Answers</summary>

(1) No. Git is asking you to decide. (2) Git accepts them as ordinary text, and Python then raises a `SyntaxError`.

</details>

### 7. Remotes and GitHub

A **remote** is another copy of the repository that yours exchanges commits with; the usual one is named `origin`. To practise without an account, a **bare** repository (history only) can stand in for GitHub. `git push` uploads your commits, and `-u` sets the **upstream** of `main`, so that later a plain `git push` or `git pull` knows where to go.

```bash
git init -q --bare ../hub.git
git remote add origin ../hub.git
git push -q -u origin main
```

A teammate now clones the project and pushes a commit (`git -C FOLDER` runs Git in another folder).

```bash
git clone -q ../hub.git ../teammate
git -C ../teammate config user.name "Kim Example"
echo "Sample rate is 22050 Hz." >> ../teammate/notes.md
git -C ../teammate commit -qam "Record the sample rate"
git -C ../teammate push -q
```

You learn about it only when you ask. `git fetch` downloads and leaves your files alone, while `git pull` fetches and then combines. Git calls its record of the remote's branch `origin/main`, and `git status -sb` shows how far behind it you are.

```bash
git fetch -q
git status -sb
```

```text
## main...origin/main [behind 1]
```

If you commit without pulling, your push is rejected, because it would drop the teammate's commit.

```bash
echo "SHUFFLE = True" >> settings.py
git commit -qam "Shuffle the data"
git push
```

```text
To ../hub.git
 ! [rejected]        main -> main (non-fast-forward)
error: failed to push some refs to '../hub.git'
hint: Updates were rejected because the tip of your current branch is behind
hint: its remote counterpart. If you want to integrate the remote changes,
hint: use 'git pull' before pushing again.
hint: See the 'Note about fast-forwards' in 'git push --help' for details.
```

The fix is to pull, then push. With new commits on both sides you must say how to combine them, and `--no-rebase` means "merge".

```bash
git pull -q --no-rebase --no-edit
git push -q
```

**With the real GitHub**, create an empty repository on the website, then run `git remote set-url origin https://github.com/USERNAME/birdsong.git` and push. Your account password does not work for Git commands. There are two ways to sign in:

- Over HTTPS, use a **personal access token** (a generated password with limited rights) or a **credential helper** that signs in for you, such as Git Credential Manager or `gh auth login`.
- With an **SSH key**, a pair of files: GitHub gets the public one and you keep the private one. The address then looks like `git@github.com:USERNAME/birdsong.git`.

**Check yourself:** (1) Which command safely shows what others did? (2) What does a rejected push usually mean?

<details><summary>Answers</summary>

(1) `git fetch`, then `git log origin/main`. (2) The remote has commits you do not have.

</details>

### 8. Working with other people

If you may push to a repository, **clone** it. If not, **fork** it first: a fork is your own copy on GitHub, which you then clone. A second remote, usually named `upstream`, points at the original so you can fetch its new commits.

The usual cycle is to branch from an updated `main`, commit, push the branch and open a **pull request** (PR), which shows your changes and asks for them to be merged. Reviewers comment, approve or request changes. You push more commits to the same branch and the PR updates, until someone merges it and the branch is deleted. `Fixes #12` in the description links the PR to issue 12 (a numbered bug report or task) and closes the issue when the PR is merged into the default branch.

If `main` moves while you work, run `git pull --no-rebase origin main` on your branch and resolve conflicts there. **Rebase** is the other way: it replays your commits on top of the new `main`, giving a straight history. Replayed commits get new IDs, so rebase only commits that nobody else has.

> [!CAUTION]
> Never force-push (`git push --force`) a branch that others use. It replaces the remote branch with yours and can delete their commits.

**Check yourself:** (1) Fork or clone, to fix a typo in a stranger's project? (2) After review, do you open a second PR?

<details><summary>Answers</summary>

(1) Fork, then clone your fork. (2) No. Push more commits to the same branch.

</details>

### 9. Secrets and big files

Keep out passwords, API keys, `.env` files, personal data, datasets, model weights and generated files. Deleting a committed file does not remove it from history.

```bash
echo "TOKEN=fake-123" > token.txt
git add token.txt
git commit -qm "Add token"
git rm -q token.txt
git commit -qm "Remove token"
git show HEAD~1:token.txt
```

```text
TOKEN=fake-123
```

> [!CAUTION]
> If a real key has been pushed, **revoke it first** (disable it where it was issued and make a new one). Assume it has been copied. Cleaning the history afterwards does not undo the exposure, since other clones and forks may still hold it.

GitHub warns about files over 50 MiB and blocks files over 100 MiB (1 MiB is about a million bytes). **Git LFS** (Large File Storage) is an extension that commits a small pointer and stores the large file separately. Often it is better to leave data out and record where to get it.

**Check yourself:** (1) You committed a key but have not pushed. What now? (2) You pushed it, then deleted the file in a new commit. Are you safe?

<details><summary>Answers</summary>

(1) If it is the last commit: `git rm --cached`, then `git commit --amend`. Revoking it too costs little. (2) No. Revoke the key.

</details>

## Mini-project: one feature from branch to merge

Issue 12 of the project says: "Report accuracy for each species". Start from an updated `main`, work on a branch, and check the result by hand before committing: one of two owls is right, and one of one wren.

```bash
git pull -q
git switch -q -c feature/per-class-accuracy
cat > metrics.py <<'EOF'
def recall(true, predicted, name):
    hits = [p == name for t, p in zip(true, predicted) if t == name]
    return sum(hits) / len(hits)


print(recall(["owl", "owl", "wren"], ["owl", "wren", "wren"], "owl"))
print(recall(["owl", "owl", "wren"], ["owl", "wren", "wren"], "wren"))
EOF
python metrics.py
```

```text
0.5
1.0
```

```bash
git add metrics.py
git commit -q -m "Add accuracy per species" -m "Overall accuracy hides weak species. Fixes #12"
git push -q -u origin feature/per-class-accuracy
```

On GitHub you would now choose **Compare & pull request**, check that the base is `main`, describe what changed and why, and ask for a review. Once it is approved, you press **Merge pull request**. The practice remote has no website, so the first four commands below do the merge in the teammate's clone. The rest update your `main` and remove the finished branch (`--prune` forgets branches that are gone from the remote).

```bash
git -C ../teammate pull -q
git -C ../teammate merge -q --no-ff origin/feature/per-class-accuracy -m "Merge pull request #13"
git -C ../teammate push -q
git -C ../teammate push -q origin --delete feature/per-class-accuracy
git switch -q main
git pull -q --prune
git branch -d feature/per-class-accuracy
git log --oneline --graph -3
```

```text
Deleted branch feature/per-class-accuracy (was 4a89732).
*   5dad243 Merge pull request #13
|\  
| * 4a89732 Add accuracy per species
| * 6e660e6 Remove token
```

## Cheat sheet

| Goal | Command |
|---|---|
| Start or copy a repo | `git init`, `git clone URL` |
| See state and changes | `git status`, `git diff`, `git diff --staged` |
| Record work | `git add FILE`, `git commit -m "Message"` |
| Read history | `git log --oneline --graph`, `git show ID` |
| Unstage, or discard edits | `git restore --staged FILE`, `git restore FILE` |
| Fix, undo or find a commit | `git commit --amend`, `git revert ID`, `git reflog` |
| Branch and merge | `git switch -c NAME`, `git merge NAME`, `git merge --abort` |
| Exchange commits | `git fetch`, `git pull`, `git push -u origin NAME` |

## Common mistakes

- **Running `git add .` without looking.** It stages everything that is not ignored.
- **One huge commit at the end of the week.** You cannot review or undo parts of it.
- **Thinking a commit is backed up.** It stays on your computer until you push.

## Why this matters for AI/ML

### Which code produced this result?

Write the commit ID into every experiment log, and you can get the exact code back later. Python's standard `subprocess` module runs another program and captures what it prints.

```python
import subprocess


def git(*args):
    done = subprocess.run(["git", *args], capture_output=True, text=True, check=True)
    return done.stdout.strip()


run = {"commit": git("rev-parse", "--short", "HEAD"),
       "uncommitted": bool(git("status", "--porcelain"))}
print(run)
```

```text
{'commit': '5dad243', 'uncommitted': False}
```

If `uncommitted` is true, the ID does not describe the code that ran, so commit before a run you want to keep. Record the data version, library versions and random seed too.

### Notebooks, data and keys

A notebook file stores code, outputs and images in one JSON text file. Rerunning changes it even if no code changed, so diffs are noisy, and outputs may contain private data. Clear outputs before committing, or run `nbstripout --install` once so that Git leaves outputs out of commits while your file keeps them. `nbdime` shows readable notebook diffs.

Ignore `data/` and weight files such as `*.pt`, and commit a note saying how to obtain them. Keep API keys in an ignored `.env` file or in environment variables.

### A branch per idea

A branch such as `try/bigger-model` keeps an experiment away from working code. This suits changes to the code. It suits settings badly: twenty branches that differ in one number drift apart and are hard to compare. Put numbers in a settings file or command-line arguments and record them for each run. Tools for tracking many runs belong to [MLOps](../../deep-learning/mlops/README.md).

## Summary

A commit is a snapshot with a message, an author and a parent, and changes reach it through the staging area. `.gitignore` works only on untracked files. Uncommitted work can be destroyed, while committed work can usually be found with the reflog. A merge is a fast-forward or a merge commit, and it conflicts when the same lines changed. Share through feature branches and pull requests, and revoke any secret that gets out.

## Further reading

The free Pro Git book and the official pages are listed in [resources.md](resources.md).

## Practice

| Lesson section | [Notebook](notebook.ipynb) section |
|---|---|
| 1 to 4 | 1. First commits, 2. Staged and unstaged, 3. Ignoring files, 4. Restore and revert, 7. Reflog rescue |
| 5 and 6 | 5. Branches and merges, 6. A conflict |
| 7, 8 and AI/ML | 8. A stand-in for GitHub, 9. Commit IDs in an experiment log |

- [Exercises](exercises/problems.md) (with [solutions](exercises/solutions.md)): ten problems, easy to harder.
- [Assignment](assignment.md): rescue a messy repository.

---

[← Previous: Python Beyond the Basics](../python-beyond-the-basics/README.md) | [Next: Object-Oriented Programming →](../object-oriented-programming/README.md)
