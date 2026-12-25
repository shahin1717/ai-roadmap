# Assignment: Ship a Parking Forecast

A car park near a station wants a small service that says how many spaces are likely to be free at a given time. The code is written and tested. It has no release setup at all: no pinned versions, no Dockerfile and no automatic checks. You will add them, and a script will read your files and tell you what is still wrong. Back to the [topic](README.md).

You need Python 3.10 or newer. Docker is optional.

## The project

Make a new, empty folder that is not inside another Git repository. Save this as `make_project.py` in it, then run `python make_project.py`. All the data and "secrets" it writes are invented.

```python
"""Write an invented parking forecast service, plus files that must not be shipped."""
import json
import random
from pathlib import Path

FILES = {
    "parking_model.py": '''"""A hand-written forecast of free parking spaces."""


def free_spaces(weights: dict, weekday: int, hour: int) -> int:
    """weekday is 0 (Monday) to 6 (Sunday); hour is 0 to 23."""
    midday = max(0.0, 1 - abs(hour - 13) / 6)
    taken = weights["base"] + weights["midday"] * midday
    if weekday >= 5:
        taken -= weights["weekend_drop"]
    return round(weights["capacity"] * (1 - min(max(taken, 0.0), 1.0)))
''',
    "parking_api.py": '''import json
import os
from pathlib import Path

from fastapi import FastAPI, Query

from parking_model import free_spaces

WEIGHTS = json.loads(Path(__file__).with_name("weights.json").read_text())
app = FastAPI(title="Parking forecast")


@app.get("/health")
def health():
    return {"status": "ok", "version": os.environ.get("APP_VERSION", "dev")}


@app.get("/forecast")
def forecast(weekday: int = Query(ge=0, le=6), hour: int = Query(ge=0, le=23)):
    return {"free_spaces": free_spaces(WEIGHTS, weekday, hour)}
''',
    "test_parking_api.py": '''from fastapi.testclient import TestClient

from parking_api import app

client = TestClient(app)


def test_busy_wednesday():
    reply = client.get("/forecast?weekday=2&hour=13")
    assert reply.json() == {"free_spaces": 18}


def test_rejects_hour_24():
    assert client.get("/forecast?weekday=2&hour=24").status_code == 422
''',
    "weights.json": json.dumps({"capacity": 120, "base": 0.25, "midday": 0.6,
                                "weekend_drop": 0.2}) + "\n",
    "requirements.txt": "fastapi\nuvicorn\n",
    "requirements-dev.txt": "-r requirements.txt\nhttpx2==2.18.2\npytest==9.2.0\nruff==0.17.8\n",
    "pyproject.toml": '''[tool.ruff]
extend-exclude = ["check_release.py", "make_project.py"]

[tool.ruff.lint]
select = ["E", "F", "B", "I"]
''',
    ".env": "PARKING_ADMIN_KEY=not-a-real-key-8c1f\n",
    "ops/.env": "DEPLOY_TOKEN=not-a-real-token-77b2\n",
    ".venv/pyvenv.cfg": "home = somewhere\n",
    "__pycache__/parking_model.cpython-313.pyc": "compiled\n",
    "tools/__pycache__/clean.cpython-313.pyc": "compiled\n",
}


def make_project(folder="."):
    folder = Path(folder)
    rng = random.Random(3)
    rows = ["minute,free_spaces"] + [f"{m},{rng.randint(0, 120)}" for m in range(20000)]
    files = FILES | {"data/sensor_log.csv": "\n".join(rows) + "\n"}
    for name, text in files.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():                      # never overwrite your work
            path.write_text(text, encoding="utf-8")
    return len(files)


if __name__ == "__main__":
    print(make_project(), "files are in place")
```

```text
13 files are in place
```

| File | What it is |
|---|---|
| `parking_api.py`, `parking_model.py`, `weights.json` | the service and its model: the image needs all three |
| `test_parking_api.py`, `requirements-dev.txt`, `pyproject.toml` | tests and lint settings |
| `requirements.txt` | what the service needs, without versions |
| `.env`, `ops/.env` | pretend secrets that must never enter an image |
| `.venv/`, `__pycache__/` folders, `data/` | local clutter and data that do not belong in an image |

Files and folders whose names start with a dot are hidden by default in many file browsers. Run `ls -a` (or `dir -Force` in PowerShell) to see them.

## What to do

**1. Pin and test.** In a [virtual environment](../../getting-started/setup/README.md#5-option-a-a-venv-environment), install `requirements-dev.txt`, then pin every line of `requirements.txt` with `==` to the version you got (`python -m pip show fastapi uvicorn`). Run `ruff check .` and `python -m pytest -q`: both should pass before you go on.

**2. Write `.dockerignore`.** Keep the secrets, the virtual environment, the caches and the data out, wherever in the folder they are. The files the service needs must stay in.

**3. Write `Dockerfile`.**

- a `slim` Python base image with a version number, and a `WORKDIR`;
- `requirements.txt` copied and installed, without pip's cache, before anything else is copied;
- the three files of the service copied after that;
- a user that is not `root`, and no secret anywhere;
- a `HEALTHCHECK` that calls `/health`;
- an exec-form `CMD` that starts Uvicorn with `parking_api:app` on `0.0.0.0`.

**4. Write `.github/workflows/ci.yml`.**

- runs on `push` and `pull_request`, with top-level permissions `contents: read`;
- a test job that checks out the code, sets up Python, installs, runs `ruff check` and `pytest`;
- a publish job that needs the test job, runs only on a push to `main`, adds `packages: write`, logs in to `ghcr.io` with `GITHUB_TOKEN`, and builds and pushes the folder with a tag that contains the commit's ID.

**5. Write `RELEASE.md`**, at most one page: how a new version reaches staging and production, which strategy you use and why, what must be true to continue, what you watch, and the exact command that rolls back.

## Check your work

Save this as `check_release.py` next to your files and run `python check_release.py`. It reads your files as text and needs only the standard library.

```python
"""Check requirements.txt, Dockerfile, .dockerignore and the workflow. No Docker needed."""
import json
import posixpath
import re
import sys
from fnmatch import fnmatchcase
from pathlib import Path

NEEDED = ["parking_api.py", "parking_model.py", "weights.json", "requirements.txt"]
PRIVATE = [".env", "ops/.env", ".venv/pyvenv.cfg", "data/sensor_log.csv",
           "__pycache__/parking_model.cpython-313.pyc",
           "tools/__pycache__/clean.cpython-313.pyc"]
failures = []


def check(label, passed):
    print("PASS" if passed else "FAIL", label)
    if not passed:
        failures.append(label)


def read(name):
    path = Path(name)
    check(f"{name} exists", path.is_file())
    return path.read_text(encoding="utf-8-sig") if path.is_file() else ""


# ---------- .dockerignore ----------

def pattern_regex(pattern):
    out, i = "", 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out, i = out + "(?:[^/]+/)*", i + 3
        elif pattern.startswith("**", i):
            out, i = out + ".*", i + 2
        elif pattern[i] in "*?":
            out, i = out + ("[^/]*" if pattern[i] == "*" else "[^/]"), i + 1
        else:
            out, i = out + re.escape(pattern[i]), i + 1
    return re.compile(out)


def is_ignored(path, ignore_text):
    parts = path.split("/")
    prefixes = ["/".join(parts[:n]) for n in range(1, len(parts) + 1)]
    ignored = False
    for line in ignore_text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        keep = line.startswith("!")
        regex = pattern_regex(posixpath.normpath(line.lstrip("!").strip()).strip("/"))
        if any(regex.fullmatch(prefix) for prefix in prefixes):
            ignored = not keep
    return ignored


# ---------- Dockerfile ----------

def instructions(text):
    """Return (NAME, arguments) pairs of the last build stage."""
    kept = [line for line in text.splitlines() if not line.lstrip().startswith("#")]
    continuation = re.escape(chr(92)) + r"[ \t]*\n"      # a backslash ends the line
    joined = re.sub(continuation, " ", "\n".join(kept))
    pairs = []
    for line in joined.splitlines():
        if line.strip():
            name, _, rest = line.strip().partition(" ")
            if name.upper() == "FROM":
                pairs = []
            pairs.append((name.upper(), rest.strip()))
    return pairs


def exec_list(arguments):
    try:
        value = json.loads(arguments)
    except ValueError:
        return None
    return value if isinstance(value, list) and all(isinstance(v, str) for v in value) else None


def copy_sources(arguments):
    words = exec_list(arguments) or arguments.split()
    words = [w for w in words if not w.startswith("--")]
    return words[:-1]


def copied(source, files):
    """The files of the build context that one COPY source picks up."""
    source = posixpath.normpath(source).lstrip("/")
    if source == ".":
        return set(files)
    parts = source.split("/")
    found = set()
    for name in files:
        head = name.split("/")[:len(parts)]
        if len(head) == len(parts) and all(map(fnmatchcase, head, parts)):
            found.add(name)
    return found


def check_dockerfile(text, ignore_text):
    steps = instructions(text)
    values = {}
    for name, arguments in steps:
        values.setdefault(name, []).append(arguments)
    base = values.get("FROM", [""])[-1].split(" ")[0]
    check("base image is a slim Python with a version number",
          re.fullmatch(r"python:3\.\d+(\.\d+)?-slim[\w.-]*(@sha256:\w+)?", base) is not None)
    check("WORKDIR is set", "WORKDIR" in values)

    install = next((i for i, (name, args) in enumerate(steps)
                    if name == "RUN" and "pip install" in args and "requirements.txt" in args), None)
    check("RUN installs requirements.txt with pip", install is not None)
    check("pip keeps no download cache",
          install is not None and "--no-cache-dir" in steps[install][1])

    files = [name for name in NEEDED + PRIVATE + ["test_parking_api.py"]
             if not is_ignored(name, ignore_text)]
    before, shipped = set(), set()
    for i, (name, arguments) in enumerate(steps):
        if name in ("COPY", "ADD") and "--from=" not in arguments:
            for source in copy_sources(arguments):
                shipped |= copied(source, files)
                if install is not None and i < install:
                    before |= copied(source, files)
    check("only requirements.txt is copied before the install", before == {"requirements.txt"})
    check("the image gets the code and weights.json", set(NEEDED) <= shipped)
    check("the image gets no secrets, data or caches", not shipped & set(PRIVATE))

    user = values.get("USER", ["root"])[-1].split(":")[0]
    check("the container does not run as root", user not in ("root", "0"))
    last = values.get("CMD", [""])[-1]
    command = exec_list(last)
    check("CMD is in exec form", command is not None)
    entry = exec_list(values.get("ENTRYPOINT", ["[]"])[-1]) or []
    line = " ".join(entry + (last.split() if command is None else command)).replace("=", " ")
    check("CMD starts uvicorn with parking_api:app",
          "uvicorn" in line and "parking_api:app" in line)
    check("the server listens on 0.0.0.0", "--host 0.0.0.0" in line)
    health = values.get("HEALTHCHECK", ["NONE"])[-1]
    check("there is a HEALTHCHECK that calls /health", "/health" in health)
    secret = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD)", re.IGNORECASE)
    named = [a for n, a in steps if n in ("ENV", "ARG") and secret.search(a.split("=")[0])]
    check("no secret in the Dockerfile", not named and "not-a-real" not in text)


# ---------- a reader for the plain YAML used in workflows ----------

KEY = re.compile(r"""("[^"]*"|'[^']*'|[^\s"'#\[{-][^:]*?|-[^\s:][^:]*?):(\s+|$)(.*)""")


def uncomment(text):
    quote = ""
    for i, char in enumerate(text):
        if quote:
            quote = "" if char == quote else quote
        elif char in "\"'" and (i == 0 or text[i - 1] in " [{,:"):
            quote = char
        elif char == "#" and (i == 0 or text[i - 1] == " "):
            return text[:i].rstrip()
    return text.rstrip()


def scalar(text):
    text = text.strip()
    if text[:1] + text[-1:] == "[]":
        return [scalar(part) for part in text[1:-1].split(",") if part.strip()]
    if text[:1] + text[-1:] == "{}":
        pairs = [part.partition(":") for part in text[1:-1].split(",") if part.strip()]
        return {key.strip(): scalar(value) for key, _, value in pairs}
    if len(text) > 1 and text[0] == text[-1] and text[0] in "\"'":
        return text[1:-1]
    if text in ("true", "false"):
        return text == "true"
    if re.fullmatch(r"-?\d+(\.\d+)?", text):
        return float(text) if "." in text else int(text)
    return text or None


def indent_of(row):
    return len(row) - len(row.lstrip(" "))


def skip(rows, i):
    while i < len(rows) and (not rows[i].strip() or rows[i].lstrip().startswith("#")):
        i += 1
    return i


def block(rows, i):
    """Read the mapping or list that starts at rows[i]. Return (value, next row)."""
    indent = indent_of(rows[i])
    is_list = rows[i].lstrip().startswith("- ")
    result = [] if is_list else {}
    while i < len(rows) and indent_of(rows[i]) == indent:
        text = uncomment(rows[i].lstrip())
        if is_list:
            if not text.startswith("- "):
                break
            if KEY.fullmatch(text[2:].lstrip()):       # "- key: value" starts a mapping
                rows[i] = " " * (indent + 2) + rows[i].lstrip()[2:].lstrip()
                item, i = block(rows, i)
            else:
                item, i = scalar(text[2:]), skip(rows, i + 1)
            result.append(item)
            continue
        match = KEY.fullmatch(text)
        if not match:
            if text.startswith("- "):
                break
            raise ValueError(f"cannot read the line: {text}")
        key, value = match[1].strip("\"'"), match[3].strip()
        if value[:1] in ("|", ">"):                    # block of text
            lines, i = [], i + 1
            while i < len(rows) and (not rows[i].strip() or indent_of(rows[i]) > indent):
                lines.append(rows[i].strip())
                i += 1
            result[key], i = "\n".join(lines).strip(), skip(rows, i)
            continue
        i = skip(rows, i + 1)
        if value:
            result[key] = scalar(value)
        elif i < len(rows) and (indent_of(rows[i]) > indent or (
                indent_of(rows[i]) == indent and rows[i].lstrip().startswith("- "))):
            result[key], i = block(rows, i)
        else:
            result[key] = None
    return result, i


def parse_yaml(text):
    rows = text.splitlines()
    start = skip(rows, 0)
    if start == len(rows):
        return {}
    value, end = block(rows, start)
    if end < len(rows):
        raise ValueError(f"unexpected indentation: {rows[end].strip()}")
    return value


# ---------- the workflow ----------

def uses(step, action):
    return str(step.get("uses", "")).startswith(action + "@")


def commands(group):
    """The shell lines of a job's run steps, in order."""
    return [line.strip() for step in group for line in str(step.get("run", "")).splitlines()]


def position(lines, pattern):
    return next((i for i, line in enumerate(lines) if re.match(pattern, line)), None)


PYTEST = r"(python -m )?pytest\b"


def check_workflow(text):
    try:
        flow = parse_yaml(text)
        jobs = {name: job for name, job in flow["jobs"].items()}
        steps = {name: list(job["steps"]) for name, job in jobs.items()}
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        check(f"the workflow can be read ({type(error).__name__}: {error})", False)
        return
    events = flow.get("on")
    events = [events] if isinstance(events, str) else list(events or [])
    check("it runs on push and on pull_request", {"push", "pull_request"} <= set(events))
    check("top-level permissions are contents: read only",
          flow.get("permissions") == {"contents": "read"})
    check("no job asks for write-all",
          all(job.get("permissions") != "write-all" for job in jobs.values()))
    check("no step ignores failure",
          not any(step.get("continue-on-error") for group in steps.values() for step in group))
    check("no secret is written in the file", "not-a-real" not in text)

    tests = [name for name, group in steps.items()
             if position(commands(group), PYTEST) is not None]
    check("one job runs pytest", len(tests) == 1)
    if len(tests) == 1:
        group = steps[tests[0]]
        check("the test job checks out the code first", uses(group[0], "actions/checkout"))
        versions = [step.get("with", {}).get("python-version") for step in group
                    if uses(step, "actions/setup-python")]
        check("setup-python gets a quoted version",
              len(versions) == 1 and re.fullmatch(r"3\.\d+", str(versions[0])) is not None
              and isinstance(versions[0], str))
        lines = commands(group)
        install = position(lines, r"(python -m )?pip install\b")
        lint = position(lines, r"(python -m )?ruff check\b")
        check("it installs, then runs ruff check and pytest",
              install is not None and lint is not None
              and min(lint, position(lines, PYTEST)) > install)

    builds = [name for name, group in steps.items()
              if any(uses(step, "docker/build-push-action") for step in group)]
    check("one job uses docker/build-push-action", len(builds) == 1)
    if len(builds) != 1 or len(tests) != 1:
        return
    job, group = jobs[builds[0]], steps[builds[0]]
    needs = job.get("needs")
    check("publishing needs the test job",
          tests[0] in (needs if isinstance(needs, list) else [needs]))
    condition = str(job.get("if", ""))
    check("it publishes only on a push to main",
          re.search(r"event_name\s*==\s*'push'", condition) is not None
          and "refs/heads/main" in condition and "||" not in condition)
    check("its permissions are contents: read and packages: write",
          job.get("permissions") == {"contents": "read", "packages": "write"})
    check("it checks out the code", any(uses(step, "actions/checkout") for step in group))
    login = [step.get("with", {}) for step in group if uses(step, "docker/login-action")]
    check("it logs in to ghcr.io with GITHUB_TOKEN",
          len(login) == 1 and login[0].get("registry") == "ghcr.io"
          and "secrets.GITHUB_TOKEN" in str(login[0].get("password")))
    inputs = next(s for s in group if uses(s, "docker/build-push-action")).get("with", {})
    check("it builds the checked-out folder and pushes",
          inputs.get("context") == "." and inputs.get("push") is True)
    tags = str(inputs.get("tags", ""))
    check("the image is tagged with the commit and not latest",
          "ghcr.io/" in tags and "github.sha" in tags and ":latest" not in tags)


def main():
    requirements = read("requirements.txt")
    lines = [line.split("#")[0].strip() for line in requirements.splitlines()]
    lines = [line for line in lines if line]
    check("every requirement is pinned with ==", bool(lines) and all("==" in s for s in lines))
    ignore_text = read(".dockerignore")
    sent = [name for name in PRIVATE if not is_ignored(name, ignore_text)]
    check(f"private files and caches stay out of the build context {sent or ''}".strip(), not sent)
    kept = [name for name in NEEDED if is_ignored(name, ignore_text)]
    check(f"needed files stay in the build context {kept or ''}".strip(), not kept)
    check_dockerfile(read("Dockerfile"), ignore_text)
    check_workflow(read(".github/workflows/ci.yml"))
    print(f"{len(failures)} failed" if failures else "all checks passed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
```

A finished solution ends with `all checks passed`. Read each failing line as a rule above that does not hold yet. The script is stricter than Docker and GitHub in places: it expects the single-quoted `'push'` and `refs/heads/main` in the publish job's `if`, and it reads only plain YAML. It cannot build an image or run a workflow, so a pass does not prove that either one works. It does not read `RELEASE.md`.

## Optional: with Docker

```bash
docker build -t roadmap-parking:1 .
docker run -d --name roadmap-parking -p 127.0.0.1:18004:8000 roadmap-parking:1
curl "http://127.0.0.1:18004/forecast?weekday=2&hour=13"
docker exec roadmap-parking id
docker ps
docker stop roadmap-parking
docker rm roadmap-parking
```

(In Windows PowerShell type `curl.exe`.) The request should report 18 free spaces, `id` should show a user other than `root`, and after a few seconds `docker ps` should mark the container healthy. Then change a line in `parking_model.py` and build again: the install step should be marked `CACHED`.

## Optional: with GitHub

Push the folder to a repository of your own, after adding a `.gitignore` that lists `.env`, `ops/.env`, `.venv/`, `__pycache__/` and `data/`. Read `git status` before the first commit. Watch the run in the **Actions** tab, then break a test on a branch, open a pull request and read the failed step.

## Hints, in order

1. Run the checker early. Failures for files you have not written are expected.
2. The [lesson's Dockerfile](README.md#2-a-dockerfile-for-a-small-service) copies `*.py`. Is that enough here?
3. `.env` in `.dockerignore` does not cover `ops/.env`. [Why?](README.md#2-a-dockerfile-for-a-small-service)
4. Quote the Python version in the workflow.
5. The [publish job](README.md#publishing-an-image) of the lesson is close to what you need.

## To think about

Write a few sentences on each. The weights change every week while the code does not: should they stay inside the image? A secret was copied into an image that you have already pushed: what do you do first? The new version passes every test and predicts 20 spaces too many on Fridays: which part of your release plan notices?

## Stretch

Add a smoke test script, as in the [mini-project](README.md#mini-project-release-version-2), that checks `/health` and one forecast of a running container, and use it in your release plan.
