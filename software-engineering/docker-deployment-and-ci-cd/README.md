# Docker, Deployment and CI/CD

**Course:** [Software Engineering](../README.md) · **Hands-on:** [notebook.ipynb](notebook.ipynb) · **Practice:** [exercises](exercises/problems.md), [assignment](assignment.md)

Your service passes its tests on your laptop. On the server it crashes at start-up, because the server has another Python version and nobody remembers what was installed by hand. This topic shows how to pack a program together with what it needs, have every change checked automatically, and put a new version in front of users with a way back.

## Learning goals

By the end of this topic you can:

- write a Dockerfile for a small service and explain what each line does and when it is rebuilt;
- run containers with published ports, settings, volumes and a database beside them;
- write a GitHub Actions workflow that lints and tests every push, then publishes an image;
- compare release strategies and write a release plan with a health check and a rollback.

## Prerequisites

- [APIs and Web Services](../apis-and-web-services/README.md#6-a-service-with-fastapi) (FastAPI, ports, status codes), [pytest](../testing-and-debugging/README.md#2-your-first-tests-with-pytest), [Ruff](../clean-code-and-refactoring/README.md#6-style-and-tools), and [branches and pull requests](../git-and-github/README.md#8-working-with-other-people).
- [Virtual environments](../../getting-started/setup/README.md#3-why-environments-exist) and Python 3.10 or newer.
- For the Docker commands, [Docker Desktop or Docker Engine](https://docs.docker.com/get-docker/). On Windows and Mac, Linux containers run inside a small virtual machine that Docker Desktop manages for you. You can read the whole page and do much of the practice without installing it.

## Outline

Containers: [images](#1-images-and-containers), [a Dockerfile](#2-a-dockerfile-for-a-small-service), [settings and data](#3-settings-data-and-several-containers). Delivery: [CI and delivery](#4-ci-and-delivery-with-github-actions), [releasing](#5-releasing-safely), then a [mini-project](#mini-project-release-version-2). This topic owns Docker and CI/CD, and MLOps applies them to models ([ownership map](../../docs/design-notes.md)).

| Left for later | Where |
|---|---|
| Model registries, data versions, drift, GPU images | [MLOps](../../deep-learning/mlops/README.md) |

## Key intuition

| Term | Meaning |
|---|---|
| image | a read-only package: a program, its libraries and how to start it |
| container | a running (or stopped) instance of an image |
| registry | a server that stores images so that other machines can download them |
| Dockerfile | the text recipe that builds an image |
| volume | storage that outlives a container |
| CI, CD | checking every change automatically; keeping it releasable, or releasing it |

### 1. Images and containers

A program depends on more than its source: the Python version, the installed packages, system libraries, settings and files that happen to be there. A `requirements.txt` records only some of that. Run this inside any virtual environment:

```python
import platform, sqlite3, sys

print("Python", platform.python_version())
print("SQLite", sqlite3.sqlite_version)
print("inside a venv:", sys.prefix != sys.base_prefix)
```

```text
Python 3.13.13
SQLite 3.53.3
inside a venv: True
```

Your numbers may differ. SQLite is a C library that came with this Python or with the operating system, and no line of `requirements.txt` chooses it.

An [**image**](https://docs.docker.com/learn/content/what-is-a-container/) packs those files together, down to the system libraries. A **container** is a process started from an image, with its own view of files and network. A **registry** carries images to other machines. Settings and data are still supplied from outside (section 3).

| | Has its own | Shares with the host |
|---|---|---|
| virtual environment (venv) | Python packages | the interpreter, system libraries, everything else |
| container | files, libraries, interpreter, processes, network | the operating system's kernel (its core) |
| virtual machine | a whole operating system, kernel included | only the hardware |

A virtual machine is therefore heavier and more strongly separated than a container. An image also targets a processor type, so one built for `amd64` servers may not run well on an ARM machine.

Docker Hub, the default registry, has official Python images. In `python:3.13.18-slim`, `python` is the repository and `3.13.18-slim` a **tag**, a label that picks one version. This starts a small web server from it:

```bash
docker run -d --name roadmap-web -p 127.0.0.1:18001:8000 python:3.13.18-slim python -m http.server 8000
docker ps
docker logs roadmap-web
docker stop roadmap-web
docker rm roadmap-web
```

`-d` runs in the background, `--name` gives a name for later commands, and `-p 127.0.0.1:18001:8000` sends port 18001 of this machine to port 8000 in the container. The words after the image are the command to run. The first run downloads (**pulls**) the image. `docker ps` should list `roadmap-web` with a status that starts with `Up`. Before stopping it, open `http://127.0.0.1:18001` to see a file listing from inside the container, then read the logs: each request has a line. `stop` asks the program to finish and kills it after 10 seconds. Expect the full wait here, since a container's first process ignores the request unless it handles it, and this one does not. `rm` deletes the container and keeps the image.

> [!WARNING]
> Without `127.0.0.1:` in `-p`, the port is published on every network interface, so other computers may reach it. Be careful with cleanup advice too: `docker system prune` removes all stopped containers, unused networks, dangling images and build cache, including those of your other projects. Remove things by name.

**Check yourself:** (1) Which would let two projects use different versions of a system library, a venv or a container? (2) In `-p 9000:8000`, which number does your browser use?

<details><summary>Answers</summary>

(1) A container. A venv only separates Python packages. (2) 9000. The first number is on your machine, the second inside the container.

</details>

### 2. A Dockerfile for a small service

The service predicts how long a bike ride takes, with a hand-written model: 3 minutes to set off, 3.5 per kilometre and 1 per 10 metres climbed. For 4 km with 50 m of climbing that is 3 + 14 + 5 = 22 minutes. In a new folder, save this as `ride_api.py`:

```python
"""Predict how long a bike ride takes. The model is written by hand."""
import os

from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

VERSION = os.environ.get("APP_VERSION", "dev")


class Ride(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    distance_km: float = Field(gt=0, le=200)
    climb_m: float = Field(ge=0, le=5000)


def predict_minutes(ride: Ride) -> float:
    """3 minutes to set off, 3.5 per kilometre, 1 per 10 metres climbed."""
    return round(3 + 3.5 * ride.distance_km + 0.1 * ride.climb_m, 1)


app = FastAPI(title="Ride time")


@app.get("/health")
def health():
    return {"status": "ok", "version": VERSION}


@app.post("/predict")
def predict(ride: Ride):
    return {"minutes": predict_minutes(ride)}
```

Save this as `requirements.txt` (the last package is for section 3):

```text
fastapi==0.168.4
uvicorn==0.58.0
psycopg[binary]==3.3.11
```

`==` [pins](../../getting-started/setup/README.md#4-how-pip-works) a version. The packages these three depend on can still change; `python -m pip freeze` in a clean environment lists them all.

Check the model without Docker first, in an [activated venv](../../getting-started/setup/README.md#5-option-a-a-venv-environment):

```bash
python -m pip install -r requirements.txt
python -c "from ride_api import *; print(predict_minutes(Ride(distance_km=4, climb_m=50)))"
```

```text
22.0
```

Now save this as `Dockerfile`, with no extension:

```dockerfile
FROM python:3.13.18-slim
RUN useradd --create-home --uid 10001 app
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY *.py ./
ARG APP_VERSION=dev
ENV APP_VERSION=$APP_VERSION
USER 10001
EXPOSE 8000
HEALTHCHECK --interval=5s --timeout=3s \
  CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health')"]
CMD ["uvicorn", "ride_api:app", "--host", "0.0.0.0", "--port", "8000"]
```

| Line | What it does |
|---|---|
| `FROM`, `WORKDIR` | the image to start from, and the folder to work in |
| `RUN useradd` | creates an ordinary user; `RUN` executes while the image is built |
| `COPY`, `RUN pip` | install the packages, then add your code |
| `ARG`, `ENV` | a value given at build time, kept as an environment variable |
| `USER 10001` | run as that user, so a broken-into service is not the administrator (`root`) |
| `EXPOSE`, `CMD` | document the port (without publishing it); the default command |
| `HEALTHCHECK` | every 5 seconds, call `/health` to see whether the service answers |

The list form of `CMD`, called **exec form**, starts `uvicorn` directly. The plain form `CMD uvicorn ...` wraps it in a shell, `/bin/sh -c`, which may not pass the stop signal on. And `--host 0.0.0.0` means "listen on every interface of this container". Uvicorn's default, `127.0.0.1`, is the container's own private loopback, which the published port cannot reach. What reaches the outside is still decided by `-p`.

The build sends your folder to Docker as the **build context**. Save this as `.dockerignore` to keep things out of it:

```text
.git
.env
.venv
**/__pycache__
**/*.pyc
test_*.py
```

Unlike in [`.gitignore`](../git-and-github/README.md#3-useful-commits-and-gitignore), a pattern such as `.env` matches only at the top of the folder; `**/` means "at any depth".

Each instruction's result is a **layer**, and Docker [reuses cached layers](https://docs.docker.com/build/cache/invalidation/) until it meets an instruction that changed, or a `COPY` whose files changed. From that point on everything is built again. So the requirements are copied first: editing `ride_api.py` rebuilds from `COPY *.py` on, while editing `requirements.txt` also reinstalls the packages.

```bash
docker build -t roadmap-ride:1 .
docker run -d --name roadmap-ride -p 127.0.0.1:18000:8000 roadmap-ride:1
curl http://127.0.0.1:18000/health
docker stop roadmap-ride
docker rm roadmap-ride
```

`-t` names the image and the final dot is the build context. `curl` (`curl.exe` in Windows PowerShell) should answer with `status` set to `ok` and `version` to `dev`. Change the docstring and build again: the steps up to the install are marked `CACHED`. A tag can be republished with fixes; adding the image's digest (`@sha256:...`, a fingerprint of its content) freezes it exactly.

**Check yourself:** (1) What happens to the cache if you put `COPY . .` above `RUN pip install`? (2) The container runs, but `curl` gets no answer and the server was started with `--host 127.0.0.1`. Why?

<details><summary>Answers</summary>

(1) Any change to any file rebuilds the install step. (2) The server listens only inside the container's own loopback. It must listen on `0.0.0.0`.

</details>

### 3. Settings, data and several containers

One image should run everywhere, with the differences passed in as [environment variables](../apis-and-web-services/README.md#8-keys-tokens-and-basic-security), for example with `docker run -e APP_VERSION=test`.

**Never put a password or key into an image** with `ENV`, `ARG` or `COPY`. It stays there for anyone who gets the image, even if a later line deletes the file. Supply secrets when the container starts.

Files a container writes go into its own writable layer and disappear with `docker rm`. A **volume** is storage that Docker keeps separately. **Compose** describes several containers, their network and their volumes in one YAML file. YAML is a text format in which indentation shows nesting.

To see it, add a database that remembers every ride. Save this as `ride_log_api.py`:

```python
"""ride_api, plus a record of each ride in PostgreSQL."""
import os

import psycopg

from ride_api import Ride, app, predict_minutes

TABLE = "CREATE TABLE IF NOT EXISTS rides (km REAL, climb REAL, minutes REAL)"


@app.post("/rides", status_code=201)
def save_ride(ride: Ride):
    minutes = predict_minutes(ride)
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:  # commits on exit
        conn.execute(TABLE)
        conn.execute("INSERT INTO rides VALUES (%s, %s, %s)",  # values kept apart
                     (ride.distance_km, ride.climb_m, minutes))
    return {"minutes": minutes}
```

Save this as `compose.yaml`:

```yaml
name: roadmap-ride

services:
  api:
    build: .
    image: roadmap-ride:1
    command: ["uvicorn", "ride_log_api:app", "--host", "0.0.0.0", "--port", "8000"]
    environment:
      DATABASE_URL: postgresql://ride:${DB_PASSWORD}@db:5432/rides
    ports:
      - "127.0.0.1:18000:8000"
    depends_on:
      db:
        condition: service_healthy

  db:
    image: postgres:18.7-alpine
    environment:
      POSTGRES_USER: ride
      POSTGRES_PASSWORD: ${DB_PASSWORD:?set DB_PASSWORD in .env}
      POSTGRES_DB: rides
    volumes:
      - ride-data:/var/lib/postgresql
    healthcheck:
      test: ["CMD", "pg_isready", "-h", "127.0.0.1", "-U", "ride", "-d", "rides"]
      interval: 5s
      retries: 10

volumes:
  ride-data:
```

Each **service** can reach the others by name, so the database's host is `db`, and it publishes no port. `ride-data` is a named volume, mounted where PostgreSQL 18 images expect it. The health check and `depends_on` hold the API back until the database accepts connections.

Compose fills `${DB_PASSWORD}` from a file named `.env`. Create one with a random password, and list `.env` in `.gitignore` too:

```bash
python -c "import secrets, pathlib; pathlib.Path('.env').write_text('DB_PASSWORD=' + secrets.token_hex(16))"
docker compose up -d --build --wait
curl -X POST http://127.0.0.1:18000/rides -H "Content-Type: application/json" -d '{"distance_km": 4, "climb_m": 50}'
docker compose down
docker compose up -d --wait
docker compose exec db psql -U ride -d rides -c "SELECT count(*) FROM rides"
docker compose down
```

`--wait` returns once the services are healthy (or just running, if they have no health check). The `POST` answers with the minutes (in PowerShell, send it from `http://127.0.0.1:18000/docs`). `exec` runs a command inside a running container. The query should count one ride, because the volume survived the first `down`. Adding `-v` to `down` would delete the volume and its data.

To share load you can run several copies (**replicas**) of the API behind a **reverse proxy**, a server that receives requests and hands them on. Replicas are separate [processes](../concurrency-in-python/README.md#6-processes) with separate memory, so anything they must agree on belongs in the database. To run three of the image you built, save this as `compose.scale.yaml`:

```yaml
name: roadmap-scale

services:
  api:
    image: roadmap-ride:1
    deploy: {replicas: 3, endpoint_mode: dnsrr}

  proxy:
    image: caddy:2.11.9-alpine
    ports: ["127.0.0.1:18080:8080"]
    volumes: ["./Caddyfile.scale:/etc/caddy/Caddyfile:ro"]
```

The proxy is [Caddy](https://caddyserver.com/docs/). `dnsrr` makes the name `api` resolve to a list of the replicas' addresses, and Caddy takes turns among them. Save this as `Caddyfile.scale`:

```text
:8080 {
	reverse_proxy {
		dynamic a api 8000
		lb_policy round_robin
	}
}
```

```bash
docker compose -f compose.scale.yaml up -d --wait
curl http://127.0.0.1:18080/health
docker compose -f compose.scale.yaml logs api
docker compose -f compose.scale.yaml down
```

Repeat the `curl` a few times before reading the logs. Each log line starts with the replica that wrote it, such as `api-2`. Lines from `127.0.0.1` are the health checks. The others are your requests, and they should be spread over all three.

**Check yourself:** (1) Which option of `down` destroys the saved rides? (2) Why can a counter in a Python variable give wrong totals with three replicas?

<details><summary>Answers</summary>

(1) `-v`. (2) Each replica counts only the requests it received.

</details>

### 4. CI and delivery with GitHub Actions

**Continuous integration** (CI) means checking every change automatically when it is pushed, since checks that rely on memory get skipped. [GitHub Actions](https://docs.github.com/en/actions/get-started/understand-github-actions) can run them. A **workflow** is a YAML file in `.github/workflows/`. An **event**, such as a push or a pull request, starts it. It holds **jobs**, each run on a fresh virtual machine called a **runner**, and a job is a list of **steps**: a command (`run`) or a reusable **action** (`uses`).

Save this as `test_ride_api.py`:

```python
from fastapi.testclient import TestClient

from ride_api import app

client = TestClient(app)


def test_predicts_minutes():
    reply = client.post("/predict", json={"distance_km": 4, "climb_m": 50})
    assert reply.json() == {"minutes": 22.0}


def test_rejects_a_negative_distance():
    reply = client.post("/predict", json={"distance_km": -1, "climb_m": 50})
    assert reply.status_code == 422
```

Save this as `requirements-dev.txt`, the tools the image does not need (FastAPI's `TestClient` uses `httpx2`). Add the `pyproject.toml` from [Style and tools](../clean-code-and-refactoring/README.md#6-style-and-tools), which picks Ruff's rules.

```text
-r requirements.txt
httpx2==2.18.2
pytest==9.2.0
ruff==0.17.8
```

First run on your machine what the runner will run. Ruff should report that all checks passed, and pytest that 2 tests passed:

```bash
python -m pip install -r requirements-dev.txt
ruff check .
python -m pytest -q
```

Then save this as `.github/workflows/ci.yml`:

```yaml
name: CI

on: [push, pull_request]

permissions:
  contents: read

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - uses: actions/setup-python@v7
        with:
          python-version: "3.13"
      - run: python -m pip install -r requirements-dev.txt
      - run: ruff check .
      - run: python -m pytest -q
```

`checkout` copies your repository onto the runner and `setup-python` installs the version you name. A step fails when its command exits with a status other than 0, and by default the later steps of that job are skipped. `permissions` limits the access token that the job receives, here to reading the code. A branch with an open pull request is checked twice per push, once for each event.

When a run fails, open the **Actions** tab, the run, then the job: the failed step is expanded. Read it from the bottom. Suppose someone typed `0.01` for the climb factor. The test step would end as pytest does on your machine:

```text
test_ride_api.py:10: AssertionError
=========================== short test summary info ============================
FAILED test_ride_api.py::test_predicts_minutes - AssertionError: assert {'min...
1 failed, 1 passed in 0.22s
```

The summary names the test, and the line above it gives the file and line. Run that test locally, read the full report, fix the code and push again.

A red mark does not by itself stop a merge. In the repository settings, add a [branch protection rule](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/about-protected-branches) or ruleset for `main` that requires a pull request and requires the `test` check to pass. A check can be selected once it has passed in the past week. GitHub Free offers protected branches in public repositories.

#### Publishing an image

With [**continuous delivery**](https://martinfowler.com/bliki/ContinuousDelivery.html), every change that passes is built into something you could release at once, and a person decides when. With **continuous deployment**, it goes to users with no manual step. Both start by building the image once, in CI, and running that same image everywhere afterwards.

Add this second job to `ci.yml`, indented under `jobs:` beside `test`. Replace `your-name` with your GitHub account name in lower case, since image names may not contain capitals:

```yaml
  publish:
    needs: test
    if: github.event_name == 'push' && github.ref == 'refs/heads/main'
    runs-on: ubuntu-latest
    permissions:
      contents: read
      packages: write
    steps:
      - uses: actions/checkout@v7
      - uses: docker/login-action@v4
        with:
          registry: ghcr.io
          username: ${{ github.actor }}
          password: ${{ secrets.GITHUB_TOKEN }}
      - uses: docker/build-push-action@v7
        with:
          context: .
          push: true
          build-args: APP_VERSION=${{ github.sha }}
          tags: ghcr.io/your-name/ride-api:${{ github.sha }}
```

`needs` makes it wait for `test`, and `if` limits it to pushes to `main`. It pushes to [GitHub Container Registry](https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-container-registry) (`ghcr.io`). `GITHUB_TOKEN` is a token GitHub creates for the job, so you store no password. Only this job gets `packages: write`, the smallest set of rights that works (**least privilege**). `context: .` builds the checked-out folder, which makes `.dockerignore` apply. A new package is private: a server needs read access to pull it, or you make it public.

The tag is the commit's ID (`github.sha`), and the same value becomes `APP_VERSION`, so `/health` tells you which commit is running. Avoid deploying `latest`, which is only the tag Docker assumes when you give none. It moves, so two machines may pull different code under one name, and there is no earlier tag to return to. The `@v7` in `uses` is also a tag that its publisher can move. For stricter projects, GitHub advises [pinning actions to a full commit ID](https://docs.github.com/en/actions/reference/security/secure-use).

**Check yourself:** (1) Ruff fails. Do the tests run? (2) Two servers run `ride-api:latest`. Can you be sure they run the same code?

<details><summary>Answers</summary>

(1) No. The job stops at its first failed step. (2) No. Each got whatever `latest` meant when it pulled.

</details>

### 5. Releasing safely

A change usually passes through several **environments**, separate running copies with their own settings and data: **local** (your machine), **staging** (a rehearsal set up like the real one) and **production** (what real users use). A **release strategy** says how the new version replaces the old one.

| Strategy | How | Trade-off |
|---|---|---|
| basic (all at once) | stop the old, start the new | simplest; a gap in service, and every user meets a bug together |
| rolling | replace replicas a few at a time | little or no gap; both versions answer for a while |
| blue-green | start the new set beside the old, then switch all traffic | fast way back; needs double capacity during the release |
| canary | send a small share to the new version, watch, then increase | limits the damage; needs routing and good measurements |

A **health check** asks a container whether it can do its job, and Docker marks it `healthy` or `unhealthy` from the exit status of a command, here the one in the Dockerfile. A **rollback** returns to the previous version, so keep its tag written down. It restores code, not data: make database changes in a way the old code can still read.

A small service can run on your own server with Docker, on a **platform service** that takes your image and runs it for you, or on **Kubernetes**, a system for running containers across many machines, which this course only names. For your own server, save this as `compose.prod.yaml`:

```yaml
name: roadmap-ride-prod

services:
  api:
    image: ghcr.io/your-name/ride-api:${TAG:?set TAG to a commit SHA}
    restart: unless-stopped
    ports:
      - "127.0.0.1:18200:8000"
```

`TAG=NEW_SHA docker compose -f compose.prod.yaml up -d --wait` releases the commit with ID `NEW_SHA`, and the same line with the old commit's ID rolls back. Every Compose command on this file needs `TAG` set. Compose sees that the image changed and replaces the container, a basic deployment with a short gap. `--wait` fails if the service becomes unhealthy, and `restart: unless-stopped` starts it again after a crash or a reboot.

The app speaks plain HTTP and listens only on the server itself. In front of it goes a reverse proxy that handles [HTTPS](https://developer.mozilla.org/en-US/docs/Glossary/HTTPS). The encryption is called **TLS**, and the proxy **terminates** it: it holds the certificate (proof of the server's identity), decrypts each request and passes plain HTTP to the app inside the machine. With Caddy installed on the server, save this as `Caddyfile`, using your own domain, and start it with `caddy run`:

```text
api.example.com {
	reverse_proxy 127.0.0.1:18200
}
```

For a public domain, Caddy [obtains and renews the certificate by itself](https://caddyserver.com/docs/automatic-https). The domain's DNS records, which turn its name into an address, must point to the server, ports 80 and 443 must be open, and Caddy's data folder must survive restarts.

After a release, watch it. `TAG=NEW_SHA docker compose -f compose.prod.yaml logs -f` follows the output. Track requests, the share of errors, reply times and health, and decide beforehand which values trigger a rollback. [Log](../testing-and-debugging/README.md#92-logging-instead-of-print) no secrets or private inputs. By default Docker does not rotate log files, so [configure rotation](https://docs.docker.com/engine/logging/configure/) before they fill the disk.

**Check yourself:** (1) Which strategy keeps the old version ready while all users are on the new one? (2) Where is the traffic unencrypted in this setup?

<details><summary>Answers</summary>

(1) Blue-green, until you remove the old set. (2) Between the proxy and the app, inside the server.

</details>

## Mini-project: release version 2

Riders say that short trips are overestimated, so version 2 lowers the setting-off time from 3 minutes to 2.

**Keep a way back.** Before editing, build the current code under a version tag (without a registry, a local build stands in for the publish job): `docker build --build-arg APP_VERSION=v1 -t ghcr.io/your-name/ride-api:v1 .`

**Test first.** On a [branch](../git-and-github/README.md#5-branches), change `22.0` to `21.0` in the test and see it fail. Then change `3 +` to `2 +` in `ride_api.py`, update the docstring and see it pass. Open a pull request. Merging it publishes an image tagged with the commit.

A **smoke test** is a quick check that a deployed service does its main job. Save this as `smoke.py`:

```python
"""Usage: python smoke.py URL VERSION MINUTES"""
import json
import sys
import urllib.request

base, version, minutes = sys.argv[1:]
health = json.load(urllib.request.urlopen(f"{base}/health", timeout=5))
ride = urllib.request.Request(f"{base}/predict", b'{"distance_km": 4, "climb_m": 50}',
                              {"Content-Type": "application/json"})
answer = json.load(urllib.request.urlopen(ride, timeout=5))
good = health["version"] == version and answer["minutes"] == float(minutes)
print("PASS" if good else "FAIL", health, answer)
sys.exit(0 if good else 1)
```

**Rehearse the release and the rollback:**

```bash
docker build --build-arg APP_VERSION=v2 -t ghcr.io/your-name/ride-api:v2 .
TAG=v1 docker compose -f compose.prod.yaml up -d --wait
python smoke.py http://127.0.0.1:18200 v1 22.0
TAG=v2 docker compose -f compose.prod.yaml up -d --wait
python smoke.py http://127.0.0.1:18200 v2 21.0
TAG=v1 docker compose -f compose.prod.yaml up -d --wait
python smoke.py http://127.0.0.1:18200 v1 22.0
TAG=v1 docker compose -f compose.prod.yaml down
```

Each smoke test should print `PASS`. (In PowerShell, set `$env:TAG = "v1"` on its own line, then run the command without the prefix.) You can also try the script without Docker: run `python -m uvicorn ride_api:app --port 18200` with the environment variable `APP_VERSION` set to `v2`, and the `v2` check prints:

```text
PASS {'status': 'ok', 'version': 'v2'} {'minutes': 21.0}
```

**Write the plan** before release day:

| Step | Go on if | Otherwise |
|---|---|---|
| 1. Merge to `main` | `test` and `publish` are green | fix on a new commit |
| 2. Deploy the commit's image to staging | `smoke.py` prints `PASS` | stop; production is untouched |
| 3. Note the tag now in production, then deploy | healthy and `PASS` | roll back to the noted tag |
| 4. Watch for 30 minutes | errors and reply times as before | roll back, then investigate |

## Common mistakes

- **Copying all code before installing packages.** Every edit reinstalls everything.
- **A secret in `ENV`, `ARG` or a copied `.env`.** Deleting it in a later line does not remove it from the image. Change the secret.
- **`127.0.0.1` inside the container, or none in `-p` on your machine.** The first makes the service unreachable; the second may expose it to your network.
- **A workflow that nothing requires.** Red checks can still be merged until the branch is protected.

## Why this matters for AI/ML

A saved model often loads correctly only with the library versions that made it. An image keeps the code and those versions together, so the service that answers users runs what you tested. Keep large datasets out of the image and the build context.

The [tests for training code](../testing-and-debugging/README.md#tests-for-training-code) you know can run in CI: one tiny training step, the output's shape, one known prediction. Full training is usually too slow for every push. A canary suits a new model well, because a model can pass every test and still behave worse on real inputs.

## Summary

An image packs a program with its dependencies, and a container runs it. A Dockerfile orders steps so that the cache is useful, runs as an ordinary user and starts the server with exec form on `0.0.0.0`. Settings and secrets arrive at run time, and data lives in volumes. A workflow lints and tests each push and pull request, then publishes an image tagged by commit. A release plan names the strategy, the health check, what to watch and the tag to return to. This is the last topic of Software Engineering. Next is [What Is Machine Learning](../../machine-learning/what-is-machine-learning/README.md).

## Further reading

Official documentation and free reading are listed in [resources.md](resources.md).

## Practice

- [Notebook](notebook.ipynb): small Python models of these ideas. It needs no Docker and is not Docker.

  | Lesson section | Notebook section |
  |---|---|
  | 2. Cache and `.dockerignore` | 1. A layer cache, 2. What enters the build context |
  | 4. CI | 3. A tiny CI runner |
  | 5. Releases | 4. Replacing replicas, 5. A canary with automatic rollback |

- [Exercises](exercises/problems.md) (with [solutions](exercises/solutions.md)): ten problems, six of them without Docker.
- [Assignment](assignment.md): package and check a parking forecast service, with a script that checks your files.

---

[← Previous: Concurrency in Python](../concurrency-in-python/README.md) | [Next: What Is Machine Learning →](../../machine-learning/what-is-machine-learning/README.md)
