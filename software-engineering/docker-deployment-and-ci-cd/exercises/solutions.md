# Solutions: Docker, Deployment and CI/CD

Back to the [problems](problems.md) or the [topic](../README.md).

## 1. Image, container or registry?

1. Image. 2. Container. 3. Registry. 4. Container (`docker image rm` removes images). 5. Image. 6. Registry.

## 2. The wrong port

```bash
docker run -d --name roadmap-ex2 -p 127.0.0.1:18002:9000 python:3.13.18-slim python -m http.server 9000
docker stop roadmap-ex2
docker rm roadmap-ex2
docker run -d --name roadmap-ex2 -p 127.0.0.1:18002:8000 python:3.13.18-slim python -m http.server 9000
docker ps
docker logs roadmap-ex2
docker stop roadmap-ex2
docker rm roadmap-ex2
```

Run the commands one at a time and open `http://127.0.0.1:18002` after each `run`. The first time you get a file listing. The second time the browser reports a failed or closed connection, although `docker ps` still shows the container as `Up`: the program runs, but Docker forwards to port 8000 and nothing listens there. The logs of the second container have no line for your request. `Up` means that the process exists, which is why services have health checks.

## 3. Which steps run again?

1. `COPY . .` and the `compileall` line after it.
2. From `COPY requirements.txt .` to the end. The system package stays cached.
3. From the `apt-get` line to the end, because the text of that instruction changed.
4. None. The cache compares the instruction text and copied files, and never asks whether newer system packages exist. Build with `--no-cache` (and `--pull` for a newer base image) from time to time.

## 4. Review a Dockerfile

- `FROM python` has no version: the next build may use another Python.
- `COPY . .` comes before the install, so every edit reinstalls the packages. Without a `.dockerignore` it also copies `.env` and `.git`.
- The key is written into the image. Remove the line, pass the key at run time, and **replace the key**, since it has been exposed.
- There is no `WORKDIR`, so files land in the root folder `/`.
- `pip` keeps its download cache in the image.
- Everything runs as `root`.
- The shell form of `CMD` may keep the stop signal from reaching Uvicorn.
- `--reload` restarts on file changes, which is for development.
- Without `--host 0.0.0.0` the server cannot be reached through a published port.

A better version is the [lesson's Dockerfile](../README.md#2-a-dockerfile-for-a-small-service).

## 5. What gets in?

Sent: `app.py`, `logs/old.log`, `data/sample.csv` and `src/.env`.

`*.log` and `.env` match only at the top of the folder, which lets `logs/old.log` and `src/.env` through. The `!` line brings `data/sample.csv` back even though its folder is excluded (in `.gitignore` that would not work). Use these patterns:

```text
**/*.log
**/*.pyc
data/
!data/sample.csv
**/.env
```

The function in section 2 of the [notebook](../notebook.ipynb) gives the same lists. It is a simplified model, so for an important secret, inspect the built image too.

## 6. Your own image

Save this as `Dockerfile` next to `app.py`:

```dockerfile
FROM python:3.13.18-slim
RUN useradd --create-home --uid 10001 app
WORKDIR /app
COPY app.py .
USER 10001
CMD ["python", "app.py"]
```

```bash
docker build -t roadmap-greet:1 .
docker run -d --name roadmap-greet -e GREETING=hi -p 127.0.0.1:18003:8000 roadmap-greet:1
curl http://127.0.0.1:18003
docker exec roadmap-greet id
docker stop roadmap-greet
docker rm roadmap-greet
```

`curl` should print `hi`. `docker exec` runs a command in a running container, and `id` should report user ID 10001, not 0 (which is `root`). Stopping takes about 10 seconds because `app.py` does not handle the stop signal. Uvicorn does.

## 7. What survives?

```bash
docker run --rm -v roadmap-notes:/data python:3.13.18-slim python -c "open('/data/note.txt', 'a').write('ran\n')"
docker run --rm -v roadmap-notes:/data python:3.13.18-slim python -c "open('/data/note.txt', 'a').write('ran\n')"
docker run --rm -v roadmap-notes:/data python:3.13.18-slim cat /data/note.txt
docker volume rm roadmap-notes
```

The third container should print `ran` twice. Docker creates the volume the first time it is named. Without `-v`, the first command fails because the image has no `/data` folder. If it had one, each container would write into its own layer, which `--rm` throws away.

## 8. Debug a workflow

- `python-version: 3.10` without quotes is the number 3.1 in YAML. Write `"3.10"`.
- The `test` job never checks out the repository, so there is no code to test.
- The tests run before the packages are installed.
- `continue-on-error: true` lets the job pass when the tests fail.
- `publish` has no `needs: test`, so it can publish broken code.
- `permissions: write-all` hands out far more than publishing needs.
- `on: push` leaves pull requests from forks unchecked, and `publish` runs for every branch.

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
          python-version: "3.10"
      - run: python -m pip install -r requirements-dev.txt
      - run: python -m pytest -q

  publish:
    needs: test
    if: github.event_name == 'push' && github.ref == 'refs/heads/main'
    runs-on: ubuntu-latest
    permissions:
      contents: read
      packages: write
    steps:
      - uses: actions/checkout@v7
      - run: echo "publishing"
```

The free tool [actionlint](https://github.com/rhysd/actionlint) finds mistakes in workflow syntax and expressions. It accepts both files here, because these problems are about what the steps mean.

## 9. A rollback rule

```python
def decide(old_errors, old_total, new_errors, new_total,
           min_requests=500, margin=0.01):
    """Return "wait", "rollback" or "promote" for a canary."""
    if old_total == 0 or new_total < min_requests:
        return "wait"
    if new_errors / new_total > old_errors / old_total + margin:
        return "rollback"
    return "promote"


print(decide(90, 9000, 3, 100))
print(decide(90, 9000, 9, 600))
print(decide(90, 9000, 18, 600))
print(decide(450, 9000, 33, 600))
```

```text
wait
promote
rollback
promote
```

The first case has a 3% error rate, but on only 100 requests. In the last one the new rate, 5.5%, is high and still within one percentage point of the old 5%. A real rule would also set an absolute limit, and would watch reply times.

## 10. Count the rides

Add this to the end of `ride_log_api.py`:

```python
@app.get("/rides/count")
def count_rides():
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        conn.execute(TABLE)
        (count,) = conn.execute("SELECT count(*) FROM rides").fetchone()
    return {"count": count}
```

```bash
docker compose up -d --build --wait
curl -X POST http://127.0.0.1:18000/rides -H "Content-Type: application/json" -d '{"distance_km": 4, "climb_m": 50}'
curl http://127.0.0.1:18000/rides/count
docker compose down
docker compose up -d --wait
curl http://127.0.0.1:18000/rides/count
docker compose down
```

The two counts should be equal. If you ran the lesson's commands before, the volume already holds rides, so the number is higher than 1.

Without the `volumes` lines the second count is 0. The `postgres` image then stores its data in an anonymous volume, and after `down` the new container gets a fresh one. The old volume stays on your disk with a random name.
