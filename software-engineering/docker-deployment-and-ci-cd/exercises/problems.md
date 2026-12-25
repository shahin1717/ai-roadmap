# Exercises: Docker, Deployment and CI/CD

Ten problems, easy to harder. Problems 1, 3, 4, 5, 8 and 9 need no Docker. Problems 2, 6, 7 and 10 do. Write down your answer before you run anything. Worked answers are in [solutions.md](solutions.md), and the ideas are in the [topic](../README.md).

Every Docker name below starts with `roadmap-`. Remove only what you created, by name.

## Warm up

**1. Image, container or registry?** Say which word each sentence is about.

1. It is read-only, and ten copies of a service can start from it.
2. It has stopped, and its changed files are still there.
3. A server downloads a new version from it on release day.
4. `docker rm` deletes it.
5. `docker build` produces it.
6. `ghcr.io` is one.

**2. The wrong port.** Start a server that listens on port 9000 inside its container, published on port 18002 of your machine. Open the page and check it works. Then remove the container and start it again with `-p 127.0.0.1:18002:8000`, leaving the command unchanged. Predict what the browser shows and what `docker ps` shows. Use the container name `roadmap-ex2`.

**3. Which steps run again?**

```dockerfile
FROM python:3.13.18-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN python -m compileall -q .
```

The image was built once. For each change, say which lines run again on the next build.

1. You edit `notes.txt`, which `.dockerignore` does not mention.
2. You add a package to `requirements.txt`.
3. You add `curl` to the `apt-get install` line.
4. You change nothing and build a month later on the same machine.

## Core

**4. Review a Dockerfile.** Find at least six problems, then write a better version.

```dockerfile
FROM python
COPY . .
ENV API_KEY=s3cret-123
RUN pip install -r requirements.txt
CMD uvicorn ride_api:app --reload
```

**5. What gets in?** A folder holds `app.py`, `train.log`, `logs/old.log`, `src/util.pyc`, `data/big.csv`, `data/sample.csv`, `.env` and `src/.env`. Its `.dockerignore` is:

```text
*.log
**/*.pyc
data/
!data/sample.csv
.env
```

Which files are sent to the build? Which of them should not be, and how do you fix the file?

**6. Your own image.** Save this as `app.py` in an empty folder:

```python
"""A tiny web service that uses only the standard library."""
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

GREETING = os.environ.get("GREETING", "hello")


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        body = f"{GREETING}\n".encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


ThreadingHTTPServer(("0.0.0.0", 8000), Handler).serve_forever()
```

Write a Dockerfile with a pinned base image, a non-root user and an exec-form `CMD`. Build it as `roadmap-greet:1`, run it with the greeting `hi` on `127.0.0.1:18003`, and prove that the program does not run as `root`.

**7. What survives?** Using the image `python:3.13.18-slim` and a volume called `roadmap-notes`, run one container that adds a line to `/data/note.txt`, then another that does the same, then a third that prints the file. Each container should delete itself. How many lines do you expect? What would you see without the volume?

**8. Debug a workflow.** This file is valid workflow syntax, yet it has at least five problems.

```yaml
name: CI
on: push
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/setup-python@v7
        with:
          python-version: 3.10
      - run: python -m pytest -q
        continue-on-error: true
      - run: python -m pip install -r requirements-dev.txt
  publish:
    runs-on: ubuntu-latest
    permissions: write-all
    steps:
      - uses: actions/checkout@v7
      - run: echo "publishing"
```

## Harder

**9. A rollback rule.** Write `decide(old_errors, old_total, new_errors, new_total, min_requests=500, margin=0.01)` for a canary. It returns `"wait"` while the new version has handled fewer than `min_requests` requests (or the old one none), `"rollback"` if the new error rate exceeds the old one by more than `margin`, and `"promote"` otherwise. Try these inputs: `(90, 9000, 3, 100)`, `(90, 9000, 9, 600)`, `(90, 9000, 18, 600)` and `(450, 9000, 33, 600)`.

**10. Count the rides.** In the lesson's project, add `GET /rides/count` to `ride_log_api.py`. It should answer `{"count": n}`, also before any ride was saved. Rebuild with Compose, save a ride, run `down` and `up`, and check the count. Then predict what would happen without the `volumes` lines of the `db` service.
