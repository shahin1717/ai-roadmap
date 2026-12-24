# APIs and Web Services

**Course:** [Software Engineering](../README.md) · **Hands-on:** [notebook.ipynb](notebook.ipynb) · **Practice:** [exercises](exercises/problems.md), [assignment](assignment.md)

Your model works in a script on your laptop, and now a phone app and a colleague's dashboard both want its predictions. Neither can import your Python file, but both can send a message over a network and read the reply. An API sets the rules for those messages. This topic shows how to call one, how to build one, and what to do when a call fails.

## Learning goals

By the end of this topic you can:

- read a request and a response, and pick a fitting method and status code;
- call an API with a timeout, error handling, careful retries and paging;
- build a REST-style FastAPI service that validates input, and test it without a server;
- protect it with an API key that never appears in your code.

## Prerequisites

- [Python Basics](../../getting-started/python-basics/README.md), and from [Python Beyond the Basics](../python-beyond-the-basics/README.md): [generators](../python-beyond-the-basics/README.md#5-iterators-and-generators), [JSON](../python-beyond-the-basics/README.md#6-files-csv-and-json) and [exceptions](../python-beyond-the-basics/README.md#7-exceptions).
- [pytest](../testing-and-debugging/README.md#2-your-first-tests-with-pytest), and Python 3.10 or newer as in [Setup](../../getting-started/setup/README.md#2-python-the-interpreter-and-its-versions). In your environment, run:

```bash
python -m pip install "fastapi[standard]" requests pytest
```

## Outline

Using an API: [client and server](#1-client-server-and-one-request), [HTTP](#2-http-messages-and-status-codes), [requests](#3-calling-an-api-with-requests), [retries and pages](#4-retries-and-pages), [REST](#5-rest-and-versions). Building one: [FastAPI](#6-a-service-with-fastapi), [errors and tests](#7-errors-limits-and-tests), [security](#8-keys-tokens-and-basic-security), then a [mini-project](#9-mini-project-a-prediction-service).

> [!NOTE]
> **Concept ownership.** This topic teaches HTTP, status codes, REST, API clients, request validation with FastAPI, and API keys and tokens. Later topics recap them and link back (see the [ownership map](../../docs/design-notes.md)).

| Left for later | Where |
|---|---|
| Threads, processes and `asyncio` | [Concurrency in Python](../concurrency-in-python/README.md) |
| Containers, deployment and setting up HTTPS | [Docker, Deployment and CI/CD](../docker-deployment-and-ci-cd/README.md) |
| Storing data so that it survives a restart | [Databases and SQL](../databases-and-sql/README.md) |
| Watching a model in production | [MLOps](../../deep-learning/mlops/README.md) |

## Key intuition

| Term | Meaning |
|---|---|
| API (application programming interface) | the agreed way for one program to ask another for something |
| server, client | the program that waits for requests, and the program that sends them |
| HTTP | the text protocol (set of message rules) of the web |
| endpoint | one method and path the server answers, such as `GET /runs` |
| status code | a number in the response that says how it went |

### 1. Client, server and one request

A library such as NumPy also has an API: the functions you may call. A **web API** offers functions over a network, so the two programs can run on different machines and be written in different languages. The client always speaks first: it sends one **request** and the server sends back one **response**.

```mermaid
sequenceDiagram
    participant C as Client (your script)
    participant S as Server
    C->>S: request: GET /runs/2
    S->>S: check it, look up run 2
    S-->>C: response: 200 OK and the data
    C->>C: check the status, use the data
```

A machine can run many servers, so each one listens on a numbered **port**. The address `127.0.0.1`, also called `localhost`, always means "this machine", which lets you practise with no network. To have something to call, save this as `practice_server.py` in an empty folder. It uses the standard library's [`http.server`](https://docs.python.org/3/library/http.server.html), which is not meant for production, and you need not follow every line yet.

```python
import itertools, json, threading, time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PAGES = {"/runs/2": {"id": 2, "model": "cnn"}, "/slow": {}, "/flaky": {"done": True},
         "/runs?page=1": {"items": ["cnn", "gru", "vit"], "next_page": 2},
         "/runs?page=2": {"items": ["mlp", "rnn"], "next_page": None}}

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        status = 200 if self.path in PAGES else 404
        if self.path == "/flaky":                     # 503, then 429, then 200
            status = next(self.server.flaky)
        elif self.path == "/slow":
            time.sleep(0.5)
        body = PAGES[self.path] if status == 200 else {"error": self.responses[status][0]}
        data = json.dumps(body).encode()
        self.send_response_only(status)               # no Date or Server headers
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        if status == 429:
            self.send_header("Retry-After", "1")      # seconds
        self.end_headers()
        self.wfile.write(data)

@contextmanager
def running_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)   # port 0: any free one
    server.flaky = itertools.cycle([503, 429, 200])
    server.handle_error = lambda *args: None    # a client that gave up is normal here
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()
```

The [decorator](../software-design-and-patterns/README.md#6-decorators-template-method-and-singleton) `contextmanager` makes the last function work with `with`. Now make one request, from another file in the same folder:

```python
import requests
from practice_server import running_server

with running_server() as base:
    response = requests.get(f"{base}/runs/2", timeout=5)
    print(response.status_code, response.json())
```

```text
200 {'id': 2, 'model': 'cnn'}
```

**Check yourself:** (1) Which side starts an exchange? (2) Can another computer reach a server that listens only on `127.0.0.1`?

<details><summary>Answers</summary>

(1) The client. (2) No. That address never leaves the machine.

</details>

### 2. HTTP messages and status codes

A **URL** says where to send the request. In `http://127.0.0.1:8000/runs?page=2#top`, `http` is the **scheme** (`https` is the encrypted form), `127.0.0.1` and `8000` pick the machine and the server (the default ports are 80 and 443), `/runs` is the **path** of a thing on that server, and `page=2` is the **query**: optional `name=value` settings, joined by `&`. The client keeps the fragment `top` to itself and never sends it.

The **method** says what you want done. A method is **safe** if it only asks to read. It is **idempotent** if sending the same request several times is meant to have the same effect as sending it once, which decides whether you may resend it after a lost reply.

| Method | Usual meaning | Safe | Idempotent |
|---|---|---|---|
| `GET` | read | yes | yes |
| `POST` | create something, or run an action | no | no |
| `PUT` | replace what is at this URL | no | yes |
| `PATCH` | change part of it | no | no, though a particular patch can be |
| `DELETE` | remove it | no | yes |

These are promises in the [HTTP standard](https://www.rfc-editor.org/rfc/rfc9110.html#section-9.2) that each server must keep in its own code. A message also carries **headers**, which are `Name: value` lines about it (`Content-Type` names the format of the body), and an optional **body** with the data, usually [JSON](../python-beyond-the-basics/README.md#6-files-csv-and-json). Here is the request of section 1 as text, then the response (`requests` adds a few more headers, left out here). The request is a **request line** (method, path, version), headers and an empty line. The response starts with a **status line**, and its body follows the empty line.

```text
GET /runs/2 HTTP/1.1
Host: 127.0.0.1

HTTP/1.1 200 OK
Content-Type: application/json
Content-Length: 25

{"id": 2, "model": "cnn"}
```

The first digit of a status code gives its family: `2xx` worked, `3xx` look elsewhere or use your cached copy, `4xx` the request was at fault, `5xx` the server failed.

| Code | Meaning |
|---|---|
| 200 OK, 201 Created, 204 No Content | worked; something new exists; there is no body |
| 400 Bad Request | the request is malformed |
| 401 Unauthorized, 403 Forbidden | we do not know who you are; we know, and you may not |
| 404 Not Found, 409 Conflict | nothing is there; it clashes with the current state |
| 422 Unprocessable Content | well formed, but the values are not acceptable |
| 429 Too Many Requests | you are being rate limited |
| 500 Internal Server Error, 503 Service Unavailable | the server crashed; it is overloaded or down |

**Check yourself:** (1) A reply to `POST /orders` is lost. Why is resending it risky? (2) Your key is valid but only administrators may delete runs. Which code?

<details><summary>Answers</summary>

(1) The first one may have worked, and `POST` is not idempotent, so you might order twice. (2) 403. A missing or wrong key would be 401.

</details>

### 3. Calling an API with requests

[`requests`](https://requests.readthedocs.io/en/latest/user/quickstart/) builds the message for you. `params=` becomes the query, `json=` becomes a JSON body with the right `Content-Type`, and `response.json()` parses the reply. A **Session** keeps default headers and reuses connections. Always pass `timeout=`, because `requests` otherwise waits for ever. It limits each wait (to connect, or for the next bytes), not the total time. And call `raise_for_status()`, because a 404 or 500 is a normal response that raises nothing by itself.

```python
import requests
from practice_server import running_server

def fetch(session, url, timeout=5, **options):
    try:
        response = session.get(url, timeout=timeout, **options)
        response.raise_for_status()
        return response.json()
    except requests.Timeout:             # keep this above ConnectionError
        return "timed out"
    except requests.ConnectionError:
        return "could not connect"
    except requests.HTTPError as err:
        return f"error {err.response.status_code}: {err.response.json()['error']}"

with running_server() as base, requests.Session() as session:
    print(fetch(session, f"{base}/runs", params={"page": 2}))
    print(fetch(session, f"{base}/runs/99"))
    print(fetch(session, f"{base}/slow", timeout=0.1))
print(fetch(requests.Session(), f"{base}/runs"))     # the server has stopped
```

```text
{'items': ['mlp', 'rnn'], 'next_page': None}
error 404: Not Found
timed out
could not connect
```

Each kind of failure calls for a different action: fix the request (4xx), try later (5xx or a timeout), or check the address (no connection). [HTTPX](https://www.python-httpx.org/) is a similar client that times out after 5 seconds by default.

**Check yourself:** (1) The server answers 500 with an HTML page. What happens if you call `.json()` without `raise_for_status()`? (2) Does `timeout=5` guarantee the call ends within 5 seconds?

<details><summary>Answers</summary>

(1) You get a confusing JSON decoding error instead of "the server failed". (2) No. A server that keeps sending a few bytes every few seconds never triggers it.

</details>

### 4. Retries and pages

Some failures are temporary: a dropped connection, a timeout, 429, 502, 503, 504. A **retry** can fix those. It cannot fix a 401 or a 422, and it is only safe when repeating the request is harmless. A timeout does not tell you whether the server did the work.

Wait longer after each failure (**exponential backoff**, such as 0.2, 0.4, 0.8 seconds) and add a little random time (**jitter**), so that clients that failed together do not all return together. When the server sends a `Retry-After` header, wait as long as it asks.

The library underneath `requests` has a [`Retry`](https://urllib3.readthedocs.io/en/stable/reference/urllib3.util.html#urllib3.util.Retry) class that does this, including dropped connections and timeouts. It sends the first retry at once, and by default it repeats only idempotent methods. Save this as `retry.py`:

```python
import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

def retrying_session(*also_retry):
    retry = Retry(total=3, backoff_factor=0.1, backoff_jitter=0.1,
                  status_forcelist=[429, 502, 503, 504],
                  allowed_methods=Retry.DEFAULT_ALLOWED_METHODS | set(also_retry))
    session = requests.Session()
    for scheme in ("http://", "https://"):
        session.mount(scheme, HTTPAdapter(max_retries=retry))
    return session
```

A long list arrives in **pages**. The practice server returns `next_page` until nothing is left; other APIs return a cursor (an opaque bookmark) or a next-page URL.

```python
from practice_server import running_server
from retry import retrying_session

with running_server() as base, retrying_session() as session:
    reply = session.get(f"{base}/flaky", timeout=5)
    print([past.status for past in reply.raw.retries.history], reply.json())
    page, items = 1, []
    while page is not None:
        data = session.get(f"{base}/runs", params={"page": page}, timeout=5).json()
        items += data["items"]
        page = data["next_page"]
    print(items)
```

```text
[503, 429] {'done': True}
['cnn', 'gru', 'vit', 'mlp', 'rnn']
```

The first line shows the two failures that were retried before the success. When the attempts run out, you get `requests.exceptions.RetryError` or `requests.ConnectionError`, so catch `requests.RequestException` to cover both. A server can ask for a very long `Retry-After`, so decide how long your program may wait.

**Check yourself:** (1) Should you retry a `POST` that charges a card? (2) Why add randomness to the delay?

<details><summary>Answers</summary>

(1) Not blindly. Only if the API can recognise a repeat, for instance by a unique request ID you send with it. (2) Otherwise many clients retry at the same instant and overload the server again.

</details>

### 5. REST and versions

**REST** is a style of API design. In everyday use it means that URLs name **resources** (things, as plural nouns) and the method supplies the verb:

| Request | Meaning |
|---|---|
| `GET /runs?model=cnn` | list runs, filtered |
| `POST /runs` | create a run; answer 201 |
| `GET /runs/7` | read run 7 |
| `DELETE /runs/7` | remove it; answer 204 |

REST as [Roy Fielding defined it](https://ics.uci.edu/~fielding/pubs/dissertation/rest_arch_style.htm) asks for more, such as responses that link to the next possible actions, and many APIs called REST follow only part of it. An endpoint such as `POST /runs/7/cancel` is common and clear. Once others depend on your API, adding an optional field to a response is usually harmless, while renaming or removing one breaks their code. Publish such changes as a new **version**, often a path prefix (`/v1/runs`, then `/v2/runs`), and keep the old one running for a while.

**Check yourself:** (1) Improve `GET /deleteRun?id=7`. (2) Is changing `accuracy` from 0.9 to 90 a safe change?

<details><summary>Answers</summary>

(1) `DELETE /runs/7`. A `GET` must be safe, and crawlers or link previews may follow it. (2) No. The name is unchanged, but every client that reads it is now wrong.

</details>

### 6. A service with FastAPI

[**FastAPI**](https://fastapi.tiangolo.com/) builds APIs from ordinary functions. A decorator ties a function to an endpoint, and type hints say what to read from the request: a name in braces in the path is a **path parameter**, other simple arguments are **query parameters**, and a [**Pydantic**](https://docs.pydantic.dev/latest/concepts/models/) model (a class whose typed fields are checked) describes the body. Unlike plain Python hints, these are enforced. Save this as `runs_api.py`:

```python
"""A small run tracker. Data lives in memory and is lost on restart."""
from typing import Annotated
from fastapi import Depends, FastAPI, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

class Run(BaseModel):
    model_config = ConfigDict(extra="forbid")        # unknown fields are an error
    model: str = Field(min_length=1, max_length=40)
    accuracy: float = Field(ge=0, le=1)

RUNS: dict[str, Run] = {}
app = FastAPI(title="Run tracker")

def get_store() -> dict[str, Run]:
    return RUNS

Store = Annotated[dict[str, Run], Depends(get_store)]

@app.post("/runs", status_code=201)
def create_run(run: Run, store: Store) -> Run:
    if run.model in store:
        raise HTTPException(409, "that model already has a run")
    store[run.model] = run
    return run

@app.get("/runs/{model}")
def read_run(model: str, store: Store) -> Run:
    if model not in store:
        raise HTTPException(404, "no such run")
    return store[model]

@app.get("/runs")
def list_runs(store: Store, limit: Annotated[int, Query(ge=1, le=50)] = 10) -> list[Run]:
    return list(store.values())[:limit]
```

`Depends(get_store)` means "call this and pass in the result": [dependency injection](../software-design-and-patterns/README.md#3-solid-and-dependency-injection) done by the framework. `HTTPException` ends the request with that status. The return hint is the **response model**: fields that are not in it are dropped from the reply.

FastAPI's `TestClient` hands requests straight to `app` in the same process, so you can try it with no server:

```python
from fastapi.testclient import TestClient
from runs_api import app

client = TestClient(app)
print(client.post("/runs", json={"model": "cnn", "accuracy": "0.81"}).json())
bad = client.post("/runs", json={"model": "", "accuracy": 1.7})
for problem in bad.json()["detail"]:
    print(bad.status_code, problem["loc"], problem["msg"])
print(client.get("/runs/gru").status_code, client.get("/runs?limit=abc").status_code)
```

```text
{'model': 'cnn', 'accuracy': 0.81}
422 ['body', 'model'] String should have at least 1 character
422 ['body', 'accuracy'] Input should be less than or equal to 1
404 422
```

You wrote no checking code for the 422 replies. The string `"0.81"` became a number because Pydantic is lenient by default; its [strict mode](https://docs.pydantic.dev/latest/concepts/strict_mode/) refuses that.

To serve it for real, run `fastapi dev runs_api.py` or `uvicorn runs_api:app --reload` in the folder, and stop it with Ctrl+C. **Uvicorn** is the server program that receives connections, and `fastapi dev` runs it for you. Both listen on `127.0.0.1:8000` (add `--port 8001` if that is taken). The page `http://127.0.0.1:8000/docs`, generated from your code, lets you try each endpoint; your browser fetches its scripts from the internet. The production command, `fastapi run`, listens on every network interface by default.

FastAPI runs a plain `def` endpoint in a pool of separate threads, so one slow call does not stop others from being served, while an `async def` endpoint runs on the single loop that handles all requests. Use `async def` only when everything slow inside it is awaited, because a blocking call there stalls every request; [Concurrency in Python](../concurrency-in-python/README.md) explains why.

**Check yourself:** (1) Why does `/runs?limit=abc` give 422 and not 404? (2) What can go wrong if two `POST`s for one model arrive at once?

<details><summary>Answers</summary>

(1) The path exists, but `abc` is not an `int`. (2) Both threads can pass the `if` before either has stored its run. Shared memory needs protection, or a database.

</details>

### 7. Errors, limits and tests

A good error says which field is wrong and why. A bad one repeats private input or leaks file paths and stack traces. FastAPI's default 422 echoes the rejected value. Send it `NaN` ("not a number", which Python's JSON parser accepts) and that echo cannot be written as JSON, so the error reply itself crashes with a 500. Save this as `clear_errors.py`:

```python
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

def invalid_input(request, error):
    problems = [{"field": ".".join(map(str, e["loc"])), "problem": e["msg"]}
                for e in error.errors()]                  # the input is left out
    return JSONResponse({"error": "invalid input", "problems": problems}, 422)

def use_clear_errors(app):
    app.add_exception_handler(RequestValidationError, invalid_input)
```

An unexpected exception becomes a bare `Internal Server Error`, with the traceback kept in the server's log. Also give every list and string a maximum length, and page long results with a largest `limit`. These checks run after the body has arrived, so a real deployment also caps the body size in front of the app.

A test should not depend on what earlier requests left in memory. `app.dependency_overrides` swaps one dependency for another. The script below uses `clear_errors.py` and swaps the real store for one that holds exactly what the test needs:

```python
from fastapi.testclient import TestClient
from clear_errors import use_clear_errors
from runs_api import Run, app, get_store

use_clear_errors(app)                                   # before the first request
fake = {"cnn": Run(model="cnn", accuracy=0.8)}
app.dependency_overrides[get_store] = lambda: fake
client = TestClient(app)
bad = client.post("/runs", content='{"model": "x", "accuracy": NaN}',
                  headers={"Content-Type": "application/json"})
print(bad.status_code, bad.json()["problems"])
print(client.post("/runs", json={"model": "cnn", "accuracy": 0.9}).status_code)
app.dependency_overrides.clear()
```

```text
422 [{'field': 'body.accuracy', 'problem': 'Input should be less than or equal to 1'}]
409
```

In a pytest file, `assert` replaces `print`, and the override belongs in a [fixture](../testing-and-debugging/README.md#5-many-cases-and-shared-setup), so that it is removed even when a test fails. The same trick replaces a clock, a database or a paid service. `TestClient` skips the network, so checking a client's timeouts still takes a real server.

**Check yourself:** (1) Why not return `str(exception)` in a 500 reply? (2) Why is `fake` created outside the `lambda`?

<details><summary>Answers</summary>

(1) The text can contain paths, queries or secrets that help an attacker. (2) A dictionary made inside the `lambda` would be new for every request, so nothing a request stored would survive.

</details>

### 8. Keys, tokens and basic security

**Authentication** asks who is calling (failure: 401). **Authorization** asks what that caller may do (failure: 403). An **API key** is a long secret string that identifies a program. A **token** plays the same role, is often issued at sign-in and expires, and usually travels as `Authorization: Bearer TOKEN`.

- Use [HTTPS](https://developer.mozilla.org/en-US/docs/Glossary/HTTPS) beyond your own machine. It encrypts the traffic and lets the client check the server's identity.
- Send secrets in a header, never in the URL, which gets written into logs and browser history.
- Keep them in **environment variables** (named values the operating system hands to a program), never in code. If one leaks, follow [Git's section on secrets](../git-and-github/README.md#9-secrets-and-big-files).
- Treat all input as untrusted, and limit how often one client may call (answer 429).
- **CORS** is a browser rule about which other websites' scripts may read your replies. It does not stop scripts or `curl`, so it is no substitute for authentication.

Compare secrets with [`secrets.compare_digest`](https://docs.python.org/3/library/secrets.html#secrets.compare_digest), as the mini-project does, because `==` can stop at the first differing character and its timing may leak information. Give it bytes, since with strings it accepts only ASCII. To make a new random key, call `secrets.token_urlsafe(32)`.

**Check yourself:** (1) Why is `?api_key=...` in a URL a bad idea? (2) A signed-in member asks to delete another member's booking. Is that an authentication problem?

<details><summary>Answers</summary>

(1) URLs are recorded in server logs, proxies and history. (2) No, authorization. The server knows who is asking and must still refuse.

</details>

### 9. Mini-project: a prediction service

Serve a model that decides whether a plant needs water. It is hand-written, so you can check it: score = -0.7 + 1.0 × dryness + 0.2 × days since watering, and a positive score means yes. For 20% moisture and 48 hours, dryness is 0.8 and days are 2, so the score is -0.7 + 0.8 + 0.4 = 0.5.

The model should be loaded once, when the server starts, and not again for every request. A **lifespan function** does that. FastAPI runs the part before `yield` at start-up and the part after it (none here) at shutdown, and expects it to be `async def`. FastAPI 0.166 added a shorter form, [lifespan dependencies](https://fastapi.tiangolo.com/advanced/lifespan/), which its documentation now recommends. The form below works on older versions too.

Save this as `plant_service.py`, next to `clear_errors.py`:

```python
"""Serve a tiny hand-written model: does this plant need water?"""
import logging, os, secrets
from contextlib import asynccontextmanager
from typing import Annotated
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field
from clear_errors import use_clear_errors

logging.basicConfig(level=logging.INFO)

def load_model():
    """A real service would read a weights file here."""
    return {"version": "plant-1", "bias": -0.7, "weights": [1.0, 0.2]}

@asynccontextmanager
async def lifespan(app):
    app.state.model = load_model()                   # once, at start-up
    app.state.api_key = os.environ["PLANT_API_KEY"]  # if unset, the server does not start
    yield

def get_model(request: Request) -> dict:
    return request.app.state.model

class Plant(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    soil_moisture: float = Field(ge=0, le=100)          # percent
    hours_since_water: float = Field(ge=0, le=1000)

class Batch(BaseModel):
    plants: list[Plant] = Field(min_length=1, max_length=32)

class Result(BaseModel):
    model_version: str
    scores: list[float]

def features(plant: Plant) -> list[float]:
    """Preprocessing. Training code should import this same function."""
    return [1 - plant.soil_moisture / 100, plant.hours_since_water / 24]

def require_key(request: Request, x_api_key: Annotated[str, Header()] = ""):
    expected = request.app.state.api_key
    if not secrets.compare_digest(x_api_key.encode(), expected.encode()):
        raise HTTPException(401, "missing or wrong key", {"WWW-Authenticate": "APIKey"})

app = FastAPI(title="Plant watering", lifespan=lifespan)
use_clear_errors(app)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict", dependencies=[Depends(require_key)])
def predict(batch: Batch, model: Annotated[dict, Depends(get_model)]) -> Result:
    scores = []
    for plant in batch.plants:
        pairs = zip(model["weights"], features(plant), strict=True)
        scores.append(round(model["bias"] + sum(w * x for w, x in pairs), 3))
    logging.info("predicted n=%d model=%s", len(scores), model["version"])   # no inputs
    return Result(model_version=model["version"], scores=scores)
```

`/health` needs no key, so that monitoring tools can ask whether the service is up. For the client, save this as `plant_client.py`, next to `retry.py`:

```python
import os
from retry import retrying_session

plants = [{"soil_moisture": 20, "hours_since_water": 48},
          {"soil_moisture": 70, "hours_since_water": 12}] * 20
scores = []
with retrying_session("POST") as session:      # this POST only computes: safe to repeat
    session.headers["X-API-Key"] = os.environ["PLANT_API_KEY"]
    for start in range(0, len(plants), 32):              # the service takes at most 32
        body = {"plants": plants[start:start + 32]}
        reply = session.post("http://127.0.0.1:8000/predict", json=body, timeout=(3, 10))
        reply.raise_for_status()
        scores += reply.json()["scores"]
print(len(scores), "scores, starting with", scores[:2])
```

`timeout=(3, 10)` allows 3 seconds to connect and 10 between bytes of the reply. To try it, run `fastapi dev plant_service.py` in one terminal and `python plant_client.py` in another, after setting `PLANT_API_KEY` to the same value in both (`export PLANT_API_KEY=local-practice-key`, or in PowerShell `$env:PLANT_API_KEY = "local-practice-key"`). The client prints:

```text
40 scores, starting with [0.5, -0.3]
```

The server's terminal logs two predictions, of 32 and 8 plants. Finally, save this as `test_plant_service.py`. Running `python -m pytest -q test_plant_service.py` should report one passing test.

```python
from fastapi.testclient import TestClient
from plant_service import app

def test_key_and_batch_limit(monkeypatch):
    monkeypatch.setenv("PLANT_API_KEY", "test-key")  # before start-up, undone afterwards
    plant = {"soil_moisture": 20, "hours_since_water": 48}
    with TestClient(app) as client:                  # "with" runs the start-up step
        for key, count, expected in [("test-key", 1, 200), ("no", 1, 401), ("test-key", 33, 422)]:
            reply = client.post("/predict", json={"plants": [plant] * count},
                                headers={"X-API-Key": key})
            assert reply.status_code == expected
```

**Check yourself:** (1) What happens if `PLANT_API_KEY` is unset? (2) Why can this client retry a `POST`?

<details><summary>Answers</summary>

(1) Start-up fails with a `KeyError`, which is better than a server running with no usable key. (2) A prediction changes nothing on the server, so repeating it has the same effect.

</details>

## Common mistakes

- **No timeout.** One silent server can freeze your program.
- **`if response:` to mean "did I get a reply?"** It is `False` for every 4xx and 5xx.
- **Retrying everything.** A 401 will fail again, and a repeated `POST` may act twice.
- **`TestClient(app)` without `with`** when the app has start-up work.

## Why this matters for AI/ML

Many models reach their users through an endpoint like `/predict`. Load the weights once. Apply the same [preprocessing](../clean-code-and-refactoring/README.md#one-preprocessing-step-two-copies) as in training, or the model gets numbers unlike those it learned from. Return a model version, so that a strange answer can be traced. Accept **batches**: one request with 32 plants avoids 31 round trips, and array code can score them together, since each score is a [dot product](../../math/linear-algebra/vectors-and-matrices/README.md) plus a constant.

A hosted language model is called the same way: a `POST` with JSON and a key in a header. Answers can take many seconds, so set a generous timeout. Expect rate limits (429) and back off. Calls often cost money, so cap retries and count the calls you make. Many such APIs can **stream**, sending the answer in pieces as it is produced. Check that you are allowed to send other people's data before you do. Whichever side you are on, log the endpoint, status, duration, batch size and model version. Leave out keys, names and raw inputs, because logs are copied and kept for a long time.

## Summary

A client sends a method, URL, headers and body, and a server answers with a status code and, usually, JSON. Clients set timeouts, check the status and retry only what is safe to repeat. A FastAPI service turns type hints into validation and documentation, and dependency overrides make it testable. Secrets live in the environment and travel in headers over HTTPS. Next is [Concurrency in Python](../concurrency-in-python/README.md), on doing many such calls at once.

## Further reading

The standards, official documentation and free tutorials are listed in [resources.md](resources.md).

## Practice

- [Notebook](notebook.ipynb): run and change the ideas on this page.

  | Lesson section | Notebook section |
  |---|---|
  | 1 and 2. HTTP | 1. A raw exchange, 2. Queries and bodies, 3. Status families |
  | 3 to 5. Clients | 4. Timeouts, 5. Retries, 6. Paging |
  | 6 to 9. Services | 7. Validation, 8. API keys, 9. Overrides, 10. Batches |

- [Exercises](exercises/problems.md) (with [solutions](exercises/solutions.md)): ten problems, easy to harder.
- [Assignment](assignment.md): build a tool-lending service and its client from a written contract.

---

[← Previous: Databases and SQL](../databases-and-sql/README.md) | [Next: Concurrency in Python →](../concurrency-in-python/README.md)
