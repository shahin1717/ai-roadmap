# Solutions: APIs and Web Services

Back to the [problems](problems.md) or the [topic](../README.md).

## 1. Take a URL apart

```python
from urllib.parse import parse_qs, urlsplit

url = urlsplit("http://127.0.0.1:8000/datasets/42/rows?label=cat&label=dog&limit=20#preview")
print(url.path)
print(url.query)
print(url.fragment)
print(parse_qs(url.query))
```

```text
/datasets/42/rows
label=cat&label=dog&limit=20
preview
{'label': ['cat', 'dog'], 'limit': ['20']}
```

The server receives the path and the query. The fragment `preview` stays with the client. `label` appears twice, so it has two values, which is why `parse_qs` puts every value in a list.

## 2. Choose the status code

| Situation | Code |
|---|---|
| 1. label saved | 201 Created |
| 2. label deleted, nothing to send | 204 No Content |
| 3. no API key | 401 Unauthorized |
| 4. annotator on an administrators' endpoint | 403 Forbidden |
| 5. no image 999 | 404 Not Found |
| 6. a second label from the same annotator | 409 Conflict |
| 7. `confidence` of 4 | 422 Unprocessable Content |
| 8. too many requests | 429 Too Many Requests |
| 9. division by zero | 500 Internal Server Error |
| 10. maintenance | 503 Service Unavailable |

Some APIs answer 400 for case 7. Either is defensible if the whole API does the same thing and the body says what was wrong.

## 3. Safe or idempotent?

1. Safe, and therefore idempotent.
2. Idempotent but not safe: it changes the settings, and sending the same complete set again changes nothing more.
3. Neither. Two requests add 2.
4. Idempotent but not safe.
5. Neither. Two requests can send two emails.
6. `GET` is promised to be safe, but this server breaks the promise: each request sends another newsletter, so in practice it is neither. A link preview or a crawler could send it. It should be a `POST`.

## 4. A fragile client

There is no timeout, so a silent server blocks the call for ever. `if response:` is false for every 4xx and 5xx, so a 404 and a crashed server are both reported as "unreachable". A refused connection raises `ConnectionError`, which nothing catches. Save the fix next to `practice_server.py` and run it:

```python
import requests
from practice_server import running_server

def get_model(base, run_id):
    try:
        response = requests.get(f"{base}/runs/{run_id}", timeout=5)
    except (requests.ConnectionError, requests.Timeout):
        return "server unreachable"
    if response.status_code == 404:
        return "no such run"
    response.raise_for_status()
    return response.json()["model"]

with running_server() as base:
    print(get_model(base, 2))
    print(get_model(base, 99))
print(get_model(base, 2))
```

```text
cnn
no such run
server unreachable
```

The last call is made after the server has stopped. Other error codes raise `HTTPError`, which is better than inventing an answer for them.

## 5. Read a response

The status is in the `4xx` family, so in HTTP's sense the request is at fault: this client has sent too much. It should wait the 30 seconds given in `Retry-After` and then send the request again, if repeating it is safe. After 1 second the server would most likely refuse again, and some services count refused calls against your limit.

## 6. May I retry?

```python
IDEMPOTENT = {"GET", "HEAD", "PUT", "DELETE", "OPTIONS", "TRACE"}
PASSING = {429, 502, 503, 504, None}

def should_retry(method, status, has_request_id=False):
    repeatable = method in IDEMPOTENT or (method == "POST" and has_request_id)
    return repeatable and status in PASSING

print(should_retry("GET", 503), should_retry("GET", 404))
print(should_retry("POST", None), should_retry("POST", None, has_request_id=True))
print(should_retry("PATCH", 503), should_retry("DELETE", 429))
```

```text
True False
False True
False True
```

A request ID only helps if the server really checks it and ignores a second request with the same one.

## 7. Waiting times

```python
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

def backoff_limits(attempts, base=0.5, cap=8.0):
    return [min(cap, base * 2 ** n) for n in range(attempts - 1)]

def retry_after_seconds(value, now):
    if value.isdigit():
        return int(value)
    try:
        when = parsedate_to_datetime(value)
    except ValueError:
        return None
    return max(0.0, (when - now).total_seconds())

now = datetime(2026, 7, 1, 12, 0, 0, tzinfo=timezone.utc)
print(backoff_limits(7))
for value in ["120", "Wed, 01 Jul 2026 12:00:30 GMT", "Wed, 01 Jul 2026 11:00:00 GMT", "soon"]:
    print(repr(value), retry_after_seconds(value, now))
```

```text
[0.5, 1.0, 2.0, 4.0, 8.0, 8.0]
'120' 120
'Wed, 01 Jul 2026 12:00:30 GMT' 30.0
'Wed, 01 Jul 2026 11:00:00 GMT' 0.0
'soon' None
```

Seven attempts need six waits. A date in the past means "now", so the result is never negative. Passing `now` in as an argument lets you test the function with a fixed time. In use, you would pass `datetime.now(timezone.utc)` and pick a random delay between zero and each limit.

## 8. A sensor reading

```python
from pydantic import BaseModel, ConfigDict, Field, ValidationError

class Reading(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    sensor: str = Field(min_length=1)
    temperature: float = Field(ge=-50, le=60)

inputs = [
    {"sensor": "a", "temperature": 21},
    {"sensor": "a", "temperature": "21.5"},
    {"sensor": "a", "temperature": "warm"},
    {"sensor": "a", "temperature": float("nan")},
    {"sensor": "a", "temperature": 21, "unit": "C"},
    {"sensor": 7, "temperature": 21},
]
for number, data in enumerate(inputs, 1):
    try:
        reading = Reading.model_validate(data)
        print(number, "ok", repr(reading.temperature))
    except ValidationError as error:
        first = error.errors()[0]
        print(number, "rejected:", first["loc"][0], "|", first["msg"])
```

```text
1 ok 21.0
2 ok 21.5
3 rejected: temperature | Input should be a valid number, unable to parse string as a number
4 rejected: temperature | Input should be a finite number
5 rejected: unit | Extra inputs are not permitted
6 rejected: sensor | Input should be a valid string
```

The integer and the numeric string both become floats. The number 7 is not turned into the string `"7"`: lenient conversion covers some type pairs and not others. Without `allow_inf_nan=False`, input 4 would still fail here, because `nan` is not `>= -50`, but a field with no bounds would accept it.

## 9. Best run and delete

Added at the end of `runs_api.py`, the new route is never reached:

```python
from fastapi.testclient import TestClient
from runs_api import Run, Store, app

@app.get("/runs/best")                       # added after /runs/{model}
def best(store: Store) -> Run:
    return max(store.values(), key=lambda run: run.accuracy)

client = TestClient(app)
client.post("/runs", json={"model": "cnn", "accuracy": 0.8})
reply = client.get("/runs/best")
print(reply.status_code, reply.json())
```

```text
404 {'detail': 'no such run'}
```

Routes are tried in the order they were added, and `/runs/{model}` matches `/runs/best` with `model` equal to `"best"`. Declare the fixed path first: in `runs_api.py`, put this above `read_run`.

```python
@app.get("/runs/best")
def best(store: Store) -> Run:
    if not store:
        raise HTTPException(404, "no runs yet")
    return max(store.values(), key=lambda run: run.accuracy)
```

The delete endpoint can go anywhere, since its method differs from the others:

```python
@app.delete("/runs/{model}", status_code=204)
def delete_run(model: str, store: Store) -> None:
    if model not in store:
        raise HTTPException(404, "no such run")
    del store[model]
```

With both added, run this:

```python
from fastapi.testclient import TestClient
from runs_api import app

client = TestClient(app)
print(client.get("/runs/best").status_code)
for name, accuracy in [("cnn", 0.8), ("vit", 0.9)]:
    client.post("/runs", json={"model": name, "accuracy": accuracy})
print(client.get("/runs/best").json())
print(client.delete("/runs/vit").status_code, client.delete("/runs/vit").status_code)
print(client.get("/runs/best").json()["model"])
```

```text
404
{'model': 'vit', 'accuracy': 0.9}
204 404
cnn
```

A model called `best` could now be created but never read back, so a real API would reserve that name or use a different path such as `/best-run`.

## 10. A rate limit

Save this as `ping_api.py`:

```python
import math
import time
from collections import defaultdict
from typing import Annotated
from fastapi import Depends, FastAPI, Header, HTTPException

LIMIT, WINDOW = 3, 60.0
calls: defaultdict[str, list[float]] = defaultdict(list)

def get_now() -> float:
    return time.monotonic()

def rate_limit(x_api_key: Annotated[str, Header()], now: Annotated[float, Depends(get_now)]):
    recent = [t for t in calls[x_api_key] if now - t < WINDOW]
    calls[x_api_key] = recent
    if len(recent) >= LIMIT:
        wait = math.ceil(recent[0] + WINDOW - now)
        raise HTTPException(429, "too many requests", {"Retry-After": str(wait)})
    recent.append(now)

app = FastAPI()

@app.get("/ping", dependencies=[Depends(rate_limit)])
def ping():
    return {"pong": True}
```

Then run the test:

```python
from fastapi.testclient import TestClient
from ping_api import app, get_now

clock = [1000.0]
app.dependency_overrides[get_now] = lambda: clock[0]
client = TestClient(app)

def ping(key):
    return client.get("/ping", headers={"X-API-Key": key})

print([ping("ann").status_code for _ in range(3)])
clock[0] += 15
refused = ping("ann")
print(refused.status_code, refused.headers["Retry-After"], ping("bo").status_code)
clock[0] += 45
print(ping("ann").status_code)
app.dependency_overrides.clear()
```

```text
[200, 200, 200]
429 45 200
200
```

The refused call is not recorded, so asking repeatedly does not push the window further away. `time.monotonic` never jumps backwards when the computer's clock is changed, which makes it the right clock for measuring intervals. The dictionary lives in one process and has no lock. A real service would keep the counts in a shared store, would check the key before counting it, and might do all of this in a gateway in front of the application.
