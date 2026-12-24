# Assignment: A Tool Library Service

A neighbourhood shed lends out drills, saws and rakes, and the list of who has what lives on a sheet of paper. You will build the service that replaces the sheet, from a written contract, together with a client for it and your own tests. A script checks your work against the contract. Plan on three to four hours. Back to the [topic](README.md).

You need FastAPI, `requests` and pytest, installed as in the [topic's prerequisites](README.md#prerequisites).

## The data

The data are invented. Save this as `make_tools.py` in an empty folder and run `python make_tools.py`, which writes `tools.json`.

```python
"""Write an invented stock list for a neighbourhood tool library."""
import json
import random
from collections import Counter

KINDS = {"garden": ["rake", "shears", "trowel"],
         "hand": ["chisel", "hammer", "plane", "saw"],
         "power": ["drill", "jigsaw", "sander"]}


def make_tools(path="tools.json", count=23, seed=5):
    rng = random.Random(seed)
    tools = []
    for number in range(1, count + 1):
        category = rng.choice(sorted(KINDS))
        name = f"{rng.choice(KINDS[category])}-{number:02d}"
        tools.append({"id": number, "name": name, "category": category})
    with open(path, "w", encoding="utf-8") as f:
        json.dump(tools, f, indent=1)
    return tools


if __name__ == "__main__":
    tools = make_tools()
    print(len(tools), "tools:", dict(sorted(Counter(t["category"] for t in tools).items())))
```

```text
23 tools: {'garden': 11, 'hand': 6, 'power': 6}
```

## What to build

| File | Contains |
|---|---|
| `library_service.py` | a FastAPI object named `app` |
| `library_client.py` | `fetch_all_tools(base_url, api_key, timeout=5.0)` |
| `test_library_service.py` | your tests, using `TestClient` |

## The contract

### Settings and state

The service reads three environment variables when it starts:

- `LIBRARY_DATA`: the path of the tools file (default `tools.json`);
- `LIBRARY_STAFF_KEY`: the key of the person who runs the shed;
- `LIBRARY_MEMBER_KEYS`: a JSON object from member name to key, such as `{"ana": "k1", "bo": "k2"}`.

Loans and added tools live in memory. Create that state when the application starts, so that each start begins fresh. Never write a key into the code.

### Endpoints

Every request except `/health` sends a key in the `X-API-Key` header.

| Request | Who may | Success | Errors |
|---|---|---|---|
| `GET /health` | anyone | 200 | none |
| `GET /tools` | members, staff | 200, a page | 401, 422 |
| `GET /tools/ID` | members, staff | 200, a tool | 401, 404 |
| `POST /tools` | staff | 201, a tool | 401, 403, 409, 422 |
| `POST /loans` | members | 201, a loan | 401, 403, 404, 409, 422 |
| `DELETE /loans/ID` | the borrower, staff | 204 | 401, 403, 404 |

### Bodies

| Name | Fields |
|---|---|
| health | `status`, always `"ok"` |
| tool | `id`, `name`, `category`, `available` |
| page | `items` (tools), `total` (matching tools), `next_offset` (a number, or `null` on the last page) |
| new tool | `name` and `category` |
| new loan | `tool_id` and `days` |
| loan | `loan_id`, `tool_id`, `member`, `due` (today plus `days`, as `YYYY-MM-DD`) |

### Rules and limits

- `GET /tools` takes `offset` (0 or more, default 0), `limit` (1 to 20, default 10) and an optional `available` (`true` or `false`).
- `category` is `garden`, `hand` or `power`. `name` has 3 to 40 characters and is not already used (409).
- `days` is a whole number from 1 to 14.
- A tool that is on loan cannot be borrowed, and a member holds at most 2 loans (409 for both).
- The member's name comes from the key. A body that contains any other field, such as `member`, is refused (422).
- Error replies are JSON with a `detail` field. A 422 names the fields at fault and does not repeat the submitted values.

## The client

`fetch_all_tools` returns every tool as one list, following `next_offset` without assuming the page size. It sends the key in the header and uses `timeout` for every request. It retries 429, 502, 503 and 504, at most 3 extra times for each request, and waits as the server asks. It does not retry a 401. Every final failure raises an exception that is a subclass of `requests.RequestException`.

## Your tests

Write at least eight tests. Include a successful loan and return, one test each for 401, 403, 409 and 422, and one for paging. Take today's date from a dependency (call it `get_today`) and override it, so that a test can state the exact due date. Each test should start with fresh state: create the `TestClient` inside a fixture, with `with`.

## Check your work

Save this as `check_contract.py` next to your files and run `python check_contract.py`. It starts your app on a free port for each group of checks, and tests your client against a small fake server. It takes a few seconds.

```python
"""Check library_service.py and library_client.py against the contract."""
import json
import logging
import os
import socket
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from datetime import date, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import requests
import uvicorn

from make_tools import make_tools

STAFF, ANA, BO = "staff-check-key", "ana-check-key", "bo-check-key"
failures = []


def check(label, passed):
    print("PASS" if passed else "FAIL", label)
    if not passed:
        failures.append(label)


@contextmanager
def running_service():
    """Start a fresh copy of the learner's app on a free port, then stop it."""
    from library_service import app

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(app, log_level="critical"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 10
        while not server.started:
            if not thread.is_alive() or time.monotonic() > deadline:
                raise RuntimeError("the service did not start")
            time.sleep(0.02)
        yield f"http://127.0.0.1:{sock.getsockname()[1]}"
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        sock.close()


def call(base, method, path, key=None, **options):
    headers = {"X-API-Key": key} if key else {}
    headers.update(options.pop("headers", {}))
    return requests.request(method, base + path, headers=headers, timeout=5, **options)


def check_reading():
    with running_service() as base:
        r = call(base, "GET", "/health")
        check("health needs no key", r.status_code == 200 and r.json() == {"status": "ok"})
        check("no key gives 401", call(base, "GET", "/tools").status_code == 401)
        check("wrong key gives 401", call(base, "GET", "/tools", "guess").status_code == 401)
        page = call(base, "GET", "/tools?limit=5", ANA).json()
        check("first page", len(page["items"]) == 5 and page["total"] == 23
              and page["next_offset"] == 5)
        last = call(base, "GET", "/tools?limit=5&offset=20", STAFF).json()
        check("last page", len(last["items"]) == 3 and last["next_offset"] is None)
        for query in ("limit=0", "limit=21", "offset=-1", "limit=many"):
            status = call(base, "GET", f"/tools?{query}", ANA).status_code
            check(f"{query} gives 422", status == 422)
        tool = call(base, "GET", "/tools/1", ANA).json()
        check("one tool has the four fields",
              set(tool) == {"id", "name", "category", "available"} and tool["available"])
        check("unknown tool gives 404", call(base, "GET", "/tools/999", ANA).status_code == 404)


def check_adding_tools():
    with running_service() as base:
        new = {"name": "ladder-99", "category": "hand"}

        def add(key, body):
            return call(base, "POST", "/tools", key, json=body)

        check("a member may not add tools", add(ANA, new).status_code == 403)
        check("adding needs a key", add(None, new).status_code == 401)
        r = add(STAFF, new)
        check("staff add a tool", r.status_code == 201 and r.json()["id"] == 24
              and r.json()["available"] is True)
        check("a name is used once", add(STAFF, new).status_code == 409)
        for label, body in [("unknown category", {"name": "kite-1", "category": "toys"}),
                            ("short name", {"name": "ax", "category": "hand"}),
                            ("long name", {"name": "a" * 41, "category": "hand"}),
                            ("extra field", new | {"name": "saw-x", "id": 1})]:
            check(f"{label} gives 422", add(STAFF, body).status_code == 422)


def check_loans():
    with running_service() as base:
        def borrow(key, tool_id, days=7, **extra):
            body = {"tool_id": tool_id, "days": days} | extra
            return call(base, "POST", "/loans", key, json=body)

        def give_back(key, loan_id):
            return call(base, "DELETE", f"/loans/{loan_id}", key).status_code

        before = date.today()
        r = borrow(ANA, 1, days=3)
        loan = r.json()
        check("a member borrows", r.status_code == 201 and loan["member"] == "ana"
              and loan["tool_id"] == 1)
        due = {str(day + timedelta(days=3)) for day in (before, date.today())}
        check("due date is today plus the days", loan["due"] in due)
        check("tool is now unavailable",
              call(base, "GET", "/tools/1", BO).json()["available"] is False)
        out = call(base, "GET", "/tools?available=false", BO).json()
        check("filter by availability", out["total"] == 1 and out["items"][0]["id"] == 1)
        check("a tool on loan gives 409", borrow(BO, 1).status_code == 409)
        second = borrow(ANA, 2)
        check("a second loan is allowed", second.status_code == 201)
        check("a third loan gives 409", borrow(ANA, 3).status_code == 409)
        check("unknown tool gives 404", borrow(BO, 999).status_code == 404)
        check("staff do not borrow", borrow(STAFF, 4).status_code == 403)
        check("borrowing needs a key", borrow(None, 4).status_code == 401)
        check("0 days gives 422", borrow(BO, 4, days=0).status_code == 422)
        check("15 days gives 422", borrow(BO, 4, days=15).status_code == 422)
        check("naming the member gives 422", borrow(BO, 4, member="ana").status_code == 422)
        r = borrow(BO, "private-text-123")
        check("a 422 does not repeat the input",
              r.status_code == 422 and "private-text-123" not in r.text)
        r = call(base, "POST", "/loans", BO, data='{"tool_id": NaN, "days": 1}',
                 headers={"Content-Type": "application/json"})
        check("NaN gives 422, not 500", r.status_code == 422)
        first_id = loan["loan_id"]
        check("another member may not return it", give_back(BO, first_id) == 403)
        check("the borrower returns it", give_back(ANA, first_id) == 204)
        check("returning twice gives 404", give_back(ANA, first_id) == 404)
        check("tool is available again",
              call(base, "GET", "/tools/1", BO).json()["available"] is True)
        check("staff may return any loan", give_back(STAFF, second.json()["loan_id"]) == 204)


@contextmanager
def stub_server(behaviour):
    """A fake service for testing the client. behaviour is ok, broken, denied or slow."""
    seen = []

    class Stub(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append(self.path)
            offset = int(parse_qs(urlsplit(self.path).query).get("offset", ["0"])[0])
            status = {"broken": 503, "denied": 401}.get(behaviour, 200)
            if behaviour == "ok" and seen.count(self.path) == 1:
                status = 503                      # every page fails once
            if behaviour == "slow":
                time.sleep(1)
            body = {"detail": "stub"}
            if status == 200:                     # two tools per page, whatever is asked
                tools = [{"id": 1}, {"id": 2}, {"id": 3}]
                body = {"items": tools[offset:offset + 2], "total": 3,
                        "next_offset": 2 if offset == 0 else None}
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            if status == 503:
                self.send_header("Retry-After", "0")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
    server.handle_error = lambda *args: None
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", seen
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def check_client():
    from library_client import fetch_all_tools

    with stub_server("ok") as (base, seen):
        ids = [tool["id"] for tool in fetch_all_tools(base, ANA)]
        check("client retries a 503 and follows next_offset", ids == [1, 2, 3])
    for behaviour, label, most in [("denied", "client does not retry a 401", 1),
                                   ("broken", "client gives up on repeated 503s", 4),
                                   ("slow", "client times out on a slow server", 4)]:
        with stub_server(behaviour) as (base, seen):
            started = time.monotonic()
            try:
                fetch_all_tools(base, ANA, timeout=0.2)
                raised = False
            except requests.RequestException:
                raised = True
            quick = time.monotonic() - started < 10
            check(label, raised and quick and 1 <= len(seen) <= most)


def main():
    sys.path.insert(0, str(Path.cwd()))
    logging.getLogger("urllib3").setLevel(logging.ERROR)     # hide retry warnings
    with tempfile.TemporaryDirectory() as folder:
        data = Path(folder) / "tools.json"
        make_tools(data)
        os.environ["LIBRARY_DATA"] = str(data)
        os.environ["LIBRARY_STAFF_KEY"] = STAFF
        os.environ["LIBRARY_MEMBER_KEYS"] = json.dumps({"ana": ANA, "bo": BO})
        for group in (check_reading, check_adding_tools, check_loans, check_client):
            try:
                group()
            except Exception as err:
                check(f"{group.__name__} stopped: {type(err).__name__}: {err}", False)
    print(f"{len(failures)} failed" if failures else "all checks passed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
```

A finished solution ends with `all checks passed`. Read a failing label as a sentence of the contract that does not hold yet. The script does not run your tests, so also run `python -m pytest -q`.

## Hints, in order

1. Start with `/health` and `GET /tools`, and run the checker early. Failures for the parts you have not written are expected.
2. Put the tools, the loans and the keys in one object, built in a [lifespan function](README.md#9-mini-project-a-prediction-service).
3. Write one dependency that turns a key into "who is asking", then small ones on top of it for "staff only" and "members only".
4. Compare keys with `secrets.compare_digest`.
5. The custom error handler from [section 7](README.md#7-errors-limits-and-tests) covers the two rules about 422.
6. Two requests can arrive at the same moment. A `threading.Lock` around "check, then store" stops two people from borrowing one drill. The checker does not test this; [Concurrency in Python](../concurrency-in-python/README.md) explains locks.

## To think about

Write a few sentences on each. What happens to the loans when the service restarts, and what would you add? Which of your endpoints could a client safely retry after a timeout? A member's key has leaked: what can the finder do, and how would you cut that off?

## Stretch

Add `POST /loans/ID/extend`, which moves the due date by up to 7 days, once per loan. Decide which status codes it needs, add them to the contract table, and test them.
