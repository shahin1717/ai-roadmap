# Exercises: APIs and Web Services

Ten problems, easy to harder. Write down your answers to the first three before running anything. Worked answers are in [solutions.md](solutions.md). Give each problem a real attempt before you open them.

Problems 4 and 9 use files from the [topic](../README.md), so work in the folder where you saved them.

## Warm up

**1. Take a URL apart.** For `http://127.0.0.1:8000/datasets/42/rows?label=cat&label=dog&limit=20#preview`, give the path, the query and the fragment. Which of these does the server receive? What value or values does `label` have?

**2. Choose the status code.** Pick one code for each situation at a photo-labelling service.

1. A new label is saved.
2. A label is deleted, and there is nothing to send back.
3. The request has no API key.
4. A valid key of an annotator is used on an administrators' endpoint.
5. Image 999 does not exist.
6. The image already has a label from this annotator, and only one is allowed.
7. The body is valid JSON, but `confidence` is 4 when it must be between 0 and 1.
8. One client has sent 500 requests in a minute, above the limit.
9. The server's own code divided by zero.
10. The service is restarting for maintenance.

**3. Safe or idempotent?** Say which of these requests are safe, which are only idempotent and which are neither.

1. `GET /reports/7`
2. `PUT /settings` with a complete new set of settings
3. `PATCH /counters/3` with the body `{"add": 1}`
4. `DELETE /images/9`
5. `POST /emails`
6. `GET /newsletter/send`, on a server where this sends a newsletter

## Core

**4. A fragile client.** This function talks to the practice server. Find at least three problems, then rewrite it so that it returns the model name, `"no such run"` for a 404 and `"server unreachable"` when there is no answer.

```python
import requests

def get_model(base, run_id):
    response = requests.get(f"{base}/runs/{run_id}")
    if response:
        return response.json()["model"]
    return "server unreachable"
```

**5. Read a response.** Answer from the text alone.

```text
HTTP/1.1 429 Too Many Requests
Content-Type: application/json
Retry-After: 30
Content-Length: 29

{"error": "quota used up"}
```

Which family is the status in? Whose fault is it, in HTTP's sense? What should the client do, and when? Would retrying after 1 second help?

**6. May I retry?** Write `should_retry(method, status, has_request_id=False)`. `status` is `None` when no response arrived. Retry only for 429, 502, 503, 504 or no response. Retry only idempotent methods, except that a `POST` with a request ID, which the server uses to recognise repeats, may be retried too.

**7. Waiting times.** Write two functions. `backoff_limits(attempts, base, cap)` returns the largest delay allowed before each retry, doubling from `base` and never above `cap`. `retry_after_seconds(value, now)` turns a `Retry-After` header into seconds to wait. The header may be a number such as `"120"` or a date such as `"Wed, 01 Jul 2026 12:00:30 GMT"`. Return `None` for anything else. [`email.utils.parsedate_to_datetime`](https://docs.python.org/3/library/email.utils.html#email.utils.parsedate_to_datetime) reads such dates.

**8. A sensor reading.** Predict which of the six inputs this model accepts, and what type `temperature` has afterwards. Then run it.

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
```

## Harder

**9. Best run and delete.** Add two endpoints to `runs_api.py`: `GET /runs/best`, which returns the run with the highest accuracy (404 when there are none), and `DELETE /runs/{model}`, which answers 204. First add `best` at the **end** of the file and call it. Explain what happens, then fix it.

**10. A rate limit.** Write a FastAPI app with one endpoint, `GET /ping`, that allows each API key 3 calls in any 60 seconds and then answers 429 with a `Retry-After` header. Take the current time from a dependency, so that a test can move the clock without sleeping. Test that a fourth call is refused, that another key is not affected, and that the first key works again later.
