# Resources: APIs and Web Services

Titles, authors, chapter pointers, and free links only.

## Read

| Source | Where to look | Covers |
|---|---|---|
| MDN Web Docs (Mozilla and contributors), [Overview of HTTP](https://developer.mozilla.org/en-US/docs/Web/HTTP/Guides/Overview) | Start here | Clients, servers and what HTTP does |
| MDN, [What is a URL?](https://developer.mozilla.org/en-US/docs/Learn_web_development/Howto/Web_mechanics/What_is_a_URL) | Basics: anatomy of a URL | The parts of an address |
| MDN, [HTTP messages](https://developer.mozilla.org/en-US/docs/Web/HTTP/Guides/Messages) | All of it | Requests and responses line by line |
| Kenneth Reitz and contributors, [Requests quickstart](https://requests.readthedocs.io/en/latest/user/quickstart/) | Up to "Errors and Exceptions" | Parameters, JSON, status codes, timeouts |
| Requests, [Advanced usage](https://requests.readthedocs.io/en/latest/user/advanced/) | "Session Objects" and "Timeouts" | Reusing connections, connect and read timeouts |
| Sebastián Ramírez and contributors, [FastAPI tutorial](https://fastapi.tiangolo.com/tutorial/) | From the first steps to testing | Parameters, models, errors, dependencies |
| Al Sweigart, [Automate the Boring Stuff with Python](https://automatetheboringstuff.com/3e/chapter13.html), 3rd edition | Chapter 13, the parts on `requests` and on APIs | Downloading data from the web |

## Look up

- [HTTP status codes](https://developer.mozilla.org/en-US/docs/Web/HTTP/Reference/Status) and [methods](https://developer.mozilla.org/en-US/docs/Web/HTTP/Reference/Methods) on MDN.
- R. Fielding, M. Nottingham and J. Reschke, [RFC 9110: HTTP Semantics](https://www.rfc-editor.org/rfc/rfc9110.html): section 9 for methods (9.2 for safe and idempotent), section 15 for status codes, section 10.2.3 for `Retry-After`.
- [RFC 6585](https://www.rfc-editor.org/rfc/rfc6585.html), section 4, defines 429. [RFC 5789](https://www.rfc-editor.org/rfc/rfc5789.html) defines `PATCH`.
- [`urllib3.util.Retry`](https://urllib3.readthedocs.io/en/stable/reference/urllib3.util.html#urllib3.util.Retry), the retry rules that `requests` can use.
- Pydantic documentation on [models](https://docs.pydantic.dev/latest/concepts/models/), [fields](https://docs.pydantic.dev/latest/concepts/fields/) and [strict mode](https://docs.pydantic.dev/latest/concepts/strict_mode/).
- FastAPI on [start-up and shutdown](https://fastapi.tiangolo.com/advanced/lifespan/), [testing](https://fastapi.tiangolo.com/tutorial/testing/), [overriding dependencies](https://fastapi.tiangolo.com/advanced/testing-dependencies/) and the [command line tool](https://fastapi.tiangolo.com/fastapi-cli/).
- Python documentation for [`urllib.parse`](https://docs.python.org/3/library/urllib.parse.html), [`secrets`](https://docs.python.org/3/library/secrets.html) and [`http.server`](https://docs.python.org/3/library/http.server.html).

## Try

- Open your browser's developer tools, choose the network tab and load any page. Read the method, status and headers of a few requests.
- Run your own service and use its `/docs` page to send inputs you expect it to refuse.

## Going further

- Roy Fielding, [Architectural Styles and the Design of Network-based Software Architectures](https://ics.uci.edu/~fielding/pubs/dissertation/rest_arch_style.htm) (doctoral dissertation), chapter 5: where the word REST comes from.
- Marc Brooker, [Exponential Backoff and Jitter](https://aws.amazon.com/blogs/architecture/exponential-backoff-and-jitter/): a simulation of why random delays help.
- Mike Ulrich, [Addressing Cascading Failures](https://sre.google/sre-book/addressing-cascading-failures/), chapter 22 of Google's *Site Reliability Engineering*: the "Retries" section shows how retries can make an overload worse.
- OWASP, [API Security Top 10](https://owasp.org/API-Security/editions/2023/en/0x11-t10/) (2023 edition) and the [REST security cheat sheet](https://cheatsheetseries.owasp.org/cheatsheets/REST_Security_Cheat_Sheet.html): the common ways APIs are attacked.
- [HTTPX](https://www.python-httpx.org/): another Python HTTP client, which also has an asynchronous interface.

## Where this topic is used later

- [Concurrency in Python](../concurrency-in-python/README.md): making many API calls at once and writing `async` endpoints.
- [Docker, Deployment, and CI/CD](../docker-deployment-and-ci-cd/README.md): running your service on another machine, behind HTTPS.
- [Databases and SQL](../databases-and-sql/README.md): storing what a service receives.
- [MLOps](../../deep-learning/mlops/README.md): watching a served model after release.
