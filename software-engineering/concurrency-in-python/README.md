# Concurrency in Python

**Course:** [Software Engineering](../README.md) · **Hands-on:** [notebook.ipynb](notebook.ipynb) · **Practice:** [exercises](exercises/problems.md), [assignment](assignment.md)

A script that downloads 500 files one by one spends almost all its time doing nothing, and a script that crunches numbers on one core leaves the other cores idle. Both can often be made several times faster, but by different tools, and each tool brings new kinds of bugs. This topic shows how to tell which problem you have, how to use threads, processes and `asyncio`, and how to keep the results correct.

## Learning goals

By the end of this topic you can:

- tell whether a slow program is waiting or computing, and choose sequential code, threads, `asyncio` or processes;
- start threads, collect their results and errors, and say what the GIL does and does not protect;
- find and fix a race condition and a deadlock;
- run tasks on a pool of threads or processes and handle the ones that fail;
- write `asyncio` code with a concurrency limit and timeouts.

## Prerequisites

- [Python Basics](../../getting-started/python-basics/README.md), especially [functions](../../getting-started/python-basics/README.md#5-functions).
- [Exceptions](../python-beyond-the-basics/README.md#7-exceptions) and [modules and `__name__`](../python-beyond-the-basics/README.md#8-modules-packages-and-scripts).
- Python 3.10 or newer. Part of section 8 needs 3.11.

## Outline

[Waiting or computing](#1-waiting-or-computing), [threads and the GIL](#2-threads-and-the-gil), [races and deadlock](#3-races-locks-and-deadlock), [queues](#4-passing-messages-with-queues), [thread pools](#5-pools-of-threads), [processes](#6-processes), [asyncio](#7-asyncio), [choosing](#8-choosing-and-staying-safe), then a [mini-project](#9-mini-project-fetch-then-compute).

> [!NOTE]
> **Concept ownership.** This topic teaches threads, processes, the GIL, locks, race conditions, deadlock, queues, executors and `asyncio` in full. Later topics recap them and link back (see the [ownership map](../../docs/design-notes.md)).

| Left for later | Where |
|---|---|
| Running several containers to share the load | [Docker, Deployment and CI/CD](../docker-deployment-and-ci-cd/README.md) |
| Real HTTP requests and web servers | [APIs and Web Services](../apis-and-web-services/README.md) |
| Database transactions | [Databases and SQL](../databases-and-sql/README.md) |
| Training on several GPUs | [MLOps](../../deep-learning/mlops/README.md) |

## Key intuition

| Word | Meaning |
|---|---|
| concurrency | several jobs are in progress over the same stretch of time |
| parallelism | several jobs are running at the same instant, on different cores |
| process | a running program with its own memory |
| thread | one line of execution inside a process; its threads share memory |
| coroutine | a function that can pause at marked points and resume later |
| lock | a token that only one thread can hold at a time |

Picture doing laundry. You start the washing machine and hang up the previous load while it runs, so two loads are in progress although you have one pair of hands: that is concurrency. When a flatmate folds one pile while you fold another, that is parallelism.

The blocks on this page are complete programs. Save one to a `.py` file and run it from a terminal. Times were measured on one computer and are rounded, so yours will differ.

### 1. Waiting or computing

A program is **I/O-bound** (I/O means input and output) when it spends most of its time waiting for a disk, a network or another program. It is **CPU-bound** when the processor is busy computing the whole time. In the laundry, the washing cycle is waiting and folding is computing.

To find out which you have, time the same code with two clocks. `time.perf_counter` measures elapsed time. `time.process_time` counts only the time the processor spent working for your process, so sleeping and waiting do not add to it.

```python
import time

def waiting():
    time.sleep(0.5)                  # stands for a slow disk or server

def computing():
    sum(i * i for i in range(5_000_000))

for job in (waiting, computing):
    wall, cpu = time.perf_counter(), time.process_time()
    job()
    print(f"{job.__name__:9} elapsed {time.perf_counter() - wall:.1f} s, "
          f"CPU {time.process_time() - cpu:.1f} s")
```

```text
waiting   elapsed 0.5 s, CPU 0.0 s
computing elapsed 0.3 s, CPU 0.3 s
```

CPU time near zero means waiting. CPU time close to the elapsed time means computing on one core, and CPU time above it means several cores were busy at once. `process_time` does not include the work of child processes.

![Three timelines of two tasks: one after another, waits overlapping on one core, and computing overlapping on two cores](assets/timeline.png)

*On one core only the waiting can overlap. Overlapping the computing takes a second core.*

| Your program (check from the top down) | Try | Why |
|---|---|---|
| is fast enough already | ordinary sequential code | simplest to write, test and debug |
| waits, using ordinary blocking functions | threads | other threads run while one waits |
| waits on very many things, with `async` libraries | `asyncio` | thousands of cheap tasks in one thread |
| computes in pure Python | processes | each one can use its own core |
| computes inside NumPy or a similar library | measure first | the library may already use several cores |

**Check yourself:** (1) A script takes 40 s elapsed and 2 s of CPU time. Which kind is it? (2) Is a single cook who minds two pots showing concurrency or parallelism?

<details><summary>Answers</summary>

(1) I/O-bound: it waited for about 38 s. (2) Concurrency. Both dishes are in progress, and one person does one action at a time.

</details>

### 2. Threads and the GIL

A `Thread` runs a function alongside the code that started it. `start()` begins it, and `join()` waits until it has finished. All threads of a process share its memory, so they can all read and change the same list or dictionary.

```python
import threading
import time

def download():
    time.sleep(0.2)                  # pretend to download

def crunch():
    total = 0
    for i in range(3_000_000):
        total += i * i

for job in (download, crunch):
    start = time.perf_counter()
    for _ in range(4):
        job()
    middle = time.perf_counter()
    threads = [threading.Thread(target=job) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f"{job.__name__:8} one by one {middle - start:.1f} s, "
          f"4 threads {time.perf_counter() - middle:.1f} s")
```

```text
download one by one 0.8 s, 4 threads 0.2 s
crunch   one by one 0.5 s, 4 threads 0.5 s
```

Threads shortened the waiting and did nothing for the computing. The reason is in CPython, the standard Python interpreter, which turns your code into small instructions called **bytecode**. In its standard build a **global interpreter lock** (GIL) lets **only one thread run Python bytecode at a time**.

A thread releases the GIL while it waits for I/O (including `time.sleep`), so waits overlap. Some compiled extension code, such as many NumPy operations, releases it while working. The GIL protects the interpreter's own data and does **not** make your code thread-safe.

There are also **free-threaded** builds of CPython, which run without the GIL. They were experimental in Python 3.13 and are officially supported but still optional from 3.14. You have to choose that build when installing, and some extension packages switch the GIL back on. On such a build of Python 3.14, the four threads of `crunch` above took 0.2 s. Code that is correct with threads needs the same locks in both.

An exception inside a thread does **not** reach the code that calls `join()`: Python prints a traceback, `join()` returns normally and the program goes on. A [pool](#5-pools-of-threads) hands errors back to you. A **daemon** thread (`daemon=True`) is stopped abruptly when the program exits, so give it only work that can safely be lost.

**Check yourself:** (1) Why can four threads finish four downloads sooner despite the GIL? (2) `join(timeout=2)` returns. How do you know whether the thread finished?

<details><summary>Answers</summary>

(1) A sleeping or waiting thread does not hold the GIL. (2) Ask `t.is_alive()`. `join` returns `None` either way.

</details>

### 3. Races, locks and deadlock

A **race condition** is a bug whose outcome depends on which thread gets there first. The classic case is **read, change, write** on shared data. Two threads read the same old value, and the second write erases the first. The short sleep below widens the gap between reading and writing so that the bug shows nearly every time.

A **lock** closes the gap. `with lock:` waits until the lock is free, holds it for the block and releases it at the end, even after an error.

```python
import threading
import time

processed = 0
lock = threading.Lock()

def count_file():
    global processed
    current = processed              # read
    time.sleep(0.01)                 # widens the gap on purpose
    processed = current + 1          # write

def count_file_safely():
    with lock:                       # one thread at a time in here
        count_file()

for worker in (count_file, count_file_safely):
    processed = 0
    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f"{worker.__name__}: {processed} of 4")
```

```text
count_file: 1 of 4
count_file_safely: 4 of 4
```

A bare `processed += 1` is also read, add, write. Nothing guarantees that it is safe. In one test, four threads that each did it 500,000 times got the full total on the standard builds of Python 3.11 to 3.14, and less than half of it on a free-threaded 3.14 build. Lock every change to shared data, and keep the locked block short, since threads queue for it.

Two locks bring a new failure. If thread A holds the first and wants the second while thread B holds the second and wants the first, both wait forever. This is a **deadlock**. The cure is **lock ordering**: pick one order and take the locks in that order everywhere. The demonstration below uses timeouts so that it always ends.

```python
import threading
import time

data_lock = threading.Lock()
log_lock = threading.Lock()

def job(name, first, second, patience):
    with first:
        time.sleep(0.1)              # let the other thread start
        if second.acquire(timeout=patience):
            print(f"  {name}: got both locks")
            second.release()
        else:
            print(f"  {name}: gave up waiting")

for title, b_locks in [("opposite order", (log_lock, data_lock)),
                       ("same order", (data_lock, log_lock))]:
    print(title)
    a = threading.Thread(target=job, args=("A", data_lock, log_lock, 0.3))
    b = threading.Thread(target=job, args=("B", *b_locks, 2))
    a.start()
    b.start()
    a.join()
    b.join()
```

```text
opposite order
  A: gave up waiting
  B: got both locks
same order
  A: got both locks
  B: got both locks
```

In the first run each thread held what the other needed. A lost patience and left its block, which freed `data_lock` for B. Without timeouts, neither would ever have moved.

**Check yourself:** (1) Would a lock around only the write fix `count_file`? (2) One function takes `log_lock` and then `data_lock`, while the rest takes them in the other order. What do you change?

<details><summary>Answers</summary>

(1) No. The read must be inside the same locked block, or two threads can still read the same old value. (2) Make that function take `data_lock` first, like everywhere else.

</details>

### 4. Passing messages with queues

Locks are easy to forget. A safer design gives each piece of data to **one thread at a time** and passes it along. `queue.Queue` is a thread-safe line of items: `put` adds one, and `get` removes the oldest, waiting if the queue is empty. A **producer** puts jobs in and **workers** take them out.

```python
import queue
import threading
import time

def worker(jobs, done):
    while True:
        name = jobs.get()
        if name is None:             # the stop signal
            break
        time.sleep(0.05)             # pretend to resize an image
        done.put(f"{name}-small")

jobs, done = queue.Queue(maxsize=4), queue.Queue()
workers = [threading.Thread(target=worker, args=(jobs, done)) for _ in range(3)]
for w in workers:
    w.start()
for i in range(12):
    jobs.put(f"img{i:02d}")          # waits while the queue is full
for _ in workers:
    jobs.put(None)                   # one stop signal per worker
for w in workers:
    w.join(timeout=5)

print(done.qsize(), "done, still running:", sum(w.is_alive() for w in workers))
```

```text
12 done, still running: 0
```

`maxsize=4` makes the producer wait when the workers fall behind, so a million jobs never pile up in memory. A clean shutdown has three steps: send one stop signal per worker, join, then check nothing is still alive. Python 3.13 added `Queue.shutdown()` as another way to stop consumers. A real worker should also catch the errors it expects, because a worker that dies stops taking jobs.

**Check yourself:** (1) What happens with two stop signals and three workers? (2) Why is no lock visible in this program?

<details><summary>Answers</summary>

(1) Two workers stop, and the third waits in `get` forever. Its `join` gives up after 5 s and the count of running threads is 1. (2) The queue does its own locking, and each name belongs to one worker at a time.

</details>

### 5. Pools of threads

Starting, joining and collecting by hand gets repetitive. A `ThreadPoolExecutor` keeps a few threads ready and gives them tasks. The `with` block waits for all of them before it ends.

`pool.map(f, items)` returns results **in the order of the items**. `pool.submit(f, x)` returns a **future**, a ticket for a result that may not be ready yet, and `as_completed(futures)` hands you each future as soon as it finishes.

```python
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

def fetch(record_id):
    time.sleep(0.1 * record_id)      # bigger ids are slower
    if record_id == 3:
        raise ConnectionError("record 3: no answer")
    return f"record {record_id}"

with ThreadPoolExecutor(max_workers=4) as pool:
    print(list(pool.map(fetch, [2, 1])))
    futures = [pool.submit(fetch, i) for i in [4, 3, 2, 1]]
    for future in as_completed(futures):
        try:
            print(future.result())
        except ConnectionError as err:
            print("failed:", err)
```

```text
['record 2', 'record 1']
record 1
record 2
failed: record 3: no answer
record 4
```

An error in a task is stored in its future and raised **when you ask for the result**. A future you never ask about fails in silence. With `map`, the first failing item raises inside your loop and you get nothing after it, so use `submit` when tasks can fail on their own.

`max_workers` sets the number of threads. If you leave it out, Python 3.13 and newer use the number of usable CPUs plus 4, with a maximum of 32. For waiting tasks, the right number depends on what the disk or server can take, so try a few values and measure.

**Check yourself:** (1) In which order do `map` results arrive? (2) A task raised an error and the program printed nothing. Why?

<details><summary>Answers</summary>

(1) In input order, even if a later item finishes first. (2) Nobody called `result()` (or `exception()`) on its future.

</details>

### 6. Processes

For pure Python computing, use **processes**. Each has its own interpreter, memory and GIL, so they run on different cores. `ProcessPoolExecutor` has the same `map` and `submit` as the thread pool.

Save this as `primes.py`:

```python
import time
from concurrent.futures import ProcessPoolExecutor

seen = []

def count_primes(limit):
    seen.append(limit)               # changes the worker's own list
    return sum(all(n % d for d in range(2, int(n**0.5) + 1))
               for n in range(2, limit))

def timed(label, mapper, func, items, **options):
    start = time.perf_counter()
    list(mapper(func, items, **options))
    print(f"{label:14} {time.perf_counter() - start:.3f} s")

if __name__ == "__main__":
    big, tiny = [150_000] * 8, range(2000)
    with ProcessPoolExecutor(max_workers=4) as pool:
        timed("big, loop", map, count_primes, big)
        seen.clear()
        timed("big, pool", pool.map, count_primes, big)
        print("parent's list:", seen)
        timed("tiny, loop", map, abs, tiny)
        timed("tiny, pool", pool.map, abs, tiny)
        timed("tiny, chunks", pool.map, abs, tiny, chunksize=500)
```

```text
big, loop      0.880 s
big, pool      0.254 s
parent's list: []
tiny, loop     0.000 s
tiny, pool     0.128 s
tiny, chunks   0.001 s
```

- The heavy tasks ran about three times faster on four workers.
- The parent's `seen` list stayed empty, because each worker appended to its own copy. Results travel back only as return values.
- The tiny tasks were far slower in the pool. Each one is **pickled** (turned into bytes), sent to a worker and its result sent back. `chunksize=500` sends them in groups and removes most of that cost.
- Only picklable things can be sent. A `lambda` cannot be pickled, so send functions defined at the top level of a module.

Starting processes also takes time, and every large argument is copied. How a worker starts depends on the **start method**:

| Method | A new worker | Default on |
|---|---|---|
| `spawn` | starts a fresh interpreter | Windows and macOS |
| `forkserver` | is copied from a small helper process | Linux and most other Unix, from Python 3.14 |
| `fork` | is copied from your process | Linux up to Python 3.13 |

With `spawn` and `forkserver` each worker imports your main file. That is why the pool sits under `if __name__ == "__main__":`: without the guard, a worker would run the pool code again and fail. For the same reason, functions typed into a notebook or the interactive prompt may not be found by workers; put them in a module.

Some part of a job usually stays sequential. **Amdahl's law** bounds the gain: if 90% can be split over 4 workers, the speed-up is at most $`1 / (0.1 + 0.9 / 4) \approx 3.1`$.

**Check yourself:** (1) A worker sets a global variable to 5. What does the parent see? (2) With half the job sequential, what is the limit with any number of workers?

<details><summary>Answers</summary>

(1) The old value. The worker changed its own memory. (2) 2 times, since the sequential half remains.

</details>

### 7. asyncio

`asyncio` runs many waiting tasks in **one thread**. A function written with `async def` is a **coroutine**; calling it only creates an object. `await` runs it, and whenever it has to wait, control goes back to the **event loop**, a scheduler that resumes whichever task is ready. `asyncio.run(main())` creates the loop, runs `main` and closes the loop.

`asyncio.gather` runs several coroutines concurrently and returns their results in order. A **semaphore** holds a fixed number of places, here three, so no more than three calls run at once.

The loop can switch tasks only at an `await`, so a blocking call such as `time.sleep` inside a coroutine **freezes every task**. `asyncio.to_thread` moves a blocking function to another thread and lets you await it. The second half below compares the two while a 0.1 s `tick` waits for its turn.

```python
import asyncio
import time

async def ask(prompt_id, limit):
    async with limit:                # wait for a free place
        await asyncio.sleep(0.2)     # pretend: a model server is working
        return f"answer {prompt_id}"

async def tick(start):
    await asyncio.sleep(0.1)
    print(f"tick ran after {time.perf_counter() - start:.1f} s")

async def freeze():
    time.sleep(0.5)                  # a blocking call in a coroutine

async def main():
    limit = asyncio.Semaphore(3)
    start = time.perf_counter()
    answers = await asyncio.gather(*(ask(i, limit) for i in range(9)))
    print(answers[:2], f"{time.perf_counter() - start:.1f} s")

    for job in (freeze(), asyncio.to_thread(time.sleep, 0.5)):
        await asyncio.gather(tick(time.perf_counter()), job)

asyncio.run(main())
```

```text
['answer 0', 'answer 1'] 0.6 s
tick ran after 0.5 s
tick ran after 0.1 s
```

A Jupyter notebook already runs an event loop, so `asyncio.run` raises `RuntimeError` there. In a cell, write `await main()`. Also, `to_thread` suits blocking I/O. Pure Python computing in a thread still competes for the GIL, so send heavy work to a process pool with the loop's `run_in_executor` method.

**Check yourself:** (1) What does `ask(1, limit)` without `await` do? (2) Nine calls of 0.2 s with `Semaphore(9)` take how long?

<details><summary>Answers</summary>

(1) It creates a coroutine object and runs nothing; Python later warns that it was never awaited. (2) About 0.2 s.

</details>

### 8. Choosing and staying safe

Start with the sequential version, time it, and find where the time goes before you pick a tool. Then share as little changing data as you can, since return values and queues are easier to get right than locks. Put a **timeout** on everything that waits for the outside world, and expect **partial failure**: when 3 of 1000 calls fail, keep the 997 results and report the 3.

In `asyncio`, `wait_for` limits one call, and `return_exceptions=True` puts each error in `gather`'s list in place of a result. Python 3.11 added `asyncio.timeout`, which limits a whole block, and `TaskGroup`, which cancels its other tasks when one fails and raises the errors as an `ExceptionGroup`.

```python
import asyncio

async def score(i):
    await asyncio.sleep(0.1 * i)
    if i == 1:
        raise ValueError("bad input")
    return i * 10

async def main():
    calls = [asyncio.wait_for(score(i), timeout=0.25) for i in range(4)]
    print(await asyncio.gather(*calls, return_exceptions=True))

    try:
        async with asyncio.timeout(0.15):                # 3.11+
            async with asyncio.TaskGroup() as group:     # 3.11+
                quick = group.create_task(score(0))
                group.create_task(score(3))
    except TimeoutError:
        print("too slow; the quick task returned", quick.result())

asyncio.run(main())
```

```text
[0, ValueError('bad input'), 20, TimeoutError()]
too slow; the quick task returned 0
```

A timeout can cancel a coroutine at an `await`. A function already running in a thread carries on to its end, so blocking libraries need their own timeout settings.

**Check yourself:** (1) One failure should cancel everything else. `gather` or `TaskGroup`? (2) A run finishes on time and 1% of the results are silently missing. How would you notice?

<details><summary>Answers</summary>

(1) `TaskGroup`. (2) Count what went in and what came out, and report the difference.

</details>

### 9. Mini-project: fetch, then compute

This script fetches 24 records from a pretend server and then computes a score for each. Fetching is waiting, so it uses `asyncio` with at most 4 requests at once. Scoring is pure Python computing, so it uses 4 processes. Some requests fail once and are retried; one record always fails and must be reported. For a fair baseline, the sequential run uses the same code with one request at a time and the built-in `map`.

Save this as `pipeline.py`:

```python
import asyncio
import time
from concurrent.futures import ProcessPoolExecutor

async def request(record_id, attempt):  # a pretend server
    await asyncio.sleep(0.1)
    if record_id == 13 or (attempt == 1 and record_id % 5 == 0):
        raise ConnectionError(f"record {record_id}")
    return record_id, 400_000 + record_id

async def fetch(record_id, limit, attempts=3):
    for attempt in range(1, attempts + 1):
        try:
            async with limit:            # held only during the request
                return await asyncio.wait_for(request(record_id, attempt), 1)
        except (ConnectionError, asyncio.TimeoutError):
            await asyncio.sleep(0.05 * attempt)   # wait longer each time
    return None                          # all attempts failed

async def fetch_all(ids, max_at_once):
    limit = asyncio.Semaphore(max_at_once)
    return await asyncio.gather(*(fetch(i, limit) for i in ids))

def score(record):
    record_id, size = record
    total = 0
    for i in range(size):
        total = (total + i * i) % 1_000_003
    return record_id, total

def run(ids, max_at_once, mapper):
    start = time.perf_counter()
    records = asyncio.run(fetch_all(ids, max_at_once))
    good = [r for r in records if r is not None]
    scores = list(mapper(score, good))
    return scores, time.perf_counter() - start

def main():
    ids = range(24)
    slow, slow_time = run(ids, 1, map)
    with ProcessPoolExecutor(max_workers=4) as pool:
        fast, fast_time = run(ids, 4, pool.map)
    print("same results:", slow == fast)
    print("scored:", len(fast), "failed:", sorted(set(ids) - {i for i, _ in fast}))
    print(f"sequential {slow_time:.1f} s, concurrent {fast_time:.1f} s")

if __name__ == "__main__":
    main()
```

```text
same results: True
scored: 23 failed: [13]
sequential 4.0 s, concurrent 1.0 s
```

## Common mistakes

- **Threads for pure Python number crunching.** With the GIL they take turns. Use processes.
- **Trusting the GIL to protect shared data.** A read and a later write can be separated. Use a lock or a queue.
- **Never calling `result()`.** The task's error stays hidden in the future.
- **A process pool without the `__main__` guard.** Workers import the file and try to start pools of their own.
- **A blocking call inside `async def`**, which stops the whole event loop, or **a missing `await`**, which runs nothing.

## Why this matters for AI/ML

- To keep a GPU fed, look at data loading. PyTorch's `DataLoader` loads in the main process by default (`num_workers=0`). A positive value starts that many worker processes, which read and transform samples while the model trains. Under `spawn` or `forkserver`, define your dataset at the top level of a module and start training under the `__main__` guard.
- Some libraries already use threads. NumPy's linear algebra runs on libraries called BLAS and LAPACK, which often use several cores. Four processes that each start four such threads make 16 threads compete for the cores. This **oversubscription** can slow you down; setting `OMP_NUM_THREADS=1` (or your BLAS library's own variable) before starting often fixes it.
- Trying several learning rates suits processes, one setting per task. Give each task its own random stream: NumPy's `SeedSequence(seed).spawn(n)` derives `n` child seeds, independent with very high probability and the same on every run.
- Calls to a hosted model are waiting, so `asyncio` with a semaphore sends many while respecting the provider's limit. Add timeouts and retries.
- When you serve a model, a heavy model run directly on an `async` web server's event loop freezes every other request. Hand it to a thread (if the library releases the GIL), a process or a separate service.

## Summary

Measure whether you are waiting or computing. Threads and `asyncio` overlap waiting; processes overlap computing and cost start-up time and copying. The GIL allows one thread at a time to run Python bytecode in the standard build, and it does not protect your data, so use locks in a fixed order or pass messages through queues. Collect every result and every error, and set timeouts. Next comes [Docker, Deployment and CI/CD](../docker-deployment-and-ci-cd/README.md), for running your code on other machines.

## Further reading

Official documentation and free reading are listed in [resources.md](resources.md).

## Practice

- [Notebook](notebook.ipynb): run and change the ideas on this page.

  | Lesson section | Notebook section |
  |---|---|
  | 1 and 2. Waiting, threads, GIL | 1. Two clocks, 2. Threads and waiting, 3. Threads and computing |
  | 3 and 4. Locks and queues | 4. A lost update, 5. Lock ordering, 6. A pipeline |
  | 5 and 6. Pools | 7. One task fails, 8. Processes, heavy and tiny |
  | 7 and 8. asyncio | 9. A semaphore, 10. A blocked loop |

- [Exercises](exercises/problems.md) (with [solutions](exercises/solutions.md)): ten problems, easy to harder.
- [Assignment](assignment.md): archive a museum's scanned postcards within a time budget.

---

[← Previous: APIs and Web Services](../apis-and-web-services/README.md) | [Next: Docker, Deployment and CI/CD →](../docker-deployment-and-ci-cd/README.md)
