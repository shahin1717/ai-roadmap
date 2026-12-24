# Solutions: Concurrency in Python

Worked answers to the [problems](problems.md). Back to the [topic](../README.md). Other correct solutions exist. Timings come from one computer and will differ on yours.

## 1. Which tool?

- **A** waits: 0.4 s of 30 s is spent computing. Try a thread pool, or `asyncio` if there is an `async` library for the service. Ask how many requests at once the service allows.
- **B** computes on one core. Try a process pool, one file per task. Profile the parsing first, since a better loop may be enough.
- **C** already uses several cores: CPU time is more than three times the elapsed time. Adding processes on top risks oversubscription. Measure before changing anything.
- **D** is fast enough. Leave it sequential.

## 2. Two orders

```text
[0.3, 0.1, 0.2]
[0.1, 0.2, 0.3]
```

`map` returns results in the order of the inputs. `as_completed` yields futures as they finish, so the shortest wait comes first.

## 3. Who runs when?

The program prints these lines on its normal output:

```text
start a
start b
end b
end a
['a', 'b']
```

`start forgotten` never appears. Calling a coroutine function only creates an object, and nothing awaited this one, so Python also prints a `RuntimeWarning` to the error stream. `gather` starts `a` and `b` in order. Each runs until its `await`, then the shorter sleep ends first. The result list still follows the order of the arguments.

## 4. A leaky tally

It prints `{'cat': 1}` in almost every run. All four threads read 0 before any of them writes, so each writes 1. Give the object a lock and hold it across the read and the write.

```python
import threading
import time

class Tally:
    def __init__(self):
        self.counts = {}
        self.lock = threading.Lock()

    def add(self, label):
        with self.lock:
            old = self.counts.get(label, 0)
            time.sleep(0.01)
            self.counts[label] = old + 1

tally = Tally()
threads = [threading.Thread(target=tally.add, args=("cat",)) for _ in range(4)]
for t in threads:
    t.start()
for t in threads:
    t.join()
print(tally.counts)
```

```text
{'cat': 4}
```

The lock belongs to the object, so two separate tallies do not block each other.

## 5. Moving boxes

One thread holds the `red` lock and wants `blue`, while the other holds `blue` and wants `red`. Each waits for the other until one runs out of patience and lets go (with these equal timeouts, the second may then succeed or give up too). Choose one order for any pair of shelves, here by name, and always lock in that order, whichever way the boxes travel.

```python
import threading
import time

class Shelf:
    def __init__(self, name, boxes):
        self.name, self.boxes = name, boxes
        self.lock = threading.Lock()

def move(source, target, count):
    first, second = sorted([source, target], key=lambda shelf: shelf.name)
    with first.lock:
        time.sleep(0.1)
        with second.lock:
            source.boxes -= count
            target.boxes += count

red, blue = Shelf("red", 10), Shelf("blue", 10)
a = threading.Thread(target=move, args=(red, blue, 3))
b = threading.Thread(target=move, args=(blue, red, 1))
a.start()
b.start()
a.join(timeout=5)
b.join(timeout=5)
print(red.boxes, blue.boxes)
```

```text
8 12
```

Both threads now ask for `blue` first. One gets it, and the other waits there holding nothing, so no circle can form. Passing the same shelf as source and target would still deadlock, because a `Lock` cannot be taken twice; a real program should reject that case.

## 6. Line counts

Each future is paired with its file name, and errors are handled one future at a time.

```python
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

def count_lines(path):
    with open(path, encoding="utf-8") as f:
        return sum(1 for _ in f)

with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)
    for name, lines in [("a.txt", 3), ("b.txt", 5), ("c.txt", 1)]:
        (folder / name).write_text("row\n" * lines, encoding="utf-8")

    counts, failed = {}, []
    with ThreadPoolExecutor(max_workers=4) as pool:
        names = ["a.txt", "b.txt", "missing.txt", "c.txt"]
        futures = {pool.submit(count_lines, folder / n): n for n in names}
        for future in as_completed(futures):
            try:
                counts[futures[future]] = future.result()
            except FileNotFoundError:
                failed.append(futures[future])

print(dict(sorted(counts.items())))
print(failed)
```

```text
{'a.txt': 3, 'b.txt': 5, 'c.txt': 1}
['missing.txt']
```

The results arrive in any order, so they are sorted before printing.

## 7. A two-worker pipeline

One `None` per worker goes in after the last real item. Because a queue hands items out in the order they went in, all the real work is taken before the stop signals.

```python
import queue
import threading

def worker(jobs, squares, bad):
    while True:
        text = jobs.get()
        if text is None:
            break
        try:
            squares.put(int(text) ** 2)
        except ValueError:
            bad.put(text)

jobs, squares, bad = queue.Queue(maxsize=2), queue.Queue(), queue.Queue()
workers = [threading.Thread(target=worker, args=(jobs, squares, bad)) for _ in range(2)]
for w in workers:
    w.start()
for text in ["4", "7", "x", "10", "", "3"]:
    jobs.put(text, timeout=5)
for _ in workers:
    jobs.put(None, timeout=5)
for w in workers:
    w.join(timeout=5)

print(sorted(squares.get() for _ in range(squares.qsize())))
print(sorted(bad.get() for _ in range(bad.qsize())))
print(sum(w.is_alive() for w in workers))
```

```text
[9, 16, 49, 100]
['', 'x']
0
```

## 8. Lucky guessers

Each classifier is 20 random bits, where a 1 means a correct answer. Each task builds its own `random.Random(seed)`, so the result does not depend on which process runs it. Save this as `lucky.py`:

```python
import random
import time
from concurrent.futures import ProcessPoolExecutor

def count_lucky(seed, trials):
    rng = random.Random(seed)
    return sum(bin(rng.getrandbits(20)).count("1") >= 16 for _ in range(trials))

if __name__ == "__main__":
    seeds, trials = range(8), [100_000] * 8

    start = time.perf_counter()
    plain = sum(map(count_lucky, seeds, trials))
    print(f"loop      {time.perf_counter() - start:.2f} s")

    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=4) as pool:
        pooled = sum(pool.map(count_lucky, seeds, trials))
    print(f"processes {time.perf_counter() - start:.2f} s")

    print("same total:", plain == pooled)
    print(f"lucky share: {pooled / sum(trials):.2%}")
```

```text
loop      0.20 s
processes 0.08 s
same total: True
lucky share: 0.58%
```

About 6 classifiers in 1000 reach 80% by guessing (the exact probability is 0.59%). If you try thousands of models on 20 examples and keep the best, some will look good by luck alone, so confirm the winner on data it was not chosen with. The speed-up is below 4 partly because starting the processes takes a good part of such a short run.

## 9. A flaky service

The semaphore is held only while a call is in progress. A counter goes up and down around the call and remembers its highest value.

```python
import asyncio

attempts_seen = {}
running = peak = 0

async def flaky(item):
    attempts_seen[item] = attempts_seen.get(item, 0) + 1
    if item == 7:
        raise ConnectionError("item 7 is always broken")
    if item % 4 == 1 and attempts_seen[item] == 1:
        await asyncio.sleep(5)          # the first try hangs
    await asyncio.sleep(0.1)
    return item * item

async def fetch(item, limit):
    global running, peak
    for attempt in range(3):
        async with limit:
            running += 1
            peak = max(peak, running)
            try:
                return await asyncio.wait_for(flaky(item), timeout=0.3)
            except (ConnectionError, asyncio.TimeoutError):
                pass
            finally:
                running -= 1
        await asyncio.sleep(0.05)
    return None

async def main():
    limit = asyncio.Semaphore(3)
    answers = await asyncio.gather(*(fetch(i, limit) for i in range(12)))
    print([a for a in answers if a is not None])
    print("failed:", [i for i, a in enumerate(answers) if a is None])
    print("peak:", peak)

asyncio.run(main())
```

```text
[0, 1, 4, 9, 16, 25, 36, 64, 81, 100, 121]
failed: [7]
peak: 3
```

`running += 1` needs no lock here. All coroutines share one thread, and they can only switch at an `await`.

## 10. A frozen loop

The original takes the four waits and the four computations one after another, because no `await` ever gives the loop a chance to switch. `to_thread` handles the waiting and a process pool handles the computing. Save this as `handler.py`:

```python
import asyncio
import time
from concurrent.futures import ProcessPoolExecutor

def read_from_disk():
    time.sleep(0.2)
    return 3_000_000

def heavy(n):
    return sum(i % 7 for i in range(n))

async def handle(request_id, pool):
    size = await asyncio.to_thread(read_from_disk)
    loop = asyncio.get_running_loop()
    answer = await loop.run_in_executor(pool, heavy, size + request_id)
    return request_id, answer

async def main():
    with ProcessPoolExecutor(max_workers=4) as pool:
        start = time.perf_counter()
        print(await asyncio.gather(*(handle(i, pool) for i in range(4))))
        print(f"{time.perf_counter() - start:.1f} s")

if __name__ == "__main__":
    asyncio.run(main())
```

```text
[(0, 8999994), (1, 8999997), (2, 9000001), (3, 9000006)]
0.5 s
```

The original printed the same list after about 1.3 s. The `__main__` guard is new, and the process pool needs it.
