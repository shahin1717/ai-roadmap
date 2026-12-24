# Exercises: Concurrency in Python

Ten problems, easy to harder. For the first three, write down your answer before running anything. Use at most 4 threads or processes, and give every `join` or wait that could hang a timeout. Worked answers are in [solutions.md](solutions.md). Give each problem a real attempt before you open them.

Back to the [topic](../README.md).

## Warm up

**1. Which tool?** Four scripts were timed with `time.perf_counter` and `time.process_time`. For each, say what kind of program it is and what you would try.

| Script | Elapsed time | CPU time | Does |
|---|---|---|---|
| A | 30 s | 0.4 s | asks a web service about 300 items, one at a time |
| B | 30 s | 29.5 s | parses text files with plain Python loops |
| C | 5 s | 18 s | multiplies large NumPy matrices |
| D | 0.2 s | 0.2 s | reads one small settings file |

**2. Two orders.** Predict every printed line.

```python
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

def wait(seconds):
    time.sleep(seconds)
    return seconds

delays = [0.3, 0.1, 0.2]
with ThreadPoolExecutor(max_workers=3) as pool:
    print(list(pool.map(wait, delays)))
    futures = [pool.submit(wait, d) for d in delays]
    print([f.result() for f in as_completed(futures)])
```

**3. Who runs when?** Predict every printed line, in order.

```python
import asyncio

async def step(name, delay):
    print("start", name)
    await asyncio.sleep(delay)
    print("end", name)
    return name

async def main():
    step("forgotten", 0)
    print(await asyncio.gather(step("a", 0.2), step("b", 0.1)))

asyncio.run(main())
```

## Core

**4. A leaky tally.** Four threads each record the same label once. The count should be 4. Run the code, explain the result and fix `add` without removing the `sleep`.

```python
import threading
import time

class Tally:
    def __init__(self):
        self.counts = {}

    def add(self, label):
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

**5. Moving boxes.** Each shelf has its own lock. One thread moves boxes from `red` to `blue` while another moves boxes from `blue` to `red`. The timeout stops the program from hanging. Run it, explain why a move gives up, then change `move` so that both moves succeed every time, without relying on the timeout.

```python
import threading
import time

class Shelf:
    def __init__(self, name, boxes):
        self.name, self.boxes = name, boxes
        self.lock = threading.Lock()

def move(source, target, count):
    with source.lock:
        time.sleep(0.1)
        if not target.lock.acquire(timeout=0.5):
            print(f"{source.name} to {target.name}: gave up")
            return
        source.boxes -= count
        target.boxes += count
        target.lock.release()

red, blue = Shelf("red", 10), Shelf("blue", 10)
a = threading.Thread(target=move, args=(red, blue, 3))
b = threading.Thread(target=move, args=(blue, red, 1))
a.start()
b.start()
a.join()
b.join()
print(red.boxes, blue.boxes)
```

**6. Line counts.** In a temporary folder, create three small text files. Write `count_lines(path)` and use a `ThreadPoolExecutor` to count the lines of those three files and of one file that does not exist. Print a dictionary of results and a list of the files that failed. One bad file must not lose the other answers.

**7. A two-worker pipeline.** The main thread puts the strings `"4", "7", "x", "10", "", "3"` into a queue with room for 2. Two workers turn each string into its square. Strings that are not numbers go into a second queue. Stop both workers cleanly, then print the sorted squares, the sorted bad strings and the number of threads still alive.

## Harder

**8. Lucky guessers.** A classifier that flips a coin for each of 20 test examples sometimes scores well by luck. Write `count_lucky(seed, trials)` that simulates that many coin-flipping classifiers and counts those with 16 or more correct. Run 8 tasks of 100,000 trials each, first in a loop and then on 4 processes, with a different seed for each task. Check that both give the same total, print the share of lucky classifiers and compare the times. What does the share warn you about when you try thousands of models?

**9. A flaky service.** Save the function below. Call it for ids 0 to 11 with at most 3 calls in progress, a time limit of 0.3 s per attempt and at most 3 attempts per id. Print the successful answers, the ids that failed for good and the highest number of calls that were in progress at once.

```python
import asyncio

attempts_seen = {}

async def flaky(item):
    attempts_seen[item] = attempts_seen.get(item, 0) + 1
    if item == 7:
        raise ConnectionError("item 7 is always broken")
    if item % 4 == 1 and attempts_seen[item] == 1:
        await asyncio.sleep(5)          # the first try hangs
    await asyncio.sleep(0.1)
    return item * item
```

**10. A frozen loop.** This program should handle four requests in about the time of one. Time it, explain the result and fix it: move the waiting out of the loop's way, and run the computing in 4 processes with `loop.run_in_executor`. Keep the printed answers the same.

```python
import asyncio
import time

def read_from_disk():
    time.sleep(0.2)
    return 3_000_000

def heavy(n):
    return sum(i % 7 for i in range(n))

async def handle(request_id):
    size = read_from_disk()
    return request_id, heavy(size + request_id)

async def main():
    start = time.perf_counter()
    print(await asyncio.gather(*(handle(i) for i in range(4))))
    print(f"{time.perf_counter() - start:.1f} s")

asyncio.run(main())
```
