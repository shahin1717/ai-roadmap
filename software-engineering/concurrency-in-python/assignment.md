# Assignment: Archive the Postcards

A small museum has had 40 old postcards scanned. The scans sit on a slow server that sometimes drops a request or never seems to answer, and two cards have gone missing from it. Each scan that arrives must then be "restored", a step that keeps the processor busy. Your job is to fetch and restore every card quickly, without overloading the server and without losing track of any card. Plan on two to three hours. It needs only the standard library. Back to the [topic](README.md).

## The server and the restorer

Both are simulated. Save this as `archive.py` in an empty folder. You may read it, but do not change it.

```python
"""A pretend museum server and a slow restoration step."""
import os
import threading
import time

CARD_IDS = range(40)
MISSING = {13, 31}                       # not on the server
DROPS = {3: 1, 8: 1, 17: 1, 22: 2, 29: 1, 36: 1}    # failures before success
HANGS = {5, 19, 34}                      # the first request takes 10 s

_lock = threading.Lock()
_log = []                                # (card_id, start, end, process id)
_attempts = {}
_running = 0
_peak = 0


def download(card_id, timeout=None):
    """Return the scan of one card as text. This call blocks, like many libraries."""
    global _running, _peak
    with _lock:
        _running += 1
        _peak = max(_peak, _running)
        _attempts[card_id] = attempt = _attempts.get(card_id, 0) + 1
    start = time.perf_counter()
    try:
        latency = 10 if card_id in HANGS and attempt == 1 else 0.2
        if timeout is not None and latency > timeout:
            time.sleep(timeout)
            raise TimeoutError(f"card {card_id}: no answer in {timeout} s")
        time.sleep(latency)
        if card_id in MISSING:
            raise LookupError(f"card {card_id}: no such card")
        if attempt <= DROPS.get(card_id, 0):
            raise ConnectionError(f"card {card_id}: connection dropped")
        return f"scan of card {card_id:02d} " * 3
    finally:
        with _lock:
            _running -= 1
            _log.append((card_id, start, time.perf_counter(), os.getpid()))


def restore(card_id, scan):
    """Restore one scan. Heavy computing in plain Python."""
    value = sum(scan.encode())
    for i in range(1_500_000):
        value = (value * 31 + i) % 1_000_000_007
    return {"card": card_id, "fingerprint": value, "pid": os.getpid()}


def server_report():
    """What the server saw in this process: every request and the busiest moment."""
    with _lock:
        return {"requests": list(_log), "peak": _peak}
```

## What to build

Save your code as `solution.py` in the same folder, with a function `archive_cards(card_ids)` that returns two dictionaries:

- `results`, mapping each restored card id to the value returned by `restore`;
- `failed`, mapping each card id you could not get to a short reason.

## Rules

1. At most **4 downloads** in progress at any moment. The museum will block you otherwise.
2. Download in the main process, with threads or `asyncio` (`asyncio.to_thread` works with a blocking function). Restore in at most **4 processes**.
3. Pass a `timeout` to every download. Retry a dropped or timed-out request, with a short pause, and give up after 3 attempts.
4. A `LookupError` means the card does not exist. Do not retry it.
5. Every card id ends up in exactly one of the two dictionaries.
6. Catch only the errors you expect, and leave no thread or process running.

## Tasks

1. **Baseline.** Write a sequential version first: one download at a time, then one `restore` after another, with the same retries. Time the two stages separately with `time.perf_counter`.
2. **Diagnose.** Use `time.process_time` as well. Which stage waits and which computes?
3. **Overlap the waiting.** Make the downloads concurrent within the limit.
4. **Use the cores.** Move `restore` to a process pool.
5. **Measure.** Time both stages again. Try 1, 2 and 4 processes for the restoring and note how close each comes to dividing the time by that number.

## Check your work

Save this as `check.py` and run `python check.py`. The time limits are generous, and a sequential solution does not meet them.

```python
import multiprocessing
import os
import threading
import time

import archive
from solution import archive_cards


def check():
    start = time.perf_counter()
    results, failed = archive_cards(archive.CARD_IDS)
    total = time.perf_counter() - start

    report = archive.server_report()
    requests = report["requests"]
    assert requests, "no downloads seen: download in the main process"
    span = max(r[2] for r in requests) - min(r[1] for r in requests)
    tries = [r[0] for r in requests]
    workers = {value["pid"] for value in results.values()}

    both = set(results) & set(failed)
    assert not both, f"in both dictionaries: {both}"
    lost = set(archive.CARD_IDS) - set(results) - set(failed)
    assert not lost, f"lost cards: {sorted(lost)}"
    assert set(failed) == archive.MISSING, f"wrong failures: {sorted(failed)}"
    for card in (0, 22, 34):
        expected = archive.restore(card, f"scan of card {card:02d} " * 3)
        assert results[card]["fingerprint"] == expected["fingerprint"], f"card {card} is wrong"
    assert report["peak"] <= 4, f"{report['peak']} downloads at once"
    assert max(tries.count(c) for c in set(tries)) <= 3, "more than 3 attempts for a card"
    assert all(tries.count(c) == 1 for c in archive.MISSING), "a missing card was retried"
    assert os.getpid() not in workers, "restore ran in the main process"
    assert 2 <= len(workers) <= 4, f"restore used {len(workers)} processes"
    assert threading.active_count() == 1, "a thread is still running"
    assert not multiprocessing.active_children(), "a process is still running"
    assert span <= 8, f"downloads took {span:.1f} s (limit 8)"
    assert total <= 25, f"the whole job took {total:.1f} s (limit 25)"

    print(f"all checks passed: {len(results)} restored, {len(failed)} missing")
    print(f"downloads {span:.1f} s, peak {report['peak']}, total {total:.1f} s, "
          f"{len(tries)} requests, {len(workers)} worker processes")


if __name__ == "__main__":
    check()
```

The `__main__` guard matters here: with the `spawn` and `forkserver` start methods, worker processes import this file.

## What to hand in

`solution.py`, the output of `check.py`, a small table with the time of each stage before and after, and a few sentences: why the two stages need different tools, what the timeout changed, and why retrying a `LookupError` would be a mistake.

## Stretch (optional)

- Start restoring each card as soon as its scan arrives, without waiting for the other downloads.
- Write the version that uses `asyncio` if you used threads, or the other way round, and compare the code.
- Add random jitter to the retry pause and say why many clients retrying at the same instant is a problem.
