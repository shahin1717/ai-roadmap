# Resources: Concurrency in Python

Titles, authors, chapter pointers, and free links only.

## Read

| Source | Where to look | Covers |
|---|---|---|
| Remzi and Andrea Arpaci-Dusseau, *Operating Systems: Three Easy Pieces* ([free online](https://pages.cs.wisc.edu/~remzi/OSTEP/)) | Ch. 26 Concurrency: An Introduction, Ch. 28 Locks, Ch. 32 Common Concurrency Problems (examples in C) | What threads, races, locks and deadlock are underneath |
| Allen Downey, [*The Little Book of Semaphores*](https://greenteapress.com/wp/semaphores/) | Ch. 1 Introduction, Ch. 2 Semaphores, Ch. 3 Basic synchronization patterns | Practice thinking about the order in which threads run |
| *Python documentation*, [How asyncio works](https://docs.python.org/3/howto/asyncio.html) | The whole article | Coroutines, tasks and the event loop |
| *Python documentation*, [Python support for free threading](https://docs.python.org/3/howto/free-threading-python.html) | Installation, the GIL, thread safety | Section 2 |

## Look up

- [`threading`](https://docs.python.org/3/library/threading.html) and [`queue`](https://docs.python.org/3/library/queue.html): threads, locks, semaphores and thread-safe queues.
- [`concurrent.futures`](https://docs.python.org/3/library/concurrent.futures.html): executors, futures, `map`, `as_completed` and the default worker counts.
- [`multiprocessing`](https://docs.python.org/3/library/multiprocessing.html): start methods and the programming guidelines, including the `__main__` guard.
- asyncio: [tasks, `gather`, `TaskGroup` and timeouts](https://docs.python.org/3/library/asyncio-task.html), [locks and semaphores](https://docs.python.org/3/library/asyncio-sync.html), [`asyncio.run`](https://docs.python.org/3/library/asyncio-runner.html) and [developing with asyncio](https://docs.python.org/3/library/asyncio-dev.html).
- [`time`](https://docs.python.org/3/library/time.html): `perf_counter` and `process_time`.
- [Glossary](https://docs.python.org/3/glossary.html): the entry for the global interpreter lock.
- [Library FAQ](https://docs.python.org/3/faq/library.html): which operations on shared values are safe between threads.
- [What's new in Python 3.14](https://docs.python.org/3/whatsnew/3.14.html): the new default start method and supported free threading.
- [PEP 703](https://peps.python.org/pep-0703/) and [PEP 779](https://peps.python.org/pep-0779/): why the GIL became optional, and what "supported" means.

## For AI and ML work

- PyTorch, [data loading documentation](https://docs.pytorch.org/docs/stable/data.html): `num_workers`, worker processes and per-worker seeds.
- NumPy, [thread safety](https://numpy.org/doc/stable/reference/thread_safety.html) and [parallel random number generation](https://numpy.org/doc/stable/reference/random/parallel.html).
- scikit-learn, [parallelism and oversubscription](https://scikit-learn.org/stable/computing/parallelism.html).
- [threadpoolctl](https://github.com/joblib/threadpoolctl): inspect and limit the threads used by numerical libraries.

## Where this topic is used later

- [Docker, Deployment and CI/CD](../docker-deployment-and-ci-cd/README.md)
- [MLOps](../../deep-learning/mlops/README.md)
