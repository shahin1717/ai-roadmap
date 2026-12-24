# Resources: Testing and Debugging

Titles, authors, chapter pointers, and free links only.

## Read

| Source | Where to look | Covers |
|---|---|---|
| Sweigart, *Automate the Boring Stuff with Python*, 3rd ed. ([free online](https://automatetheboringstuff.com/)) | [Ch. 5 Debugging](https://automatetheboringstuff.com/3e/chapter5.html) | Raising exceptions, assertions, logging levels, stepping through code (in a different editor) |
| Downey, *Think Python*, 3rd ed. ([free online](https://allendowney.github.io/ThinkPython/index.html)) | [Ch. 6 Return Values](https://allendowney.github.io/ThinkPython/chap06.html), the sections on incremental development and debugging | Testing small pieces as you write them |
| Chacon and Straub, *Pro Git*, 2nd ed. | [7.10 Debugging with Git](https://git-scm.com/book/en/v2/Git-Tools-Debugging-with-Git), the binary search part | `git bisect` with an example |
| pytest documentation | [Get started](https://docs.pytest.org/en/stable/getting-started.html), then [assertions](https://docs.pytest.org/en/stable/how-to/assert.html) | Sections 2 to 4 |

## Look up

- pytest: [good integration practices](https://docs.pytest.org/en/stable/explanation/goodpractices.html) (test discovery and folder layouts), [fixtures](https://docs.pytest.org/en/stable/how-to/fixtures.html), [parametrize](https://docs.pytest.org/en/stable/how-to/parametrize.html), [`tmp_path`](https://docs.pytest.org/en/stable/how-to/tmp_path.html), [`monkeypatch`](https://docs.pytest.org/en/stable/how-to/monkeypatch.html) and [`approx`](https://docs.pytest.org/en/stable/reference/reference.html#pytest-approx).
- Python: [`pdb`](https://docs.python.org/3/library/pdb.html), [`logging`](https://docs.python.org/3/library/logging.html), [`unittest.mock`](https://docs.python.org/3/library/unittest.mock.html) and [floating point arithmetic](https://docs.python.org/3/tutorial/floatingpoint.html).
- NumPy: [`assert_allclose`](https://numpy.org/doc/stable/reference/generated/numpy.testing.assert_allclose.html) and the [compatibility policy for random numbers](https://numpy.org/doc/stable/reference/random/compatibility.html).
- Git: [`git bisect`](https://git-scm.com/docs/git-bisect).
- [Coverage.py](https://coverage.readthedocs.io/en/latest/), including [branch coverage](https://coverage.readthedocs.io/en/latest/branch.html).

## Try

- [Logging HOWTO](https://docs.python.org/3/howto/logging.html): work through the basic tutorial.
- [Regular expression HOWTO](https://docs.python.org/3/howto/regex.html): the patterns that `match` accepts.

## Going further

- Andrej Karpathy, [*A Recipe for Training Neural Networks*](https://karpathy.github.io/2019/04/25/recipe/): checks for training code, including fitting a single small batch.
- Breck and others, [*The ML Test Score: A Rubric for ML Production Readiness and Technical Debt Reduction*](https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/): tests and monitoring checks for production machine-learning systems.
- [PyTorch notes on reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html): why a seed is not always enough.
- Edsger W. Dijkstra, [*The Humble Programmer*](https://www.cs.utexas.edu/~EWD/transcriptions/EWD03xx/EWD340.html): a short lecture that includes the remark about testing from section 1.

## Where this topic is used later

- [Software Design and Patterns](../software-design-and-patterns/README.md)
- [Docker, Deployment and CI/CD](../docker-deployment-and-ci-cd/README.md)
- [MLOps](../../deep-learning/mlops/README.md)
