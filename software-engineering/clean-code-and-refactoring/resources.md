# Resources: Clean Code and Refactoring

Titles, authors, chapter pointers, and free links only.

## Read

| Source | Where to look | Covers |
|---|---|---|
| Sweigart, *Beyond the Basic Stuff with Python* ([free online](https://inventwithpython.com/beyond/)) | [Ch. 3 Code formatting](https://inventwithpython.com/beyond/chapter3.html), [Ch. 4 Names](https://inventwithpython.com/beyond/chapter4.html), [Ch. 5 Code smells](https://inventwithpython.com/beyond/chapter5.html), [Ch. 10 Functions](https://inventwithpython.com/beyond/chapter10.html), [Ch. 11 Comments, docstrings and type hints](https://inventwithpython.com/beyond/chapter11.html) | Sections 2 to 7 (its formatter is Black, which Ruff's formatter largely matches) |
| Downey, *Think Python*, 3rd ed. ([free online](https://allendowney.github.io/ThinkPython/index.html)) | [Ch. 4 Functions and Interfaces](https://allendowney.github.io/ThinkPython/chap04.html), section 4.5 | A first, small refactoring |
| Google, *Engineering Practices* | [What to look for in a review](https://google.github.io/eng-practices/review/reviewer/looking-for.html), [writing comments](https://google.github.io/eng-practices/review/reviewer/comments.html), [small changes](https://google.github.io/eng-practices/review/developer/small-cls.html), [handling comments](https://google.github.io/eng-practices/review/developer/handling-comments.html) | Section 9. A "CL" there is what GitHub calls a pull request |

## Style

- [PEP 8](https://peps.python.org/pep-0008/): the style guide for Python code.
- [PEP 257](https://peps.python.org/pep-0257/): docstring conventions.
- [PEP 20](https://peps.python.org/pep-0020/): the Zen of Python, a short list of design attitudes.

## Tools

- Ruff: [tutorial](https://docs.astral.sh/ruff/tutorial/), [linter](https://docs.astral.sh/ruff/linter/), [formatter](https://docs.astral.sh/ruff/formatter/), [configuration](https://docs.astral.sh/ruff/configuration/) and the [list of rules](https://docs.astral.sh/ruff/rules/).
- [Getting started with mypy](https://mypy.readthedocs.io/en/stable/getting_started.html): check type hints without running the code.
- [`ast`](https://docs.python.org/3/library/ast.html): read Python source as a tree, as the notebook does.
- [`git log`](https://git-scm.com/docs/git-log): see the `-S` option for finding when text was added or removed.

## Refactoring

- Martin Fowler's [catalog of refactorings](https://refactoring.com/catalog/), with a sketch for each move.
- Fowler's short notes on the [definition of refactoring](https://martinfowler.com/bliki/DefinitionOfRefactoring.html), [code smells](https://martinfowler.com/bliki/CodeSmell.html) and [technical debt](https://martinfowler.com/bliki/TechnicalDebt.html).
- [Characterization test](https://en.wikipedia.org/wiki/Characterization_test) and [software maintenance](https://en.wikipedia.org/wiki/Software_maintenance) on Wikipedia.

## Look up

- [Floating-point arithmetic: issues and limitations](https://docs.python.org/3/tutorial/floatingpoint.html).
- [`math.isclose`](https://docs.python.org/3/library/math.html#math.isclose) and [`numpy.isclose`](https://numpy.org/doc/stable/reference/generated/numpy.isclose.html).
- [`dataclasses`](https://docs.python.org/3/library/dataclasses.html).

## Books (not free)

- Martin Fowler, *Refactoring*, 2nd edition.
- Michael Feathers, *Working Effectively with Legacy Code*.

## Where this topic is used later

- [Testing and Debugging](../testing-and-debugging/README.md)
- [Software Design and Patterns](../software-design-and-patterns/README.md)
- [Docker, Deployment and CI/CD](../docker-deployment-and-ci-cd/README.md)
