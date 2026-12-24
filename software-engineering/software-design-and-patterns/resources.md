# Resources: Software Design and Patterns

Titles, authors, chapter pointers, and free links only. Everything linked here is free to read.

## Read

| Source | Where to look | Covers |
|---|---|---|
| Harry Percival and Bob Gregory, *Architecture Patterns with Python* ([free online](https://www.cosmicpython.com/book/preface.html)) | [3, A Brief Interlude: On Coupling and Abstractions](https://www.cosmicpython.com/book/chapter_03_abstractions.html); [13, Dependency Injection (and Bootstrapping)](https://www.cosmicpython.com/book/chapter_13_dependency_injection.html) | Sections 2 and 3, on a larger program |
| Brandon Rhodes, [*Python Design Patterns*](https://python-patterns.guide/) | [Composition Over Inheritance](https://python-patterns.guide/gang-of-four/composition-over-inheritance/), [The Decorator Pattern](https://python-patterns.guide/gang-of-four/decorator-pattern/), [The Singleton Pattern](https://python-patterns.guide/gang-of-four/singleton/), [The Global Object Pattern](https://python-patterns.guide/python/module-globals/) | Which classic patterns Python makes simpler |
| Robert Nystrom, *Game Programming Patterns* ([free online](https://gameprogrammingpatterns.com/)) | [Observer](https://gameprogrammingpatterns.com/observer.html), [Singleton](https://gameprogrammingpatterns.com/singleton.html) | Trade-offs of two patterns, with examples from games |

## Look up

- [`functools`](https://docs.python.org/3/library/functools.html): `wraps`, `partial`, `lru_cache` and `cache` (section 6 and caching).
- [Python glossary](https://docs.python.org/3/glossary.html): the entries for decorator and duck-typing.
- [`typing.Protocol`](https://docs.python.org/3/library/typing.html#typing.Protocol): writing down what a parameter must offer (section 3).
- [Programming FAQ](https://docs.python.org/3/faq/programming.html): sharing values across modules, and why a module behaves as a single shared object (section 6).
- [Mermaid flowcharts](https://mermaid.js.org/syntax/flowchart.html): the diagram syntax used in this topic.

## Articles on single ideas

- Martin Fowler, [*Inversion of Control Containers and the Dependency Injection pattern*](https://martinfowler.com/articles/injection.html): where the term dependency injection comes from, with examples in Java.
- Martin Fowler, [*Yagni*](https://martinfowler.com/bliki/Yagni.html): what the advice covers and what it does not.
- Robert C. Martin, [*Solid Relevance*](https://blog.cleancoder.com/uncle-bob/2020/10/18/Solid-Relevance.html): a short restatement of the five principles.
- Michael Nygard, [*Documenting Architecture Decisions*](https://cognitect.com/blog/2011/11/15/documenting-architecture-decisions): the decision record.

## Papers and books to know by name

These are not linked here. A library may have them.

- David L. Parnas, "On the criteria to be used in decomposing systems into modules", *Communications of the ACM*, 1972: information hiding.
- Erich Gamma, Richard Helm, Ralph Johnson and John Vlissides, *Design Patterns: Elements of Reusable Object-Oriented Software*, Addison-Wesley, 1994: the book that named many of the patterns.

## Going further

- [PEP 318, Decorators for Functions and Methods](https://peps.python.org/pep-0318/): why Python has the `@` syntax.

## Conventions used by ML libraries

- Keras, [Writing your own callbacks](https://keras.io/guides/writing_your_own_callbacks/) and [`EarlyStopping`](https://keras.io/api/callbacks/early_stopping/).
- Keras, [Optimizers](https://keras.io/api/optimizers/): passing an optimizer by name.
- Martin Zinkevich, [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml): see Rule 32 on sharing code between training and serving.

## Where this topic is used later

- [Databases and SQL](../databases-and-sql/README.md)
- [APIs and web services](../apis-and-web-services/README.md)
- [Docker, deployment and CI/CD](../docker-deployment-and-ci-cd/README.md)
