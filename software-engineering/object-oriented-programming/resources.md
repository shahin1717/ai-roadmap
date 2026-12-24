# Resources: Object-Oriented Programming

Titles, authors, chapter pointers, and free links only. Everything listed here is free to read or watch.

## Read

| Source | Where to look | Covers |
|---|---|---|
| Python Software Foundation, [*The Python Tutorial*, chapter 9, Classes](https://docs.python.org/3/tutorial/classes.html) | 9.3 (A First Look at Classes), 9.5 (Inheritance), 9.6 (Private Variables) | Sections 1 to 4 and 7 |
| Allen B. Downey, *Think Python*, 3rd ed. ([free online](https://allendowney.github.io/ThinkPython/)) | [15, Classes and Methods](https://allendowney.github.io/ThinkPython/chap15.html); [16, Classes and Objects](https://allendowney.github.io/ThinkPython/chap16.html); [17, Inheritance](https://allendowney.github.io/ThinkPython/chap17.html) | A slower second pass with exercises |
| John DeNero and others, *Composing Programs* | [2.5 Object-Oriented Programming](https://www.composingprograms.com/pages/25-object-oriented-programming.html) | Attribute lookup, class attributes and inheritance |

## Look up

- [Data model: special method names](https://docs.python.org/3/reference/datamodel.html#special-method-names): every special method, including the rules that link `__eq__` and `__hash__` (section 5).
- [`dataclasses`](https://docs.python.org/3/library/dataclasses.html): all options, `field`, frozen instances and `__post_init__` (section 6).
- [`abc`](https://docs.python.org/3/library/abc.html): abstract base classes and `abstractmethod` (section 9).
- [`typing.Protocol`](https://docs.python.org/3/library/typing.html#typing.Protocol): describing an object by the methods it has (section 9).
- [Built-in functions](https://docs.python.org/3/builtins/functions.html): `property`, `classmethod`, `staticmethod`, `super` and `isinstance`.

## Watch and try

- MIT OpenCourseWare, [*6.100L Introduction to CS and Programming using Python*](https://ocw.mit.edu/courses/6-100l-introduction-to-cs-and-programming-using-python-fall-2022/): lectures 17 to 20, on classes and inheritance.
- [Python Tutor](https://pythontutor.com/): step through a small program and see which object holds which attribute. Try the shared list from section 3.

## Going further

- Raymond Hettinger, [*Python's super() considered super!*](https://rhettinger.wordpress.com/2011/05/26/super-considered-super/): how `super` follows the method resolution order when there are several parents.
- [PEP 557, Data Classes](https://peps.python.org/pep-0557/) and [PEP 544, Protocols](https://peps.python.org/pep-0544/): the design documents, with the reasoning behind both features.
- Buitinck and others, [*API design for machine learning software: experiences from the scikit-learn project*](https://arxiv.org/abs/1309.0238) (2013): why `fit`, `predict` and `transform` look the way they do.

## Conventions used by ML libraries

- scikit-learn, [Developing scikit-learn estimators](https://scikit-learn.org/stable/developers/develop.html): what `__init__` and `fit` should do, and the trailing underscore.
- PyTorch, [`torch.utils.data`](https://docs.pytorch.org/docs/stable/utils/data.html): map-style and iterable-style datasets.
- PyTorch, [`torch.nn.Module`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html): the base class for layers and models.

## Where this topic is used later

- [Clean code and refactoring](../clean-code-and-refactoring/README.md)
- [Testing and debugging](../testing-and-debugging/README.md)
- [Software design and patterns](../software-design-and-patterns/README.md)
