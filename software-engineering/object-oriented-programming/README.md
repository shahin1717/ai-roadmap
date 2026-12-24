# Object-Oriented Programming

**Course:** [Software Engineering](../README.md) · **Hands-on:** [notebook.ipynb](notebook.ipynb) · **Practice:** [exercises](exercises/problems.md), [assignment](assignment.md)

You have been using objects since your first list: `scores.append(70)` asks the list to change itself, and a NumPy array knows its own `shape`. In this topic you write your own kinds of objects, so that a piece of data and the code that works on it travel together. By the end you will have built a tiny model library whose parts you can swap without rewriting the code that uses them.

## Learning goals

By the end of this topic you can:

- write a class with `__init__`, attributes and methods, and say what `self` refers to in any call;
- tell instance attributes from class attributes, and protect an object's rules with checks and properties;
- make your objects work with `print`, `==`, `len`, indexing, `for` loops and calls, by hand or with a dataclass;
- choose between inheritance and composition, and give your reason;
- write code that works with any object offering the right methods.

## Prerequisites

- Functions, lists, dictionaries and imports from [Python Basics](../../getting-started/python-basics/README.md#5-functions).
- Mutability (which values can change in place), exceptions, type hints and modules from [Python Beyond the Basics](../python-beyond-the-basics/README.md).

## Outline

Building classes: [why classes](#1-why-classes-data-and-functions-together), [instances and `self`](#2-classes-instances-and-self), [class attributes](#3-instance-attributes-and-class-attributes), [rules](#4-protecting-an-objects-rules), [special methods](#5-special-methods), [dataclasses](#6-dataclasses). Combining classes: [inheritance](#7-inheritance), [composition](#8-composition), [polymorphism](#9-polymorphism-duck-typing-and-abstract-classes), [class and static methods](#10-class-methods-static-methods-and-plain-functions). Then a [mini-project](#mini-project-a-tiny-model-library).

> [!NOTE]
> **Concept ownership.** This topic teaches classes, properties, special methods, dataclasses, inheritance, composition, polymorphism and abstract classes in full. Later topics recap them and link back (see the [ownership map](../../docs/design-notes.md)).

| Left for later | Where |
|---|---|
| SOLID and named design patterns | [Software design and patterns](../software-design-and-patterns/README.md) |
| Splitting up long classes | [Clean code and refactoring](../clean-code-and-refactoring/README.md) |
| Testing classes | [Testing and debugging](../testing-and-debugging/README.md) |
| Nearest neighbours as a method, and model evaluation | [k-NN and model evaluation](../../machine-learning/knn-and-model-evaluation/README.md) |

## Key intuition

A **class** describes a kind of thing: what each one stores and what it can do. An **object** built from that description is an **instance** of the class. `list` is a class, and `[88, 92]` is one of its instances. In the code below, `# ->` shows what a line prints. A commented-out line ending in `# raises ...` would stop the program with that error, so remove its `#` to try it.

| Term | Meaning |
|---|---|
| attribute | a value stored on an object, read as `obj.name` |
| method | a function defined in a class, called as `obj.name(...)` |
| `self` | inside a method, the object the method was called on |
| inheritance | building a class on top of another: "is a" |
| composition | an object holding other objects as parts: "has a" |
| polymorphism | the same call running different code for different objects |

### 1. Why classes: data and functions together

Say you record the loss (how wrong a model is, lower is better) during training runs. A dictionary and a few functions will do:

```python
def add_loss(run, loss):
    run["losses"].append(loss)

def describe(run):
    return f"{run['name']}: best loss {min(run['losses'])}"

run = {"name": "baseline", "losses": []}
add_loss(run, 0.4)
print(describe(run))                          # -> baseline: best loss 0.4
other = {"title": "wider", "losses": [0.7]}   # built by hand in another file
# describe(other)                             # raises KeyError: 'name'
```

These functions only work on a dictionary with exactly the right keys, but nothing in the code says so. Anyone can build one slightly differently, and the mistake shows up later, somewhere else. A class writes down in one place which data every run has and which functions belong to it.

**Check yourself:** (1) What does `run["losess"] = []` do? (2) Name an object you have used that carries both data and functions.

<details><summary>Answers</summary>

(1) It silently adds a new key with a typo in it. (2) A list holds items and has `append`; a NumPy array holds numbers and has `mean`.

</details>

### 2. Classes, instances and `self`

```python
class Run:
    def __init__(self, name):
        self.name = name
        self.losses = []

    def add(self, loss):
        self.losses.append(loss)

a, b = Run("baseline"), Run("wider")
a.add(0.9)
b.add(0.7)
Run.add(a, 0.3)              # the same as a.add(0.3)
print(a.name, a.losses)      # -> baseline [0.9, 0.3]
print(b.name, b.losses)      # -> wider [0.7]
```

`Run("baseline")` creates an empty object and then calls `__init__` to fill it in. The method `__init__` (two underscores on each side) is often called the **constructor**. Each `self.something = ...` creates an attribute on that one object, so `a` and `b` have separate lists.

In a method call, Python finds `add` in the class of `a` and passes `a` as the first argument, so `a.add(0.3)` means `Run.add(a, 0.3)`. The first parameter receives the object, and calling it `self` is a convention that Python programmers follow.

**Check yourself:** (1) Inside `b.add(0.7)`, what is `self`? (2) Why does `add` list two parameters when you pass one argument?

<details><summary>Answers</summary>

(1) The object named `b`. (2) Python supplies the first one, the object before the dot.

</details>

### 3. Instance attributes and class attributes

A name assigned directly in the class body is a **class attribute**. It is stored once, on the class, and every instance can see it.

```python
class Model:
    task = "regression"          # class attribute
    history = []                 # a trap: one list shared by all instances

    def __init__(self, name):
        self.name = name         # instance attribute, one per object

m1, m2 = Model("small"), Model("large")
m1.history.append(0.9)
print(m2.history)                        # -> [0.9]
m1.task = "ranking"                      # creates an instance attribute on m1
print(m1.task, m2.task, Model.task)      # -> ranking regression regression
```

When you **read** `obj.name`, Python looks on the object and, if the name is missing there, on its class. When you **assign** `obj.name = ...`, it stores the value on the object (properties, next, can intercept this). `m1.history.append(...)` only reads the name `history`, finds the class's list and changes that one list in place.

The fix is to create mutable things inside `__init__`: `self.history = []`. Class attributes suit values that all instances really share, such as a constant.

**Check yourself:** (1) A class has `count = 0` and a method that runs `self.count += 1`. Does the class's `count` change? (2) Where should a per-object dictionary be created?

<details><summary>Answers</summary>

(1) No. It reads 0 from the class, adds 1, and assigns the result on the instance. (2) In `__init__`.

</details>

### 4. Protecting an object's rules

An object often has rules: a threshold lies between 0 and 1, a size is positive. Check them when the object is built, so a bad value fails at once. A **property** runs the same check on every later assignment too.

```python
class Detector:
    def __init__(self, threshold):
        self.threshold = threshold       # runs the setter below

    @property
    def threshold(self):
        return self._threshold

    @threshold.setter
    def threshold(self, value):
        if not 0 <= value <= 1:
            raise ValueError(f"threshold must be between 0 and 1, got {value}")
        self._threshold = value

    @property
    def percent(self):
        return f"{self.threshold:.0%}"

d = Detector(0.8)
print(d.threshold, d.percent)    # -> 0.8 80%
# d.threshold = 80               # raises ValueError: threshold must be between 0 and 1, got 80
# d.percent = "90%"              # raises AttributeError
```

A line starting with `@` above a `def` is a **decorator**: it changes what that function becomes. `@property` turns a method into something you read without parentheses, and `@threshold.setter` says what assignment does. `percent` is computed on each read, and with no setter it cannot be assigned.

The real value sits in `self._threshold`. A leading underscore means "internal, please do not touch from outside", and Python does not enforce it. A name with two leading underscores (and no two trailing ones), such as `__x` in class `Detector`, is stored as `_Detector__x`; this **name mangling** avoids clashes with subclasses and is no security lock.

**Check yourself:** (1) Why does `__init__` assign to `self.threshold` and not to `self._threshold`? (2) Can code outside the class still set `d._threshold = 80`?

<details><summary>Answers</summary>

(1) So the first value goes through the same check. (2) Yes. The underscore is a request, and ignoring it skips the check.

</details>

### 5. Special methods

Methods with two underscores on each side are **special methods**. Python calls them when you use built-in syntax. Without any, printing your object shows something like `<__main__.Version object at 0x...>`, and `==` is true only for the very same object.

```python
class Version:
    def __init__(self, name, number):
        self.name, self.number = name, number

    def __repr__(self):
        return f"Version({self.name!r}, {self.number})"

    def __str__(self):
        return f"{self.name} v{self.number}"

    def __eq__(self, other):
        if not isinstance(other, Version):
            return NotImplemented
        return (self.name, self.number) == (other.name, other.number)

a, b = Version("spam", 2), Version("spam", 2)
print(a)                # -> spam v2
print([a])              # -> [Version('spam', 2)]
print(a == b, a is b)   # -> True False
# hash(a)               # raises TypeError: unhashable type: 'Version'
```

`__repr__` is for programmers: make it unambiguous, ideally like the code that would rebuild the object. `__str__` is for readers, and `print` uses it. A list shows its items with `__repr__`, which also stands in when there is no `__str__`. The `!r` inserts a value's `repr`, so text gets quotes.

Returning `NotImplemented` tells Python "I cannot compare these", so it can ask the other object. A class that defines `__eq__` without `__hash__` becomes **unhashable**: its instances cannot go in a set or be dictionary keys. To allow that, add `__hash__` returning `hash((self.name, self.number))`, and do not change those attributes while the object is in a set or dictionary.

Other special methods let an object act like a container or a function:

```python
class Readings:
    def __init__(self, temps):
        self.temps = temps

    def __len__(self):
        return len(self.temps)

    def __getitem__(self, index):
        return self.temps[index]

class Shift:
    def __init__(self, offset):
        self.offset = offset

    def __call__(self, value):
        return value + self.offset

data, to_kelvin = Readings([21.5, 30.0]), Shift(273.15)
print(len(data), data[1])          # -> 2 30.0
for temp in data:
    print(f"{to_kelvin(temp):.2f}")
# -> 294.65
# -> 303.15
```

`len(data)` calls `__len__`, `data[1]` calls `__getitem__`, and `to_kelvin(temp)` calls `__call__`. The `for` loop works too: with no `__iter__` method, Python asks for `data[0]`, `data[1]` and so on until it gets an `IndexError`, which here comes from the list inside.

**Check yourself:** (1) Which method decides what `print([obj])` shows? (2) What would you define to make `obj(3)` work?

<details><summary>Answers</summary>

(1) `__repr__`. (2) `__call__(self, x)`.

</details>

### 6. Dataclasses

Many classes mostly hold values, and writing `__init__`, `__repr__` and `__eq__` for each is repetitive. The `@dataclass` decorator writes those three from the annotated names in the class body.

```python
from dataclasses import dataclass, field, replace

@dataclass(frozen=True)
class Config:
    lr: float = 0.01                                  # learning rate
    tags: list[str] = field(default_factory=list)

base = Config()
print(base)                      # -> Config(lr=0.01, tags=[])
print(replace(base, lr=0.1))     # -> Config(lr=0.1, tags=[])
# base.lr = 0.5                  # raises FrozenInstanceError: cannot assign to field 'lr'
base.tags.append("v1")           # allowed: the field still holds the same list
print(base.tags)                 # -> ['v1']
```

`default_factory=list` calls `list()` afresh for every new object. Writing `tags: list = []` is refused with a `ValueError`, which saves you from the shared-list trap. `frozen=True` blocks assignment to fields, and `replace` builds a changed copy. It does not freeze what a field holds, so use a tuple when the contents must stay fixed.

A frozen dataclass (with the default `eq=True`) is hashable if its field values are, which this one's list is not. By default, one that is not frozen is unhashable. The type hints mark which names are fields, but Python does not enforce them: `Config(lr="fast")` is accepted. To check values, define `__post_init__(self)`, which the generated `__init__` calls last.

**Check yourself:** (1) Which names does `@dataclass` treat as fields? (2) How do you get `base` with a learning rate of 0.001?

<details><summary>Answers</summary>

(1) Those annotated with a type in the class body. (2) `replace(base, lr=0.001)`.

</details>

### 7. Inheritance

A new **subclass** (child) can start from a **base class** (parent). It gets the parent's methods, and may add some or **override** one by defining a method with the same name. Use it when the child really is a kind of the parent.

```python
class WordCounter:
    def __init__(self):
        self.counts = {}

    def add(self, word):
        self.counts[word] = self.counts.get(word, 0) + 1

    def add_text(self, text):
        for word in text.split():
            self.add(word)

class LowercaseCounter(WordCounter):
    def add(self, word):
        super().add(word.lower())

counter = LowercaseCounter()
counter.add_text("Spam spam SPAM eggs")
print(counter.counts)                        # -> {'spam': 3, 'eggs': 1}
print(isinstance(counter, WordCounter))      # -> True
```

`LowercaseCounter` wrote one method. It inherited `__init__` and `add_text`, and the inherited `add_text` calls the **new** `add`, because `self.add` is looked up starting from the object's own class. `super().add(...)` runs the next version up the chain. If a child defines its own `__init__`, call `super().__init__(...)` inside it, or the parent's attributes are never created.

Python searches classes in a fixed order, the **method resolution order**: here `LowercaseCounter`, then `WordCounter`, then `object`, the root of all classes. You can see it in `LowercaseCounter.__mro__`. A class may have several parents, and this order settles which method wins; you will rarely need that. `isinstance(x, C)` is true if `x` is an instance of `C` or of a subclass of `C`.

**Check yourself:** (1) Is `isinstance(WordCounter(), LowercaseCounter)` true? (2) What breaks if `add` in the child calls `self.add(word.lower())`?

<details><summary>Answers</summary>

(1) No. An instance of the child also counts as one of the parent, not the reverse. (2) It calls itself forever and raises a `RecursionError`.

</details>

### 8. Composition

Suppose some users also want punctuation removed. With inheritance you write `PunctuationCounter`, then `LowercasePunctuationCounter` for both, and each new option can double the number of combinations. The other way is to give the counter its cleaning steps as parts:

```python
class WordCounter:
    def __init__(self, cleaners=()):
        self.cleaners = list(cleaners)       # the counter "has" these steps
        self.counts = {}

    def add_text(self, text):
        for word in text.split():
            for clean in self.cleaners:
                word = clean(word)
            self.counts[word] = self.counts.get(word, 0) + 1

def strip_punctuation(word):
    return word.strip(".,!?")

for steps in ([], [str.lower, strip_punctuation]):
    counter = WordCounter(steps)
    counter.add_text("Spam, spam and SPAM!")
    print(counter.counts)
# -> {'Spam,': 1, 'spam': 1, 'and': 1, 'SPAM!': 1}
# -> {'spam': 3, 'and': 1}
```

This is **composition**: an object is built from other objects and hands work to them. One class now covers every combination, a new step is one small function, and the order of the steps is visible where you create the counter. That is why composition is often the easier design to change. Inheritance still fits when the child can stand in for the parent everywhere and shares most of its behaviour.

**Check yourself:** (1) A car and its engine, a truck and a vehicle: which pair calls for composition? (2) How do you add a step that removes digits?

<details><summary>Answers</summary>

(1) The car *has an* engine. A truck *is a* vehicle, which is inheritance. (2) Write a function from a word to a word and put it in the list.

</details>

### 9. Polymorphism, duck typing and abstract classes

A function can work with objects of unrelated classes, as long as they have the methods it calls. This is **duck typing** ("if it quacks like a duck, treat it as one").

```python
class Zero:
    def fit(self, xs, ys):
        return self                 # nothing to learn

    def predict(self, xs):
        return [0 for x in xs]

class LastValue:
    def fit(self, xs, ys):
        self.last_ = ys[-1]
        return self

    def predict(self, xs):
        return [self.last_ for x in xs]

for model in [Zero(), LastValue()]:
    print(model.fit([1, 2], [4, 9]).predict([3]))
# -> [0]
# -> [9]
```

The loop never asks what `model` is. The call `model.predict(...)` runs whichever `predict` the object has, which is **polymorphism**. `fit` returns `self` so that the two calls can be chained.

To state the requirement in code, use an **abstract base class** from the `abc` module. A class with methods marked `@abstractmethod` cannot be instantiated, and neither can a subclass until it has overridden all of them.

```python
from abc import ABC, abstractmethod

class Model(ABC):
    @abstractmethod
    def fit(self, xs, ys):
        """Learn from examples and return self."""

    @abstractmethod
    def predict(self, xs):
        """Return one guess per row of xs."""

# Model()    # raises TypeError: Can't instantiate abstract class Model with abstract methods fit, predict
```

(The wording of that message varies between Python versions.) `typing.Protocol` is a second option. You write a class that lists the required methods, and a type checker (a tool that reads type hints without running the code) accepts any object that has matching ones, with no inheritance. Use an abstract class when you own the classes and want an error at creation time, and a protocol to describe objects you did not write.

**Check yourself:** (1) Do `Zero` and `LastValue` share a parent you wrote? (2) A subclass of `Model` defines only `fit`. When does Python object?

<details><summary>Answers</summary>

(1) No, and they do not need one. (2) When you try to create an instance of it, not when the class is defined.

</details>

### 10. Class methods, static methods and plain functions

A **class method** receives the class (by convention `cls`) instead of an instance. Its main use is an **alternative constructor**, a second, named way to build an object. A **static method** receives neither: it is an ordinary function kept inside the class.

```python
from dataclasses import dataclass

@dataclass
class Settings:
    lr: float
    epochs: int

    @classmethod
    def from_text(cls, text):
        lr, epochs = text.split()
        return cls(float(lr), int(epochs))

    @staticmethod
    def valid_lr(lr):
        return 0 < lr <= 1

print(Settings.from_text("0.1 5"))    # -> Settings(lr=0.1, epochs=5)
print(Settings.valid_lr(3))           # -> False
```

Because `from_text` builds `cls(...)`, calling it on a subclass creates the subclass. A static method could nearly always be a module-level function, and often should be. The same goes for whole classes: with no data to keep between calls and no need for interchangeable objects, write a function.

**Check yourself:** (1) What is `cls` in `Settings.from_text(...)`? (2) A class stores two numbers and has one method that adds them, used once. What is simpler?

<details><summary>Answers</summary>

(1) The class `Settings`. (2) A function with two parameters.

</details>

## Mini-project: a tiny model library

The task is to guess how many minutes a bike trip takes from its distance (km) and climb (metres). You need three things with one interface: a model that always guesses the average, a **nearest-neighbour** model that copies the answer of the most similar past trip, and a pipeline that rescales the inputs before the model sees them.

Rescaling matters because climb runs from 0 to 200 and distance only from 1 to 10, so "most similar" would be decided mostly by climb. The `Scaler` subtracts each column's mean and divides by its standard deviation (its typical spread), which puts the columns on an equal footing.

```mermaid
classDiagram
    Model : fit(xs, ys)*
    Model : predict(xs)*
    Model <|-- MeanModel
    Model <|-- NearestNeighbour
    Model <|-- Pipeline
    Pipeline o-- Scaler : has
    Pipeline o-- Model : has
```

*`Model` is abstract. A hollow triangle means "is a" and a diamond means "has a". `Pipeline` does both: it is a model and it holds one.*

Run this after the `Model` class from section 9. In it, `dist` is the straight-line distance between two points, and `lambda` writes a small function on the spot, here the one `min` uses to rank past trips.

```python
import random
from math import dist
from statistics import fmean, pstdev

def make_trips(n, seed):      # invented trips: [km, climb in m] and minutes
    rng = random.Random(seed)
    xs = [[rng.uniform(1, 10), rng.uniform(0, 200)] for _ in range(n)]
    ys = [4 * km + 0.03 * climb + rng.gauss(0, 1) for km, climb in xs]
    return xs, ys

class MeanModel(Model):
    def fit(self, xs, ys):
        self.mean_ = fmean(ys)
        return self

    def predict(self, xs):
        return [self.mean_ for _ in xs]

class NearestNeighbour(Model):
    def fit(self, xs, ys):
        self.examples_ = list(zip(xs, ys))
        return self

    def predict(self, xs):
        return [min(self.examples_, key=lambda example: dist(example[0], x))[1]
                for x in xs]

class Scaler:
    def fit(self, xs):
        columns = list(zip(*xs))            # rows become columns
        self.mean_ = [fmean(c) for c in columns]
        self.std_ = [pstdev(c) or 1.0 for c in columns]     # never divide by 0
        return self

    def transform(self, xs):
        return [[(v - m) / s for v, m, s in zip(row, self.mean_, self.std_)]
                for row in xs]

class Pipeline(Model):
    def __init__(self, scaler, model):
        self.scaler, self.model = scaler, model

    def fit(self, xs, ys):
        self.model.fit(self.scaler.fit(xs).transform(xs), ys)
        return self

    def predict(self, xs):
        return self.model.predict(self.scaler.transform(xs))

def evaluate(model, train, test):
    """Fit on train, return the average miss on test."""
    guesses = model.fit(*train).predict(test[0])
    return fmean(abs(g - y) for g, y in zip(guesses, test[1]))

train, test = make_trips(200, seed=1), make_trips(100, seed=2)
for model in [MeanModel(), NearestNeighbour(), Pipeline(Scaler(), NearestNeighbour())]:
    print(f"{type(model).__name__:<17}{evaluate(model, train, test):5.2f}")
# -> MeanModel         9.11
# -> NearestNeighbour  4.17
# -> Pipeline          1.42
```

The numbers are average misses in minutes. `evaluate` contains no `if` about model types, so a fourth model only has to offer `fit` and `predict`. The scaler learns its mean and spread from the training trips alone and reuses them on test trips, because they are part of what was learned.

## Common mistakes

- **Leaving out `self`.** `def report():` inside a class fails on `a.report()` with a `TypeError` saying it takes 0 positional arguments but 1 was given. Inside a method, `losses` without `self.` is a different, local name.
- **Sharing a mutable value.** A list in the class body, or a default such as `def __init__(self, items=[])`, is created once and shared.
- **A setter that assigns to itself.** `self.threshold = value` inside the `threshold` setter calls the setter again, without end. Store into `self._threshold`.
- **Forgetting `super().__init__()`** in a child's `__init__`, then meeting an `AttributeError` later.
- **Defining `__eq__` and then using a set.** Add `__hash__`, or use a frozen dataclass.
- **Inheriting only to borrow code.** If the child cannot replace the parent, hold the other object as a part.

## Why this matters for AI/ML

### `fit`, `predict` and trailing underscores

[scikit-learn](https://scikit-learn.org/stable/developers/develop.html), a widely used machine-learning library, uses the shape you built: settings go to `__init__`, `fit` learns and returns `self`, and `predict` or `transform` uses the result. Learned values are stored in attributes ending in an underscore, such as `mean_` on its `StandardScaler`, and its `Pipeline` chains transformers with a final model. One convention differs from section 4: its `__init__` only stores the arguments, and checking waits until `fit`, because its tools also change settings after construction.

### Datasets, layers and configurations

A **map-style dataset** in [PyTorch](https://docs.pytorch.org/docs/stable/utils/data.html), a deep-learning library, is an object with `__getitem__` and `__len__`, like `Readings`. You subclass `torch.utils.data.Dataset`, and a data loader asks it for examples by index and groups them into batches.

A neural-network layer keeps numbers, its **weights**, and applies them to inputs. That is a natural job for an object with `__call__`: `__init__` creates the weights, and `layer(x)` computes `x @ weights`. The notebook builds one in NumPy. In PyTorch, layers and whole models subclass `torch.nn.Module`: call `super().__init__()` first, assign the parts as attributes, define `forward`, and then call the object itself, `model(x)`, which runs `forward` for you.

A frozen dataclass holding the learning rate, layer sizes and random seed cannot have its fields reassigned halfway through a run. Its `repr` goes straight into your log, and `replace` makes the next variant.

## Summary

- A class bundles data (attributes) with the functions that use it (methods). `obj.method(x)` passes `obj` as `self`.
- Create per-object state in `__init__`. Class attributes are shared.
- Check rules early, use properties for computed or checked values, and treat `_name` as internal.
- Special methods and dataclasses connect your objects to Python's built-in syntax.
- Inherit for "is a", compose for "has a", and prefer composition when parts need to vary.
- Code that only calls methods works with any object that has them. Abstract classes and protocols write that requirement down.

## Further reading

Chapter pointers and free links are in [resources.md](resources.md).

## Practice

- [Notebook](notebook.ipynb): run each idea and change it.

  | Lesson section | Notebook section |
  |---|---|
  | 1 to 3 | 1. Dictionary versus class, 2. What `self` is, 3. The shared list |
  | 4 to 6 | 4. A property, 5. Printing, equality, hashing, 6. A dataset, 7. A config dataclass |
  | 7 to 10 | 8. `super()`, 9. Scaler and model, 10. One `evaluate`, 11. Abstract class |
  | AI/ML | 12. A layer in NumPy |

- [Exercises](exercises/problems.md) (with [solutions](exercises/solutions.md)): ten problems, easy to harder.
- [Assignment](assignment.md): build a small experiment tracker that compares models for 3D print times.

---

[← Previous: Git and GitHub](../git-and-github/README.md) | [Next: Clean Code and Refactoring →](../clean-code-and-refactoring/README.md)
