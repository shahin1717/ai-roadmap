# Software Design and Patterns

**Course:** [Software Engineering](../README.md) · **Hands-on:** [notebook.ipynb](notebook.ipynb) · **Practice:** [exercises](exercises/problems.md), [assignment](assignment.md)

A script can work well until someone asks for a small change: the file now uses semicolons, or the scores should go somewhere else. In one program that means editing a single function, and in another it means hunting through every loop and hoping you found them all. This topic is about arranging code so that you get the first kind, using a few old ideas and a handful of named patterns.

## Learning goals

By the end of this topic you can:

- predict which parts of a program a change request will touch, and rearrange code so that likely changes touch few of them;
- spot tight coupling and weak cohesion, and keep calculations apart from files and screens;
- pass collaborators into your code so that you can replace them, for example with a fake in a test;
- write strategies, registries, adapters, callbacks and decorators in plain Python, and say when to leave a pattern out;
- plan a small system from its requirements and write down why you chose as you did.

## Prerequisites

- [Object-Oriented Programming](../object-oriented-programming/README.md): [dataclasses](../object-oriented-programming/README.md#6-dataclasses), [composition](../object-oriented-programming/README.md#8-composition) and [duck typing and protocols](../object-oriented-programming/README.md#9-polymorphism-duck-typing-and-abstract-classes).
- From Python Beyond the Basics, [`*args` and `**kwargs`](../python-beyond-the-basics/README.md#4-functions-in-more-depth) and [modules](../python-beyond-the-basics/README.md#8-modules-packages-and-scripts).

## Outline

[What design is](#1-what-design-is), [coupling and layers](#2-coupling-cohesion-and-layers), [SOLID and dependency injection](#3-solid-and-dependency-injection), [strategy and registry](#4-strategy-factory-and-registry), [adapter and callbacks](#5-adapter-and-callbacks), [decorators and other patterns](#6-decorators-template-method-and-singleton), [designing without overdoing it](#7-designing-a-small-system-without-overdoing-it), then a [mini-project](#mini-project-an-experiment-runner).

> [!NOTE]
> **Concept ownership.** This topic teaches coupling, cohesion, layering, SOLID, dependency injection, function decorators, design patterns and decision records in full. Later topics recap them and link back (see the [ownership map](../../docs/design-notes.md)).

| Left for later | Where |
|---|---|
| Writing tests | [Testing and debugging](../testing-and-debugging/README.md) |
| Code smells and refactoring moves | [Clean code and refactoring](../clean-code-and-refactoring/README.md) |
| Storing data in a database | [Databases and SQL](../databases-and-sql/README.md) |
| Splitting into services, and deploying them | [APIs and web services](../apis-and-web-services/README.md), [Docker and CI/CD](../docker-deployment-and-ci-cd/README.md) |

## Key intuition

| Term | Meaning |
|---|---|
| design | deciding which part of a program knows what |
| dependency | part A depends on part B if a change in B can force a change in A |
| coupling | how much parts depend on each other's details |
| cohesion | how well the things inside one part belong together |
| interface | what you must know about a part in order to use it |
| design pattern | a named solution to a problem that keeps coming back |

Run the code blocks in order in one session (one notebook, or one growing file), because later blocks reuse earlier names.

### 1. What design is

Every program holds decisions: how the input file is laid out, what counts as an error, where the output goes. **Design** is choosing which part of the code knows each of these, so that a likely change touches few places.

This script scores a spam filter. Each line of its log holds a message id, the label the filter predicted, and the true label. "Ham" means a normal message.

```python
LOG = "m1,spam,spam\nm2,ham,spam\nm3,spam,ham\nm4,ham,ham\nm5,spam,spam"

def report(log):
    lines = log.splitlines()
    right = sum(row.split(",")[1] == row.split(",")[2] for row in lines)
    print(f"accuracy {right / len(lines):.2f}")
    for row in lines:
        if row.split(",")[1] == "ham" and row.split(",")[2] == "spam":
            print("missed spam:", row.split(",")[0])
    print("blocked:", sum(row.split(",")[1] == "spam" for row in lines))

report(LOG)
```

```text
accuracy 0.60
missed spam: m2
blocked: 3
```

Then a request arrives: the new filter writes `id;actual;predicted`, with semicolons and the two labels swapped. You now have to change six calls to `split` and check every `[1]` and `[2]`. If you update the `split` in the `blocked` line but forget its `[1]`, the program still runs and counts the true spam instead of the blocked messages.

The second version gives each decision one home. A [frozen dataclass](../object-oriented-programming/README.md#6-dataclasses) names the fields, and only a parsing function knows what a line looks like. The request becomes one new function, `parse_new`, and the calculations stay as they were.

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class Result:
    message_id: str
    predicted: str
    actual: str

def parse(log):
    return [Result(*line.split(",")) for line in log.splitlines()]

def parse_new(log):                       # id;actual;predicted
    rows = (line.split(";") for line in log.splitlines())
    return [Result(i, predicted, actual) for i, actual, predicted in rows]

def accuracy(results):
    return sum(r.predicted == r.actual for r in results) / len(results)

def missed_spam(results):
    return [r.message_id for r in results
            if r.predicted == "ham" and r.actual == "spam"]

def blocked(results):
    return sum(r.predicted == "spam" for r in results)

results = parse(LOG)
print(accuracy(results), missed_spam(results), blocked(results))
print(missed_spam(parse_new("m1;spam;spam\nm2;spam;ham")))
```

```text
0.6 ['m2'] 3
['m2']
```

**Check yourself:** (1) You are asked to count false alarms (ham predicted as spam). What do you touch in the second version? (2) The filter starts giving a probability instead of a label. Does `parse` contain that change?

<details><summary>Answers</summary>

(1) You add one function and the line that calls it. (2) No. `predicted` now means something else, so every function that reads it changes too. A design protects you against the changes it anticipated.

</details>

### 2. Coupling, cohesion and layers

**Coupling** is how much one part relies on the details of another. **Cohesion** is how strongly the things inside one part belong together, meaning that they change for the same reason. You want little coupling between parts and high cohesion inside each, both as matters of degree.

```mermaid
flowchart TD
    subgraph before
        report --> layout["file layout"] & rules["counting rules"] & screen["printing"]
    end
    subgraph after
        main --> parse & metrics & show["printing"]
        parse & metrics --> Result
    end
```

*An arrow means "depends on". Before, one function has every reason to change. After, the metrics never see a line of text.*

This is **information hiding**, an idea David Parnas wrote about in 1972: each part keeps a decision to itself, so that changing it stays inside the part. What others see is its **interface**: names, parameters, return values, errors, and promises such as units or order. The errors count whether you planned them or not, so `accuracy([])` raising `ZeroDivisionError` is part of the interface.

**Layers** apply the same idea to the outside world. A **pure function** returns a result that depends only on its arguments, and changes nothing outside itself: no files, network, screen, clock or random numbers. Put your rules in pure functions, the **core**. Around it keep a thin **shell** that reads, writes and prints. The shell calls the core, never the reverse.

```python
from pathlib import Path

def summarise(results):              # core: values in, values out
    return {"accuracy": accuracy(results), "blocked": blocked(results),
            "missed": missed_spam(results)}

def render(summary):                 # core: builds text, prints nothing
    return "\n".join(f"{name}: {value}" for name, value in summary.items())

def run(path):                       # shell: touches the outside world
    log = Path(path).read_text(encoding="utf-8")
    print(render(summarise(parse(log))))

print(render(summarise(parse(LOG))))    # the core needs no file
```

```text
accuracy: 0.6
blocked: 3
missed: ['m2']
```

**Check yourself:** (1) Is a function that calls `random.random()` pure? (2) Where does "show missed spam in red" belong?

<details><summary>Answers</summary>

(1) No, the same arguments can give different results. Pass in the number, or a seeded generator. (2) In the shell, or in a separate render function for screens. The rules should not know about colours.

</details>

### 3. SOLID and dependency injection

**SOLID** is a memory aid for five design principles that Robert C. Martin collected. They are guidelines drawn from experience, and applying them takes judgement.

| Principle | In plain words | In the spam report |
|---|---|---|
| Single responsibility | one reason to change | `parse` changes with the file format, `render` with the presentation |
| Open-closed | add behaviour by adding code | keep metrics in a dictionary, so a new one is a new entry |
| Liskov substitution | a replacement keeps the promises | a metric returning 60 where others return 0.6 breaks a `>= 0.9` check |
| Interface segregation | ask only for what you use | saving a score needs `append`, not a whole storage system |
| Dependency inversion | the core states its needs, details meet them | the file code supplies the `append` that the core asks for |

Dependency inversion is usually carried out by passing things in. A **collaborator** is an object or function that your code calls to do part of its job. **Dependency injection** means passing collaborators in, instead of letting the code create them itself. A function that opens `scores.txt` and reads today's date on its own writes a real file every time you try it, with different output each day. Make both into parameters.

```python
from datetime import date

def save_score(results, store, today=date.today):    # a function, not a call
    store.append(f"{today()} {accuracy(results):.2f}")

fake = []                            # a list has append, so it can stand in
save_score(results, fake, today=lambda: date(2030, 1, 5))
print(fake)
```

```text
['2030-01-05 0.60']
```

A **fake** is a simple stand-in that behaves enough like the real thing for a test. The real objects are built in one place near the start of the program, sometimes called the **composition root**, such as `run_from_config` in the mini-project. Python needs no framework for this, and fewer classes than textbook versions of SOLID suggest, since a function is often enough. A [protocol](../object-oriented-programming/README.md#9-polymorphism-duck-typing-and-abstract-classes) can write down what a parameter must offer. Forcing all five principles onto a 40-line script makes it longer and harder to read.

**Check yourself:** (1) Why is the default `date.today` and not `date.today()`? (2) A subclass of a file reader returns `None` where the parent raised an error. Which principle is at risk?

<details><summary>Answers</summary>

(1) With parentheses the date would be worked out once, when the function is defined, and `today()` would then fail. (2) Liskov substitution: callers that rely on the error are now misled.

</details>

### 4. Strategy, factory and registry

A **design pattern** is a named solution to a recurring problem. Many of the names come from a 1994 book by Gamma, Helm, Johnson and Vlissides, whose examples are in C++ and Smalltalk. The names help you talk about a design. A pattern is one option, and code with more of them is not better for it.

**Strategy.** The problem: one job can be done in several ways, and the choice is made while the program runs. Say three filters vote on each message.

```python
def any_vote(votes):
    return "spam" if "spam" in votes else "ham"

def majority(votes):
    return "spam" if votes.count("spam") > len(votes) / 2 else "ham"

batch = [["spam", "ham", "ham"], ["spam", "spam", "ham"]]
for rule in [any_vote, majority]:
    print([rule(votes) for votes in batch])
```

```text
['spam', 'spam']
['ham', 'spam']
```

In Python a strategy is often just a function, like the `key` of `sorted`. Use a class when it needs settings or memory between calls. With one rule and no second in sight, write it inline.

**Factory and registry.** The problem: a name in a settings file has to become an object. A **factory** is a function whose job is to build something, and a **registry** is a dictionary from names to factories. Below, `partial(at_least, k=k)` makes a new function that calls `at_least` with that `k`.

```python
from functools import partial

def at_least(votes, k):
    return "spam" if votes.count("spam") >= k else "ham"

RULES = {"any": lambda: any_vote, "majority": lambda: majority,
         "at_least": lambda k: partial(at_least, k=k)}

def build(registry, config):
    settings = dict(config)        # a copy, so pop leaves the caller's alone
    name = settings.pop("name")
    if name not in registry:
        raise ValueError(f"unknown name {name!r}; choose from {sorted(registry)}")
    factory = registry[name]
    return factory(**settings)

print(build(RULES, {"name": "at_least", "k": 2})(["spam", "spam", "ham"]))
try:
    build(RULES, {"name": "majorty"})
except ValueError as error:
    print(error)
```

```text
spam
unknown name 'majorty'; choose from ['any', 'at_least', 'majority']
```

If no entry takes settings, a plain dictionary of functions will do. If the choice never changes, call the function by its name.

**Check yourself:** (1) What does the registry give you that an `if`/`elif` chain does not? (2) What happens with `{"name": "any", "k": 2}`?

<details><summary>Answers</summary>

(1) The valid names as data, and new entries without editing the lookup. (2) The factory for `any` takes no arguments, so building raises a `TypeError`, and the mistake shows before any work has started.

</details>

### 5. Adapter and callbacks

**Adapter.** The problem: an object does what you need under another method name or with other types, and you cannot or should not edit it. Put a thin layer around it that offers the interface your code expects. The two classes below stand for libraries from two authors.

```python
class KeywordLib:                    # pretend library code: do not edit
    def score(self, text):
        return 0.9 if "prize" in text.lower() else 0.2

class LengthLib:                     # another author, other conventions
    def classify_batch(self, texts):
        return [1 if len(text) > 20 else 0 for text in texts]

def keyword_predict(texts):
    library = KeywordLib()
    return ["spam" if library.score(t) >= 0.5 else "ham" for t in texts]

def length_predict(texts):
    return ["spam" if flag else "ham" for flag in LengthLib().classify_batch(texts)]

texts = ["Claim your PRIZE today", "shall we have lunch at noon?"]
print(keyword_predict(texts))
print(length_predict(texts))
```

```text
['spam', 'ham']
['spam', 'spam']
```

Both now take texts and return labels, so calling code can use either. A function is enough for a single call. Use a class when the adapter holds settings or must offer several methods. If you own both sides, rename the method and skip the adapter.

**Observer, or callbacks.** The problem: a loop reaches moments that other code cares about, such as the end of each epoch (one full pass over the training data). The loop accepts a list of functions and calls them without knowing what they do. A function handed over to be called later is a **callback**, and letting objects sign up to hear about events is called the **observer** pattern.

```python
def train(losses, callbacks=()):
    for epoch, loss in enumerate(losses, start=1):   # each item plays an epoch
        answers = [callback(epoch, loss) for callback in callbacks]
        if any(answers):                             # one True asks to stop
            return epoch
    return len(losses)

def log(epoch, loss):
    print(f"epoch {epoch}: loss {loss:.2f}")

class EarlyStopping:
    def __init__(self, patience, min_delta=0.0):
        self.patience, self.min_delta = patience, min_delta
        self.best, self.waited = float("inf"), 0

    def __call__(self, epoch, loss):
        if loss < self.best - self.min_delta:        # a real improvement
            self.best, self.waited = loss, 0
        else:
            self.waited += 1
        return self.waited >= self.patience

stopped = train([0.90, 0.60, 0.62, 0.40], [log, EarlyStopping(patience=1)])
print("stopped after epoch", stopped)
```

```text
epoch 1: loss 0.90
epoch 2: loss 0.60
epoch 3: loss 0.62
stopped after epoch 3
```

**Early stopping** ends training when the loss has not improved for `patience` epochs. It is a class because it remembers between calls. The loop builds the whole list of answers so that every callback runs, since `any` over a generator stops at the first `True`. If only one thing will ever happen at that moment, call it directly, which is easier to follow.

**Check yourself:** (1) Which function knows about both `score` and `"spam"`? (2) You pass the same `EarlyStopping` object to a second run. What goes wrong?

<details><summary>Answers</summary>

(1) `keyword_predict`. (2) It still holds `best` and `waited` from the first run, so it may stop at once. Build a new one for each run.

</details>

### 6. Decorators, template method and singleton

Functions are values: you can pass them to functions and return them. A **decorator** takes a function and returns a function, usually a **wrapper** that does something extra around the original call. The line `@announce` above `def shout` means `shout = announce(shout)`.

```python
from functools import wraps

def announce(function):
    @wraps(function)
    def wrapper(*args, **kwargs):
        print(f"calling {function.__name__} with {args}")
        return function(*args, **kwargs)
    return wrapper

@announce
def shout(text):
    """Return the text in capitals."""
    return text.upper()

print(shout("spam"))
print(shout.__name__, "|", shout.__doc__)
```

```text
calling shout with ('spam',)
SPAM
shout | Return the text in capitals.
```

`wrapper` can still use `function` after `announce` has returned, because an inner function keeps access to the variables around it (a **closure**). `*args, **kwargs` passes any arguments through. The name `shout` now points at `wrapper`, so without [`functools.wraps`](https://docs.python.org/3/library/functools.html#functools.wraps) the last line would print `wrapper | None`: `wraps` copies the name and docstring over.

A decorator with settings, such as `@repeat(3)`, is one level deeper: `repeat(3)` runs first and returns the decorator. The "decorator" pattern in the book is a relative, which wraps an object in another with the same interface. Skip a decorator when the reader needs to see the extra step where the function is called.

A **pipeline** passes data through a list of steps, like the [cleaners in the word counter](../object-oriented-programming/README.md#8-composition), and **template method** is its inheritance relative: a parent's method calls the steps in a fixed order and subclasses fill them in. Passing functions is usually shorter.

A **singleton** is a class with only one instance. You rarely need to write one in Python: a module is normally loaded once, so an object created at module level is already shared. Be careful with that too for stores and settings. Code that reaches for a shared object has a dependency its parameters do not show, and one test can leave changes behind for the next. Create the object in `main` and pass it in.

**Check yourself:** (1) A wrapper calls `function(*args)` but has no `return`. What do callers get? (2) Why is a global list of saved scores awkward to test?

<details><summary>Answers</summary>

(1) Always `None`. (2) Scores from earlier tests are still in it, so the result depends on which tests ran before.

</details>

### 7. Designing a small system without overdoing it

Start from sentences: "A learner reviews flashcards that are due today. A correct answer doubles the wait before the next review, a wrong one resets it to one day. Cards survive between sessions." The **nouns** are candidates for data and the **verbs** for functions, though not every noun needs a class. Give each part one responsibility, ask what is likely to change, and choose the data structures early, because the functions follow from them.

```mermaid
flowchart TD
    main --> screen["ask and show"] & store["load and save cards"] & review["review: the scheduling rule"]
    store & review --> Card
```

*The scheduling rule knows nothing about files or screens.*

```python
from dataclasses import replace
from datetime import timedelta

@dataclass(frozen=True)
class Card:
    question: str
    due: date
    wait_days: int = 1

def review(card, correct, today):
    days = card.wait_days * 2 if correct else 1
    return replace(card, wait_days=days, due=today + timedelta(days=days))

card = review(Card("capital of Peru?", date(2030, 3, 1)), True, date(2030, 3, 1))
print(card.wait_days, card.due)
```

```text
2 2030-03-03
```

When a choice has real alternatives, write a **decision record**, a short file kept with the code. This layout follows Michael Nygard's, with a heading added for alternatives. If you later change your mind, write a new record and mark the old one as superseded.

```markdown
# 1. Store cards in one JSON file (accepted)
Context: one learner, a few hundred cards, no server, editable by hand.
Decision: keep all cards in one JSON file and rewrite it after each session.
Alternatives: CSV (every value comes back as text), a database (more to set up).
Consequences: only loading and saving know the format. Dates become text.
```

Every extra layer is more to read. **YAGNI** ("you aren't gonna need it") says not to build for a need you only imagine, and **KISS** ("keep it simple") says to prefer the plainest thing that works. A `MetricStrategy` base class, an `AccuracyStrategy` and a `MetricFactory` that together compute what `accuracy(results)` computes are overdesign. A common habit is to wait for the second or third real case before adding an abstraction, so that you can see which parts vary. This is judgement: a seam that costs one parameter, such as passing in the store, often pays off at once.

**Check yourself:** (1) Which part changes if a correct answer should triple the wait? (2) Someone may one day send XML instead of CSV. What do you do now?

<details><summary>Answers</summary>

(1) `review` alone. (2) Keep the format inside `parse` and build nothing else.

</details>

## Mini-project: an experiment runner

The job fits one number `w` so that `w * x` predicts `y`, by [gradient descent](../../math/calculus-and-optimization/gradient-descent-and-its-variants/README.md): it nudges `w` again and again in the direction that lowers the squared error. The data source, the metric, the result store and the callbacks must each be swappable from a config dictionary. A source is a function that returns `(xs, ys)`, a store is anything with `append`, and the core, `run_experiment`, only calls what it is given.

```python
import random

def line_data(slope, n=40, seed=0):
    def load():
        rng = random.Random(seed)
        xs = [rng.uniform(0, 1) for _ in range(n)]
        return xs, [slope * x + rng.gauss(0, 0.1) for x in xs]
    return load

def fixed_data(xs, ys):
    return lambda: (xs, ys)

def mae(guesses, truths):        # mean absolute error
    return sum(abs(g - t) for g, t in zip(guesses, truths)) / len(truths)

def mse(guesses, truths):        # mean squared error
    return sum((g - t) ** 2 for g, t in zip(guesses, truths)) / len(truths)

class PrintStore:
    def append(self, record):
        print("saved:", record)

def log_every(step):             # builds a callback around log
    def callback(epoch, score):
        if epoch % step == 0:
            log(epoch, score)
    return callback

def run_experiment(source, metric, store, callbacks, lr, epochs=100):
    xs, ys = source()
    w = 0.0
    for epoch in range(1, epochs + 1):
        gradient = sum(2 * (w * x - y) * x for x, y in zip(xs, ys)) / len(xs)
        w -= lr * gradient
        score = metric([w * x for x in xs], ys)
        if any([callback(epoch, score) for callback in callbacks]):
            break
    store.append({"w": round(w, 3), "score": round(score, 4), "epochs": epoch})
```

The registries and the composition root reuse `build` from section 4, and `log` and `EarlyStopping` from section 5.

```python
SOURCES = {"line": line_data, "fixed": fixed_data}
SCORES = {"mae": lambda: mae, "mse": lambda: mse}
STORES = {"memory": list, "print": PrintStore}
CALLBACKS = {"log": log_every, "early_stop": EarlyStopping}

def run_from_config(config):
    store = build(STORES, config["store"])
    run_experiment(build(SOURCES, config["source"]),
                   build(SCORES, config["metric"]), store,
                   [build(CALLBACKS, c) for c in config["callbacks"]],
                   lr=config["lr"])
    return store

stop = {"name": "early_stop", "patience": 3, "min_delta": 1e-4}
first = {"source": {"name": "line", "slope": 3.0}, "metric": {"name": "mse"},
         "store": {"name": "memory"}, "lr": 0.5,
         "callbacks": [{"name": "log", "step": 4}, stop]}
print(run_from_config(first))
typed = {"name": "fixed", "xs": [1, 2, 3], "ys": [2.1, 3.9, 6.2]}
_ = run_from_config(first | {"source": typed, "metric": {"name": "mae"}, "lr": 0.05,
                             "store": {"name": "print"}, "callbacks": [stop]})
```

```text
epoch 4: loss 0.06
epoch 8: loss 0.01
epoch 12: loss 0.01
[{'w': 3.0, 'score': 0.0105, 'epochs': 13}]
saved: {'w': 2.036, 'score': 0.1095, 'epochs': 19}
```

A new metric is one function and one entry in `SCORES`, and the runner is not edited. These scores are measured on the training data to keep the example short. A real comparison uses [held-out data](../../machine-learning/knn-and-model-evaluation/README.md).

## Common mistakes

- **Reaching for globals.** A function that reads a module-level store or config hides a dependency.
- **A registry with a leftover `if`.** If the core still names particular classes, adding one means editing the core.
- **A decorator without `return` or `wraps`.** Results become `None`, or functions lose their names.

## Why this matters for AI/ML

A registry turns `"optimizer": "adam"` in a config file into an object. [Keras](https://keras.io/api/optimizers/), a deep-learning library, lets you pass an optimizer to `compile` by such a string, which gives it default settings. Keras also runs callbacks during `fit`: you [subclass `keras.callbacks.Callback`](https://keras.io/guides/writing_your_own_callbacks/), define methods such as `on_epoch_end(self, epoch, logs=None)` and pass a list as `callbacks=`. A callback stops a run by setting `self.model.stop_training = True`, where the loop above reads a return value. An adapter helps when you compare models from two libraries through one `predict` interface.

**Features** are the numbers computed from raw input for a model. If the training script and the live application compute them with separate code, the two can drift apart, and the model gets input unlike what it learned from. This is one cause of **training-serving skew**. Google's [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml) advises reusing code between the two (Rule 32), for instance a pure feature module that both import.

### Caching expensive features

[`functools.lru_cache`](https://docs.python.org/3/library/functools.html#functools.lru_cache) is a ready-made decorator that remembers results by argument.

```python
from functools import lru_cache

@lru_cache(maxsize=1000)
def features(text):
    print("computing")
    return [len(text), text.count("!")]

first = features("win now!")
first.append(999)                      # edits the cached list itself
print(features("win now!"))
print(features.cache_info())
```

```text
computing
[8, 1, 999]
CacheInfo(hits=1, misses=1, maxsize=1000, currsize=1)
```

Every hit returns the same object, so return a tuple when callers might change it. Arguments must be hashable, so a list argument raises a `TypeError`. The cache holds arguments and results in memory: `maxsize` defaults to 128, and `maxsize=None` lets it grow without limit. If the function reads a file that changes, old answers stay until you call `features.cache_clear()`.

## Summary

Design decides which part knows what, so that likely changes touch few places. Keep coupling low and cohesion high, keep calculations pure, and pass collaborators in from one place. Strategy, registry, adapter, callback and decorator are often a few lines of Python, and they can wait until a real need appears. Write down the decisions that had alternatives.

## Further reading

Chapter pointers and free links are in [resources.md](resources.md).

## Practice

- [Notebook](notebook.ipynb): run each idea and change it.

  | Lesson section | Notebook section |
  |---|---|
  | 1 to 3 | 1. One change, two designs, 2. Injecting a fake store |
  | 4 and 5 | 3. Strategy, 4. Registry, 5. Adapter, 6. Callbacks |
  | 6 and AI/ML | 7. Decorators, 8. `lru_cache` |
  | Mini-project and 7 | 9. Experiment runner, 10. Overdesign |

- [Exercises](exercises/problems.md) (with [solutions](exercises/solutions.md)): eleven problems, easy to harder. In the [assignment](assignment.md) you build a data-quality checker for a shelter's intake records that grows without edits to its core.

---

[← Previous: Testing and Debugging](../testing-and-debugging/README.md) | [Next: Databases and SQL →](../databases-and-sql/README.md)
