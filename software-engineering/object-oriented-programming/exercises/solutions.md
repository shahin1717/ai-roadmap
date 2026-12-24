# Solutions: Object-Oriented Programming

Worked answers to the [problems](problems.md). Back to the [topic](../README.md). In the code, `# ->` shows what a line prints. Your own code can differ and still be right.

## 1. Predict the output

```python
class Ticket:
    issued = 0
    status = "open"

    def __init__(self, title):
        Ticket.issued += 1
        self.title = title
        self.number = Ticket.issued

    def close(self):
        self.status = "closed"

first = Ticket("login fails")
second = Ticket("typo on page")
second.close()
print(first.number, second.number, Ticket.issued)   # -> 1 2 2
print(first.status, second.status, Ticket.status)   # -> open closed open
print(vars(first))     # -> {'title': 'login fails', 'number': 1}
print(vars(second))    # -> {'title': 'typo on page', 'number': 2, 'status': 'closed'}
```

`Ticket.issued += 1` names the class, so it changes the class attribute, which is what a shared counter needs. `self.status = "closed"` assigns on one instance only. That is why `second` has a `status` of its own and `first` still reads the class's value.

## 2. A greenhouse sensor

```python
class Sensor:
    def __init__(self, name):
        self.name = name
        self.readings = []

    def add(self, value):
        self.readings.append(value)

    def average(self):
        if not self.readings:
            return None
        return sum(self.readings) / len(self.readings)

air, soil = Sensor("air"), Sensor("soil")
air.add(21.0)
air.add(23.0)
print(air.average(), soil.average())   # -> 22.0 None
print(soil.readings)                   # -> []
```

The list is created inside `__init__`, so each sensor gets a new one.

## 3. Find the bug

The default `[]` is created once, when Python defines `__init__`. Every playlist built without a list shares it, so `yours.songs` already holds `"Blue Road"`. Use `None` as the default and make the list inside.

```python
class Playlist:
    def __init__(self, owner, songs=None):
        self.owner = owner
        self.songs = [] if songs is None else list(songs)

mine = Playlist("Noor")
mine.songs.append("Blue Road")
yours = Playlist("Sam")
print(mine.songs, yours.songs)   # -> ['Blue Road'] []
```

`list(songs)` also copies a list the caller passes in, so later changes to theirs do not reach the playlist.

## 4. A data split

```python
class Split:
    def __init__(self, train_fraction):
        self.train_fraction = train_fraction

    @property
    def train_fraction(self):
        return self._train_fraction

    @train_fraction.setter
    def train_fraction(self, value):
        if not 0 < value < 1:
            raise ValueError(f"train_fraction must be between 0 and 1, got {value}")
        self._train_fraction = value

    @property
    def test_fraction(self):
        return 1 - self.train_fraction

    def sizes(self, n):
        n_train = round(n * self.train_fraction)
        return n_train, n - n_train

split = Split(0.75)
print(split.test_fraction)    # -> 0.25
print(split.sizes(10))        # -> (8, 2)
# split.train_fraction = 1    # raises ValueError: train_fraction must be between 0 and 1, got 1
# split.test_fraction = 0.5   # raises AttributeError
```

Computing the test size as `n - n_train` guarantees the two add up. Rounding both fractions separately might not. `round(7.5)` gives 8, because Python rounds a tie to the even number.

## 5. Visited cells

```python
class Cell:
    def __init__(self, row, col):
        self.row, self.col = row, col

    def __repr__(self):
        return f"Cell({self.row}, {self.col})"

    def __eq__(self, other):
        if not isinstance(other, Cell):
            return NotImplemented
        return (self.row, self.col) == (other.row, other.col)

    def __hash__(self):
        return hash((self.row, self.col))

path = [(0, 0), (0, 1), (1, 1), (0, 1), (0, 0)]
visited = {Cell(r, c) for r, c in path}
print(len(visited), Cell(1, 1) in visited)   # -> 3 True
print(Cell(1, 1))                            # -> Cell(1, 1)
```

A set needs both methods: `__hash__` to find the right place and `__eq__` to confirm the match. `@dataclass(frozen=True)` would write all of this for you.

## 6. Batches

```python
class Batches:
    def __init__(self, items, size):
        if size < 1:
            raise ValueError("size must be at least 1")
        self.items, self.size = list(items), size

    def __len__(self):
        return (len(self.items) + self.size - 1) // self.size

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError("batch index out of range")
        start = index * self.size
        return self.items[start:start + self.size]

batches = Batches(range(10), 4)
print(len(batches), batches[2])   # -> 3 [8, 9]
for batch in batches:
    print(batch)
# -> [0, 1, 2, 3]
# -> [4, 5, 6, 7]
# -> [8, 9]
# Batches([1], 0)                 # raises ValueError: size must be at least 1
```

The `for` loop asks for index 0, 1, 2, and so on, and stops at the first `IndexError`. Without the range check, index 3 would return an empty list and the loop would never end. The expression for `__len__` is division rounded up. This version refuses negative indexes, which is a simplification.

## 7. A run record

```python
from dataclasses import dataclass, replace

@dataclass(frozen=True)
class RunRecord:
    name: str
    lr: float = 0.01
    tags: tuple[str, ...] = ()

    def __post_init__(self):
        if not self.name:
            raise ValueError("name must not be empty")
        if self.lr <= 0:
            raise ValueError(f"lr must be positive, got {self.lr}")

base = RunRecord("baseline", tags=("cpu",))
fast = replace(base, lr=0.1)
print(fast)                     # -> RunRecord(name='baseline', lr=0.1, tags=('cpu',))
print(len({base, fast, RunRecord("baseline", tags=("cpu",))}))   # -> 2
# replace(base, lr=0)           # raises ValueError: lr must be positive, got 0
```

`replace` goes through `__init__`, so the copy is checked too. The set holds two records because the first and third are equal. Frozen records can be hashed here since every field value, including the tuple, is hashable.

## 8. Messages

```python
class Message:
    def __init__(self, text):
        self.text = text

    def render(self):
        return self.text

class Reminder(Message):
    def __init__(self, text, days_left):
        super().__init__(text)
        self.days_left = days_left

    def render(self):
        return f"{super().render()} ({self.days_left} days left)"

def render_all(messages):
    return [message.render() for message in messages]

for line in render_all([Message("Lunch is here"), Reminder("Submit the report", 3)]):
    print(line)
# -> Lunch is here
# -> Submit the report (3 days left)
```

A reminder can be used wherever a message is expected, so inheritance fits. `render_all` does not check which one it has.

## 9. Composition instead of inheritance

Three things vary independently: the separator, how one score is written, and the header. Make each of them a part.

```python
class Report:
    def __init__(self, separator=", ", show=str, header=""):
        self.separator = separator
        self.show = show            # a function from a score to text
        self.header = header

    def render(self, scores):
        return self.header + self.separator.join(self.show(s) for s in scores)

def percent(score):
    return f"{score:.0%}"

scores = [0.91, 0.78]
print(Report().render(scores))                                  # -> 0.91, 0.78
print(Report(show=percent, header="scores: ").render(scores))   # -> scores: 91%, 78%
print(Report(separator=",", show=percent).render(scores))       # -> 91%,78%
```

No subclasses are left. A new way of writing a score is one function.

## 10. A preprocessing chain

```python
from abc import ABC, abstractmethod

class Step(ABC):
    @abstractmethod
    def apply(self, values):
        """Return a new list."""

class Parse(Step):
    def apply(self, values):
        numbers = []
        for text in values:
            try:
                numbers.append(float(text))
            except ValueError:
                pass                      # drop what is not a number
        return numbers

class Clip(Step):
    def __init__(self, low, high):
        self.low, self.high = low, high

    def apply(self, values):
        return [min(max(v, self.low), self.high) for v in values]

class Center(Step):
    def apply(self, values):
        if not values:
            return []
        mean = sum(values) / len(values)
        return [round(v - mean, 2) for v in values]

class Chain(Step):
    def __init__(self, steps):
        self.steps = list(steps)

    def apply(self, values):
        for step in self.steps:
            values = step.apply(values)
        return values

    def __len__(self):
        return len(self.steps)

    def __call__(self, values):
        return self.apply(values)

raw = [" 21.5", "n/a", "19.0 ", "400"]
cleaning = Chain([Parse(), Clip(-20, 60)])
print(cleaning(raw))                      # -> [21.5, 19.0, 60]
full = Chain([cleaning, Center()])
print(len(full), full(raw))               # -> 2 [-12.0, -14.5, 26.5]
# Step()   # raises TypeError: Can't instantiate abstract class Step with abstract method apply
```

`Chain` is a `Step` and holds steps, so a chain can sit inside another one. (`float` ignores spaces around a number, which is why `" 21.5"` parses. It also accepts text such as `"nan"`, so real cleaning code would check for that.) The wording of the last error varies between Python versions.
