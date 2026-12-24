# Solutions: Software Design and Patterns

Worked answers to the [problems](problems.md). Back to the [topic](../README.md). Your own code can differ and still be right.

## 1. Count the places

There are five calls to `split(",")`: two in the total, two in the `key` function and one in the last line. All of them change, and the indexes 1 and 2 swap. In this version only the parsing function knows the layout.

```python
ORDERS = "bread,2,3.5\ncake,1,18.0\nbun,6,0.8"

def parse(text):
    rows = (line.split(",") for line in text.split("\n"))
    return [(item, int(quantity), float(price)) for item, quantity, price in rows]

def value(order):
    return order[1] * order[2]

def summary(orders):
    total = sum(value(order) for order in orders)
    print(f"total: {total:.2f}")
    print("largest line:", max(orders, key=value)[0])

def parse_new(text):                     # item;unit_price;quantity
    rows = (line.split(";") for line in text.split("\n"))
    return [(item, int(quantity), float(price)) for item, price, quantity in rows]

summary(parse(ORDERS))
summary(parse_new("bread;3.5;2\ncake;18.0;1\nbun;0.8;6"))
```

```text
total: 29.80
largest line: cake
total: 29.80
largest line: cake
```

## 2. Core and shell

```python
def goal_summary(steps, goal=8000):              # pure
    reached = sum(s >= goal for s in steps)
    return f"{reached} of {len(steps)} days reached the goal"

def step_report(path):                           # shell
    with open(path, encoding="utf-8") as f:
        print(goal_summary([int(line) for line in f]))

print(goal_summary([9000, 4000, 8000]))
```

```text
2 of 3 days reached the goal
```

The goal became a parameter too, which costs nothing and lets you try other values.

## 3. Ticket prices

```python
def full(price):
    return price

def student(price):
    return price * 0.8

def tuesday(price):
    return price / 2

def checkout(prices, rule):
    return sum(rule(p) for p in prices)

for rule in [full, student, tuesday]:
    print(f"{rule.__name__}: {checkout([10.0, 12.0], rule):.2f}")
```

```text
full: 22.00
student: 17.60
tuesday: 11.00
```

The rules have no settings and no memory, so functions are enough. Real money code would use whole cents or the `decimal` module instead of floats.

## 4. Cleaners by name

```python
def squeeze(text):
    while "  " in text:
        text = text.replace("  ", " ")
    return text

CLEANERS = {"strip": str.strip, "lower": str.lower, "squeeze": squeeze}

def make_cleaner(names):
    unknown = [n for n in names if n not in CLEANERS]
    if unknown:
        raise ValueError(f"unknown steps {unknown}; choose from {sorted(CLEANERS)}")
    steps = [CLEANERS[n] for n in names]

    def clean(text):
        for step in steps:
            text = step(text)
        return text
    return clean

print(repr(make_cleaner(["strip", "lower", "squeeze"])("  Big    RED  dog ")))
try:
    make_cleaner(["lower", "stemm"])
except ValueError as error:
    print(error)
```

```text
'big red dog'
unknown steps ['stemm']; choose from ['lower', 'squeeze', 'strip']
```

The names are checked before the inner function exists, so a typo in the config stops the program at the start.

## 5. A fake clock

```python
from datetime import datetime

def greeting(now=datetime.now):          # the function itself, not its result
    return "Good morning" if now().hour < 12 else "Good afternoon"

print(greeting(lambda: datetime(2030, 1, 1, 9, 0)))
print(greeting(lambda: datetime(2030, 1, 1, 15, 0)))
```

```text
Good morning
Good afternoon
```

`greeting()` with no argument still uses the real clock. Writing `now=datetime.now()` would freeze the time at which the function was defined.

## 6. Two thermometers

```python
class OldSensor:
    def read_fahrenheit(self):
        return 68.0

class NewSensor:
    def measure(self):
        return {"unit": "C", "value": 22.0}

class OldAdapter:
    def __init__(self, sensor):
        self.sensor = sensor

    def celsius(self):
        return (self.sensor.read_fahrenheit() - 32) * 5 / 9

class NewAdapter:
    def __init__(self, sensor):
        self.sensor = sensor

    def celsius(self):
        reading = self.sensor.measure()
        if reading["unit"] != "C":
            raise ValueError(f"expected Celsius, got {reading['unit']}")
        return reading["value"]

sensors = [OldAdapter(OldSensor()), NewAdapter(NewSensor())]
print(sum(s.celsius() for s in sensors) / len(sensors))
```

```text
21.0
```

The unit check belongs in the adapter, the one place that knows the other library's format.

## 7. Count the calls

```python
from functools import wraps

def counted(function):
    @wraps(function)
    def wrapper(*args, **kwargs):
        wrapper.calls += 1
        return function(*args, **kwargs)
    wrapper.calls = 0
    return wrapper

@counted
def double(x):
    """Return twice x."""
    return 2 * x

print(double(2), double(5))
print(double.calls, double.__name__, double.__doc__)
```

```text
4 10
2 double Return twice x.
```

Functions are objects and can carry attributes. `wrapper.calls` must be set after `wrapper` exists and before the first call.

## 8. A stale cache

`lru_cache` remembers results by the arguments alone. The price is not an argument, so `("tea", 3)` is found in the cache and the old 6.0 comes back. The function depends on something hidden. Pass the price in, and it becomes part of the key.

```python
from functools import lru_cache

PRICES = {"tea": 2.0}

@lru_cache
def cost_at(price, count):
    return price * count

def cost(item, count, prices=PRICES):
    return cost_at(prices[item], count)

print(cost("tea", 3))
PRICES["tea"] = 2.5
print(cost("tea", 3))
```

```text
6.0
7.5
```

Calling `cache_clear()` after every price change also works, but only if nobody ever forgets it. A multiplication is far too cheap to be worth caching; the pattern matters for slow functions. The bare `@lru_cache` form needs Python 3.8 or newer.

## 9. Try again

```python
from functools import wraps

def retry(times):
    def decorate(function):
        @wraps(function)
        def wrapper(*args, **kwargs):
            for attempt in range(1, times + 1):
                try:
                    return function(*args, **kwargs)
                except ConnectionError:
                    print(f"attempt {attempt} failed")
                    if attempt == times:
                        raise
        return wrapper
    return decorate

failures = [ConnectionError(), ConnectionError()]

@retry(3)
def fetch():
    if failures:
        raise failures.pop()
    return "ok"

print(fetch())
```

```text
attempt 1 failed
attempt 2 failed
ok
```

`raise` with nothing after it passes the current error on. Only `ConnectionError` is caught, so a typo in `function` shows up at once. Real code would also wait between attempts, and would retry only actions that are safe to repeat.

## 10. A spending limit

```python
def process(costs, callbacks):
    done = 0
    for index, cost in enumerate(costs):
        done += 1
        answers = [callback(index, cost) for callback in callbacks]
        if any(answers):
            break
    return done

class Budget:
    def __init__(self, limit):
        self.limit, self.spent = limit, 0

    def __call__(self, index, cost):
        self.spent += cost
        return self.spent >= self.limit

seen = []

def remember(index, cost):
    seen.append(index)

budget = Budget(10)
print(process([4, 3, 5, 2], [budget, remember]), budget.spent, seen)
```

```text
3 12 [0, 1, 2]
```

The limit is checked after an item is paid for, so the total can pass it. If it must never be passed, the loop has to ask before doing the work, which is a different interface. `remember` returns `None`, which counts as "do not stop".

## 11. Simplify and decide

```python
GREETINGS = {"en": "Hello", "fr": "Bonjour"}

def greet(name, language):
    if language not in GREETINGS:
        raise ValueError(f"unknown language {language!r}; choose from {sorted(GREETINGS)}")
    return f"{GREETINGS[language]}, {name}"

print(greet("Ada", "fr"))
```

```text
Bonjour, Ada
```

The two classes differed only in one word, and one word is data.

One possible record:

```markdown
# 2. Keep greetings in a dictionary (accepted)
Context: two languages that differ in one word.
Decision: a dictionary from language code to word, and one function.
Alternatives: a class per language (much more code for the same result).
Consequences: a new language is one entry. A language that needs other word
order or titles will not fit, and then each language should become a function.
```

A class would be justified if a greeting had to keep settings or memory between calls, such as a count of visits.
