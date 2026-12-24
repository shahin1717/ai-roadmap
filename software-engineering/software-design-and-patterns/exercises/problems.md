# Exercises: Software Design and Patterns

Eleven problems, easy to harder. Try each one in a notebook or a `.py` file before you open [solutions.md](solutions.md). Only the standard library is needed.

Back to the [topic](../README.md).

## Change, coupling and layers

**1. Count the places.** A bakery script prints an order summary. Each line of `ORDERS` is `item,quantity,unit_price`.

```python
ORDERS = "bread,2,3.5\ncake,1,18.0\nbun,6,0.8"

def summary(text):
    lines = text.split("\n")
    total = sum(int(row.split(",")[1]) * float(row.split(",")[2]) for row in lines)
    print(f"total: {total:.2f}")
    big = max(lines, key=lambda row: int(row.split(",")[1]) * float(row.split(",")[2]))
    print("largest line:", big.split(",")[0])
```

The till now exports `item;unit_price;quantity`. How many calls to `split` would you have to edit? Rewrite the script so that only one function knows the layout, then write the function for the new layout.

**2. Core and shell.** This function mixes input, rules and output. Split it into a pure function that returns the result and a thin function that reads and prints. Then call the pure function on a list you type yourself.

```python
def step_report(path):
    with open(path, encoding="utf-8") as f:
        steps = [int(line) for line in f]
    goal_days = 0
    for s in steps:
        if s >= 8000:
            goal_days += 1
    print(f"{goal_days} of {len(steps)} days reached the goal")
```

## Patterns

**3. Ticket prices.** A cinema charges by a rule: `full` price, `student` (20 percent off) or `tuesday` (half price). Write each rule as a function from a price to a price, and `checkout(prices, rule)` that returns the total. Show all three on `[10.0, 12.0]`.

**4. Cleaners by name.** A config gives a list of text cleaning steps, such as `["strip", "lower", "squeeze"]` (`squeeze` turns runs of spaces into one). Write a registry from names to functions and a `make_cleaner(names)` that returns one function applying the steps in order. An unknown name must raise a `ValueError` that lists the valid names, when the cleaner is built and not when it is used.

**5. A fake clock.** `greeting()` returns `Good morning` before 12:00 and `Good afternoon` otherwise, by calling `datetime.now()` itself. Change it so that the time can be injected, keep the simple call working, and check both answers without waiting for the right time of day.

**6. Two thermometers.** You may not edit these classes. Write adapters so that both offer `celsius()`, then print the average of the two readings. Celsius is `(f - 32) * 5 / 9`.

```python
class OldSensor:
    def read_fahrenheit(self):
        return 68.0

class NewSensor:
    def measure(self):
        return {"unit": "C", "value": 22.0}
```

## Decorators and callbacks

**7. Count the calls.** Write a decorator `counted` that adds an attribute `calls` to the function it returns, increased on every call. The function must keep its name and docstring.

**8. A stale cache.** Explain the second line of output, then fix the design. Keep a cache.

```python
from functools import lru_cache

PRICES = {"tea": 2.0}

@lru_cache
def cost(item, count):
    return PRICES[item] * count

print(cost("tea", 3))
PRICES["tea"] = 2.5
print(cost("tea", 3))
```

**9. Try again.** Write `retry(times)`, a decorator factory. The wrapped function is called until it succeeds or has failed `times` times with a `ConnectionError`, and the last error is passed on. Other errors must not be retried. Test it with a function that fails twice and then returns `"ok"`.

**10. A spending limit.** `process(items, callbacks)` handles items that each have a cost. After each item it calls every callback with `(index, cost)` and stops when one returns `True`. Write `process`, a callback `Budget(limit)` that asks to stop when the total cost reaches the limit, and a callback that records the indexes seen. Run it on the costs `[4, 3, 5, 2]` with a limit of 10, and return the number of items processed.

## Design

**11. Simplify and decide.** A colleague wrote this to greet people.

```python
class GreetingStrategy:
    def greet(self, name):
        raise NotImplementedError

class EnglishGreeting(GreetingStrategy):
    def greet(self, name):
        return f"Hello, {name}"

class FrenchGreeting(GreetingStrategy):
    def greet(self, name):
        return f"Bonjour, {name}"

class GreetingFactory:
    def create(self, language):
        if language == "en":
            return EnglishGreeting()
        if language == "fr":
            return FrenchGreeting()
        raise ValueError(language)
```

Replace it with something smaller that does the same. Then write a short decision record for your change, including one situation that would make you bring a class back.
