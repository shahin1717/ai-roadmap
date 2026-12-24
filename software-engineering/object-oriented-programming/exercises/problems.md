# Exercises: Object-Oriented Programming

Ten problems, easy to harder. Try each one in a notebook or a `.py` file before you open [solutions.md](solutions.md). Only the standard library is needed.

Back to the [topic](../README.md).

## Objects and attributes

**1. Predict the output.** Work it out on paper first, then run it.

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
print(first.number, second.number, Ticket.issued)
print(first.status, second.status, Ticket.status)
print(vars(first))
print(vars(second))
```

**2. A greenhouse sensor.** Write a class `Sensor` with a `name` and its own list of readings. Give it `add(value)` and `average()`, which returns `None` when there are no readings. Make two sensors and show that adding to one leaves the other alone.

**3. Find the bug.** Someone expected the second song list to be empty. Explain what happens and fix it.

```python
class Playlist:
    def __init__(self, owner, songs=[]):
        self.owner = owner
        self.songs = songs

mine = Playlist("Noor")
mine.songs.append("Blue Road")
yours = Playlist("Sam")
print(yours.songs)
```

## Rules and special methods

**4. A data split.** Write a class `Split` that holds `train_fraction`.

- A value that is not strictly between 0 and 1 raises a `ValueError`, both at creation and on later assignment.
- `test_fraction` is a read-only property equal to `1 - train_fraction`.
- `sizes(n)` returns how many of `n` examples go to training and to testing. The two numbers must add up to `n`.

**5. Visited cells.** A robot moves on a grid. Write `Cell(row, col)` with a `__repr__`, and make two cells with the same position count as one in a set. From the path `[(0, 0), (0, 1), (1, 1), (0, 1), (0, 0)]`, build the cells and print how many different ones were visited and whether `Cell(1, 1)` is among them.

**6. Batches.** Write `Batches(items, size)` so that `len(b)` is the number of batches, `b[i]` is batch number `i` (the last may be shorter), and `for batch in b` works. Raise a `ValueError` if `size` is less than 1. Test with 10 items and a size of 4. Hint: a slice that runs past the end of a list gives an empty list, not an error, so think about when your loop will stop.

## Dataclasses, inheritance and composition

**7. A run record.** Make a frozen dataclass `RunRecord` with `name` (text), `lr` (default `0.01`) and `tags` (a tuple of text, empty by default). Use `__post_init__` to refuse an empty name or a learning rate that is not positive. Create a record, make a copy with a different learning rate, and put both in a set.

**8. Messages.** Write `Message(text)` with a method `render()` that returns the text. Write `Reminder(Message)`, which also takes `days_left`, and whose `render()` returns something like `Submit the report (3 days left)`. Use `super()` in both `__init__` and `render`. Then write a function that renders a mixed list of both.

**9. Replace inheritance with composition.** These classes format a list of scores. A user now wants a header **and** percentages, and another wants CSV with percentages. Rewrite the design so that one class covers all the combinations.

```python
class Report:
    def render(self, scores):
        return ", ".join(str(s) for s in scores)

class CsvReport(Report):
    def render(self, scores):
        return ",".join(str(s) for s in scores)

class PercentReport(Report):
    def render(self, scores):
        return ", ".join(f"{s:.0%}" for s in scores)

class HeaderReport(Report):
    def render(self, scores):
        return "scores: " + super().render(scores)
```

**10. A preprocessing chain.** Sensor values arrive as text, such as `[" 21.5", "n/a", "19.0 ", "400"]`.

- Write an abstract class `Step` with one abstract method `apply(values)` that returns a new list.
- Write `Parse` (turn text into floats and drop what cannot be converted), `Clip(low, high)` (limit each value to that range) and `Center` (subtract the mean).
- Write `Chain(steps)`, which is itself a `Step` and applies its steps in order. Give it `__len__` and `__call__`.
- Show that `Step()` cannot be created, and that a chain can contain another chain.
