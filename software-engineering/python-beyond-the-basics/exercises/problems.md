# Exercises: Python Beyond the Basics

Ten problems, easy to harder. For the first three, write down your answer before running anything. Worked answers are in [solutions.md](solutions.md). Give each problem a real attempt before you open them.

Back to the [topic](../README.md).

## Warm up

**1. Three rows of weights.** Predict the output, then explain it.

```python
weights = [[0.0] * 3] * 2
weights[0][0] = 1.0
print(weights)
```

Rewrite the first line so that only the first row changes.

**2. A tag that will not leave.** Predict the two printed lines, find the bug and fix it.

```python
def tag_run(name, tags=[]):
    tags.append(name)
    return tags

first = tag_run("baseline")
second = tag_run("augmented")
print(first)
print(second)
```

**3. Three annotators.** Three people labelled images. Given the sets of IDs below, use set operations to find the images labelled by all three, by nobody but `ann`, and by at least two people.

```python
ann = {"a1", "a2", "a3", "a5"}
bo = {"a2", "a3", "a4"}
cy = {"a3", "a5", "a6"}
```

## Core

**4. Mean scores.** From `results = {"cat": [0.9, 0.7], "dog": [0.6], "bird": []}`, build a dictionary of the mean score per class with one comprehension. Leave out classes with no scores.

**5. Majority vote.** Three models predict a label for each of four images. Write `vote(predictions)` that takes a list of lists, one per model, and returns the most common label for each image. Use `Counter` and `zip`. Test it on `[["cat", "dog", "dog", "cat"], ["cat", "cat", "dog", "dog"], ["dog", "dog", "dog", "cat"]]`.

**6. Leaderboard.** Sort these `(name, accuracy, size_mb)` tuples by accuracy from high to low. Models with equal accuracy go smaller first. Then print the best name and the list of the other names.

```python
models = [("wide", 0.91, 90), ("tiny", 0.88, 4), ("deep", 0.91, 45), ("base", 0.88, 12)]
```

**7. Running mean.** Write a generator `running_mean(values)` that yields the mean of all values seen so far, after each value. It must work when `values` is itself a generator, and it must not store the values.

## Harder

**8. Coldest and warmest.** Write `summarise(csv_path, json_path)` for a CSV file with the columns `city` and `temp_c`. Skip rows whose temperature is empty. Write JSON that maps each city to its `min` and `max`. Create a small test file yourself in code, including a city name that contains a comma.

**9. A careful config loader.** Write `load_config(path, defaults)`. If the file does not exist, return a copy of `defaults`. If it exists, return the defaults updated with the file's JSON values. If the file is not valid JSON, raise a `ValueError` that names the file and keeps the original error. Show why returning `defaults` itself would be a bug.

**10. A small pipeline.** A file has one loss value per line, with blank lines, `#` comment lines and a few broken entries. Write three generators: `lines(path)` yields useful lines, `parse(lines, bad)` yields floats and appends unreadable lines to `bad`, and `batches(values, size)` yields lists of `size` values, the last possibly shorter. Use them to print the mean of each batch of 3. No step may read the whole file at once.
