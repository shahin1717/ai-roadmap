# Assignment: Which Model Should Quote the Print Time?

A makerspace 3D prints parts for its members and wants to tell each of them how long a job will take. You will build a small experiment tracker that checks the data, compares a few models and remembers the results. It takes about 90 minutes and needs only the standard library. Back to the [topic](README.md).

## The data

The data are invented. This function creates them as a list of dictionaries, the way rows often arrive from a file. A few rows are broken on purpose.

```python
import random


def make_rows(seed=3, n=120):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        material = rng.choice(["PLA", "PLA", "PETG"])
        grams = round(rng.uniform(5, 120), 1)
        height = round(rng.uniform(10, 150), 1)
        rate = 2.0 if material == "PLA" else 2.9
        minutes = 8 + rate * grams + 0.2 * height + rng.gauss(0, 6)
        rows.append({"job": f"J{i:03d}", "material": material, "grams": grams,
                     "height_mm": height, "minutes": round(minutes, 1)})
    rows[7]["grams"] = -12.0
    rows[31]["minutes"] = 0.0
    rows[58]["material"] = "ABS"
    rows[90]["height_mm"] = 0.0
    return rows


rows = make_rows()
```

`grams` is the weight of the finished part, `height_mm` its height and `minutes` the time the print took. The formula inside is the "truth", so try not to build it into your models.

## Tasks

1. **A checked record.** Write a frozen dataclass `PrintJob` with the five fields. In `__post_init__`, refuse a material other than PLA or PETG, and any weight, height or time that is not positive. Say which job was refused and why in the error message.
2. **Load the rows.** Turn the rows into `PrintJob` objects. Collect the error messages of the refused rows instead of stopping. Print how many jobs were accepted and each message. Then use the first 80 accepted jobs for training and the rest for testing.
3. **A common interface.** Write an abstract class `Model` with `fit(jobs)`, which returns `self`, and `predict(jobs)`, which returns one number of minutes per job. A model may read the material, weight and height of a job it predicts, and never its `minutes`.
4. **Two simple models.** `MedianModel` always predicts the median training time. `RateModel` learns minutes per gram (total training minutes divided by total training grams) and multiplies it by the weight of each job. Store learned values in attributes ending in an underscore.
5. **A model made of models.** Write `PerMaterial`, a `Model` that holds one separate model for each material. Give its constructor a function or class that builds a new, untrained model, so `PerMaterial(RateModel)` works. `fit` trains each held model on the jobs of its own material, and `predict` sends every job to the right one, keeping the order. If `predict` meets a material that was not in the training jobs, raise a clear error.
6. **The tracker.** Write a frozen dataclass `Result` with a name and an average miss in minutes, and a class `Tracker` that holds results. It needs `run(name, model, train, test)` (train, score, store and return the result), `len`, a `for` loop over results from best to worst, a `best()` method, and a `__repr__` that shows how many results it holds and the best one. Refuse a second result with the same name.
7. **Run it.** Record `MedianModel`, `RateModel` and `PerMaterial(RateModel)`, then print the results from best to worst.
8. **Explain your design.** In five or six sentences: where did you use inheritance, where composition, and why? Which checks live in which class? What would you have to change to add a fourth model?

## What to hand in

A script or notebook that runs top to bottom, followed by your answer to task 8.

## Stretch (optional)

- Add a model that uses both weight and height, in any way you like, and record it in the tracker. Did you need to change `Tracker`?
- Make `Tracker` save its results to a text file and load them again with a `classmethod`.
- A job made from a material you have never seen arrives. Design a fallback for `PerMaterial` using composition, and say why you chose it.
