# Assignment: Rescue the Grading Script

A sawmill wants its planks graded A, B or C from the readings of a scanner. A colleague wrote the training script. It runs to the end and prints numbers, but the model is no better than guessing. Find out why and repair it. Plan on two to three hours. You need NumPy and PyTorch, and everything runs on a CPU. Back to the [topic](README.md).

## The files

Put the three files in one folder. The data are invented. Save this as `planks.py` and leave it unchanged. The function contains the rule that made the grades, so try not to study it until you have finished.

```python
import numpy as np

NAMES = ["length_cm", "width_mm", "thickness_mm", "moisture_pct", "density_kg_m3",
         "knots", "largest_knot_mm", "slope_mm_m", "warp_mm", "colour"]
GRADES = ["A", "B", "C"]


def make_planks(n, seed):
    """Scanner readings (n by 10) and grades (0, 1, 2), exported one grade after another."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, 10))
    fault = (np.abs(z[:, 0]) + 1.2 * np.maximum(-z[:, 3], 0) + 0.9 * z[:, 5] + np.tanh(2 * z[:, 6]) * z[:, 7]
             + 0.7 * z[:, 1] * z[:, 2] + 0.5 * z[:, 4] ** 2 + 0.3 * rng.standard_normal(n))
    grade = np.digitize(fault, [0.95, 2.48])
    centre = np.array([360, 150, 38, 16, 480, 6, 18, 40, 8, 60])
    spread = np.array([25, 4, 0.8, 2.5, 45, 2, 6, 12, 3, 5])
    X = (centre + spread * z).astype(np.float32)
    order = np.argsort(grade, kind="stable")
    return X[order], grade[order].astype(np.int64)
```

Each plank has 10 readings (see `NAMES`) and a grade 0, 1 or 2, for A, B and C, with about a third of the planks in each. As the docstring says, the export lists one grade after another.

Save this as `train.py`. This is the file you repair.

```python
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from planks import make_planks

EPOCHS = 30
BATCH = 64


def build_model():
    model = nn.Sequential(nn.Linear(10, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(),
                          nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 3))
    for layer in model:
        if isinstance(layer, nn.Linear):
            nn.init.normal_(layer.weight, mean=0.0, std=1.0)
            nn.init.zeros_(layer.bias)
    return model


def fit(X_train, y_train, seed):
    """Train on raw scanner readings. Return (predict, log)."""
    torch.manual_seed(seed)
    X = torch.tensor(X_train)
    y = torch.tensor(y_train)
    loader = DataLoader(TensorDataset(X, y), batch_size=BATCH, shuffle=False)
    model = build_model()
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.SGD(model.parameters(), lr=1.0, momentum=0.9)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    log = {"loss": [], "lr": []}                  # one entry per step, keep these
    for epoch in range(EPOCHS):
        for xb, yb in loader:
            sched.step()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            log["lr"].append(opt.param_groups[0]["lr"])
            opt.step()
            log["loss"].append(loss.item())

    def predict(X_new):
        """Raw scanner readings in, grades (0, 1, 2) out."""
        with torch.no_grad():
            return model(torch.tensor(X_new)).argmax(1).numpy()

    return predict, log


if __name__ == "__main__":
    X_train, y_train = make_planks(3000, seed=1)
    X_val, y_val = make_planks(1000, seed=3)
    predict, log = fit(X_train, y_train, seed=0)
    print(f"first loss {log['loss'][0]:.3f}, last loss {log['loss'][-1]:.3f}")
    print(f"validation accuracy {(predict(X_val) == y_val).mean():.3f}")
```

Before any repair, `python train.py` shows a warning from PyTorch and then prints this (your numbers may differ):

```text
first loss 0.000, last loss 212.562
validation accuracy 0.328
```

## Tasks

1. **Look before you touch.** Go through the [debugging routine](README.md#7-a-routine-for-debugging-training): the first loss compared with $\ln 3$, one small batch, the inputs, and the rates recorded in `log["lr"]`. Write down what you see.
2. **Repair.** The script has seven planted faults. Some hide behind others, so a correct fix can leave the output looking just as bad. Change one thing at a time and keep notes: what you suspected, how you tested it, what you changed.
3. **Keep the contract.** Do not change the data, the shape of the network, `EPOCHS`, `BATCH` or the signature of `fit`. Train on every batch, including the small last one. `log` keeps one loss and one rate per step, the rate read just before `opt.step()`. `predict` takes raw readings.
4. **Schedule.** Finish with a learning rate that falls to zero or close to it.
5. **Report.** For each fault give the symptom it causes, how you found it and the fix. Add a plot of the loss per step before and after.

Choose your settings with the validation planks, `make_planks(1000, seed=3)`. The checker's planks play the part of test data, so do not tune against them.

<details><summary>Hints, if the loss still looks wrong after the obvious fixes</summary>

Plot `log["lr"]` for the first few hundred steps and ask what `T_max` counts. Then ask what `p.grad` holds at step 100, and which grades one batch from your loader contains.
</details>

## The checker

Save this as `check.py` in the same folder and run `python check.py`. It calls your `fit` with seeds 0, 1 and 2 and scores 4000 planks that the model has never seen. It takes well under a minute. `python check.py 10` uses seeds 10, 11 and 12, and a sound repair passes with any of them.

```python
import math
import sys
import warnings

import numpy as np

import train
from planks import make_planks

first_seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
X_train, y_train = make_planks(3000, seed=1)
X_new, y_new = make_planks(4000, seed=2)               # planks the model has never seen
steps = 30 * math.ceil(3000 / 64)

failures = []


def check(ok, message):
    if not ok and message not in failures:
        failures.append(message)


for seed in range(first_seed, first_seed + 3):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        predict, log = train.fit(X_train.copy(), y_train.copy(), seed)
    loss, lr = np.array(log["loss"]), np.array(log["lr"])
    predictions = np.asarray(predict(X_new.copy()))
    accuracy = (predictions == y_new).mean()
    print(f"seed {seed}: first loss {loss[0]:.2f}, accuracy on new planks {accuracy:.3f}")

    check(len(loss) == steps and len(lr) == steps, f"budget: expected {steps} steps (30 epochs, batch 64)")
    check(loss[0] < 5.0, "start: the first loss is far above ln 3 = 1.10")
    peak = np.argmax(lr >= 0.999 * lr.max())           # first step at (almost) the top rate
    check(lr[-1] <= 0.1 * lr.max() and np.all(np.diff(lr[peak:]) <= 0.001 * lr.max()),
          "schedule: after its peak the rate must only go down, to a tenth of the peak or less")
    check(not any("before `optimizer.step()`" in str(w.message) for w in caught),
          "order: PyTorch warned about the order of the scheduler and optimizer steps")
    alone = np.concatenate([np.asarray(predict(X_new[i:i + 5].copy())) for i in range(0, 100, 5)])
    check((alone != predictions[:100]).sum() <= 1,
          "predict: a plank's grade changes with the other planks in the batch")
    check(accuracy >= 0.78, "accuracy: below 0.78 on new planks")

for message in failures:
    print("FAIL ", message)
print("All checks passed." if not failures else f"{len(failures)} check(s) failed.")
```

The messages name a symptom and leave the cause to you. A sound repair clears the accuracy mark of 0.78 with room to spare.

## Going further

- Run the [range test](README.md#4-learning-rate-and-schedules) on your repaired model and pick the rate from it.
- Put one fault back at a time. Record which check notices it and what the loss curve looks like.
- Try AdamW with a warm-up, and compare the two over five seeds on the validation planks.
