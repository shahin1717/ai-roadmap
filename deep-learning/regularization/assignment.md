# Assignment: Two calls in the night

A recorder in a wetland picks up two kinds of animal call. Both last about as long and are about as loud. One starts sharply and fades away (label 0). The other swells and stops sharply (label 1). Each recording is 64 readings of loudness above the background, and the call can start at many different moments. Someone has labelled **200** of them by listening. Your task is to train a small fully connected network that labels new recordings well. All the data is invented. Back to the [topic](README.md).

You need PyTorch and about an hour or two. Each training run takes seconds on a CPU.

## Setup

Make a new folder. Save this as `calls_data.py`.

```python
import numpy as np
import torch


def make_calls(n, seed):
    """Invented data: the loudness of one animal call over 64 time steps."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    X = 0.2 * rng.standard_normal((n, 64))
    fade = np.exp(-np.arange(20) / 6)
    for i in range(n):
        start = rng.integers(0, 45)
        shape = fade if y[i] == 0 else fade[::-1]
        X[i, start:start + 20] += rng.uniform(0.6, 1.6) * shape
    return torch.tensor(X, dtype=torch.float32), torch.tensor(y)
```

Your training data is `make_calls(200, seed=7)`. Use only these 200 recordings to train and to choose settings. Do not call `make_calls` for more training data.

## Steps

1. **Look.** Plot a few recordings of each class. Which changes to a recording would leave its label alone? Which would not?
2. **Split.** Hold back 40 of the 200 as a validation set, before you do anything else to the data.
3. **Baseline.** Train a network with two hidden layers and no regularization. Record training and validation accuracy. The gap tells you which kind of problem you have.
4. **One change at a time.** Try at least four of weight decay, dropout, early stopping, label smoothing, normalization layers and augmentation. Keep a small table with one line per run: what changed, training accuracy, validation accuracy. Use at least three seeds for the runs you plan to keep.
5. **Deliver.** Save your best recipe as `model.py` with one function:

```python
def train_model(X, y, seed):
    """Train on X of shape (n, 64) and labels y of shape (n,).
    Return a model that is ready to predict: model(X_new) gives logits of shape (len(X_new), 2)."""
```

Inside it you may split `X` for early stopping. Set `torch.manual_seed(seed)` so that runs can be repeated.

## Check

Save this as `check.py` next to the other two files and run `python check.py`. It trains your model with three seeds and scores each one on 4000 new recordings. It also checks that a recording gets the same answer no matter how often you ask and what else is in the call. Treat those new recordings as the test set: do not tune your recipe against them.

```python
import time

import torch

from calls_data import make_calls
from model import train_model

X, y = make_calls(200, seed=7)
X_new, y_new = make_calls(4000, seed=2024)

accuracies, consistent = [], True
for seed in [0, 1, 2]:
    start = time.perf_counter()
    model = train_model(X.clone(), y.clone(), seed)
    seconds = time.perf_counter() - start
    with torch.no_grad():
        together = model(X_new)
        try:
            again = model(X_new)
            alone = torch.cat([model(X_new[i:i + 1]) for i in range(20)])
            same = torch.allclose(together, again, atol=1e-3) and torch.allclose(together[:20], alone, atol=1e-3)
        except ValueError as error:
            print("predicting one recording failed:", error)
            same = False
    consistent = consistent and same
    accuracies.append((together.argmax(1) == y_new).float().mean().item())
    print(f"seed {seed}: accuracy {accuracies[-1]:.3f}   same answer every time: {same}   trained in {seconds:.0f} s")

if not consistent:
    print("not yet: the answer for a recording depends on the call or on its neighbours. Is the model in eval mode?")
elif min(accuracies) < 0.85:
    print("not yet: at least one seed is below 0.85")
elif sum(accuracies) / len(accuracies) >= 0.92:
    print("sharp: every seed reaches 0.85 and the average reaches 0.92")
else:
    print("pass: every seed reaches 0.85")
```

## What to aim for

| Result | Meaning |
|---|---|
| About 0.70 | A network without the right help |
| `pass` (every seed at least 0.85) | The network uses something true about the calls |
| `sharp` (also an average of at least 0.92) | A well-tuned recipe |

## Write up

In five to ten lines:

- Which change helped most, and why does it make sense for this data?
- Which change did little, and what does that say about the problem?
- How far was your validation accuracy from the checker's accuracy? With 40 validation recordings, how much is one recording worth?

## Stretch goals

- Think of a change to the recordings that would be harmful here. Try it and explain the number you get.
- Train your recipe for three times as many epochs. Does the result change?
- Test-time augmentation: average the probabilities over several altered copies of each new recording.
- The [next topic](../convolutional-networks/README.md) builds position-handling into the network itself. Return here afterwards and compare.
