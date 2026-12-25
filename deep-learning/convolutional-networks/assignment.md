# Assignment: Read the Marks on the Crates

A warehouse paints one of four marks on each crate: a tee, an ell, a plus or a cup. A camera above the belt takes a 32 by 32 grayscale picture. During setup the crates were placed carefully, so in the training pictures every mark is near the middle. In daily use they will not be. Your job is to build a small network that still reads them. Plan on two to three hours. You need NumPy, PyTorch and Matplotlib. Back to the [topic](README.md).

## The data

The data are invented. Save this as `crates.py`.

```python
import numpy as np

MARKS = ["tee", "ell", "plus", "cup"]
SIZE = 32
STROKES = {   # line pieces in units of the mark's half-size, (x, y) with y pointing down
    "tee": [((-1, -1), (1, -1)), ((0, -1), (0, 1))],
    "ell": [((-1, -1), (-1, 1)), ((-1, 1), (1, 1))],
    "plus": [((-1, 0), (1, 0)), ((0, -1), (0, 1))],
    "cup": [((-1, -1), (-1, 1)), ((-1, 1), (1, 1)), ((1, 1), (1, -1))],
}


def draw_mark(kind, rng, shift):
    y, x = np.mgrid[0:SIZE, 0:SIZE] - (SIZE - 1) / 2
    x = x - rng.uniform(-shift, shift)
    y = y - rng.uniform(-shift, shift)
    angle = rng.uniform(-0.25, 0.25)                       # radians
    half = rng.uniform(4.0, 6.0)                           # half-size in pixels
    u = (np.cos(angle) * x + np.sin(angle) * y) / half
    v = (-np.sin(angle) * x + np.cos(angle) * y) / half
    distance = np.full((SIZE, SIZE), np.inf)
    for (ax, ay), (bx, by) in STROKES[kind]:
        dx, dy = bx - ax, by - ay
        t = np.clip(((u - ax) * dx + (v - ay) * dy) / (dx**2 + dy**2), 0, 1)
        distance = np.minimum(distance, half * np.hypot(u - ax - t * dx, v - ay - t * dy))
    paint = np.clip(rng.uniform(0.6, 1.2) + 0.5 - distance, 0, 1) * rng.uniform(0.6, 1.0)
    paint = paint * (rng.random(paint.shape) > 0.05)       # flaked paint
    return np.clip(paint + rng.normal(0, 0.12, paint.shape), 0, 1)


def make_crates(n, seed, shift=2.0):
    """Return images (n, 1, 32, 32) in [0, 1] as float32, and labels 0 to 3."""
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, len(MARKS), n)
    images = np.stack([draw_mark(MARKS[k], rng, shift) for k in labels])
    return images[:, None].astype(np.float32), labels
```

Your training data are `make_crates(2000, seed=7)`. For validation, use `make_crates(500, seed=11)` (placed as in training) and `make_crates(500, seed=12, shift=9)` (moved). Make all your choices with these. The checker draws two other sets, which are your test sets.

## Tasks

1. **Shapes first.** Write `conv_out(h_in, k, stride, padding, dilation)`, which returns the output height of a convolution.
2. **Look.** Show a few pictures of each mark from both validation sets.
3. **Baselines.** Report validation accuracy, placed and moved, for (a) picking the class whose average training picture is closest, and (b) a fully connected network with at most 10000 parameters.
4. **Your CNN.** Design a network with at most 10000 parameters. Before training, write a table with the output shape and parameter count of every layer. Check it in code.
5. **The head matters.** Train two versions that differ only after the last convolution: one that flattens the maps into a linear layer, one with global pooling. Compare them on both validation sets and explain.
6. **Receptive field.** Compute it for your last convolution. The marks are about 10 to 15 pixels across. How does your field compare?
7. **Look inside.** Set first-layer channels to zero one at a time and report the validation accuracy each time. Say what you can conclude and what you cannot.
8. **A limit.** Turn the placed validation images by a quarter turn with `torch.rot90(images, 1, dims=(2, 3))` and report the accuracy. Explain the result, and say what you would do if crates could arrive turned.

## The checker

Put your final solution in `model.py`. It must define two functions:

```python
def conv_out(h_in, k, stride, padding, dilation):
    """Output height of a convolution."""


def fit(images, labels, seed):
    """Build and train a network. images: float tensor (n, 1, 32, 32), labels: integer tensor (n,).
    Return an nn.Module that maps (m, 1, 32, 32) to logits of shape (m, 4)."""
```

The checker calls `torch.manual_seed(seed)` before each `fit`. Use `seed` for anything else that is random. Save this as `check.py` in the same folder and run `python check.py`. It trains your network three times and judges the **median** of the three scores, so that one unlucky run does not decide the result.

```python
import numpy as np
import torch

from crates import make_crates
from model import conv_out, fit

SEEDS = (0, 1, 2)
CASES = {  # (h_in, k, stride, padding, dilation): output height
    (32, 3, 1, 1, 1): 32, (32, 3, 1, 0, 1): 30, (32, 5, 2, 2, 1): 16, (8, 3, 2, 0, 1): 3,
    (16, 3, 1, 2, 2): 16, (16, 3, 1, 0, 3): 10, (28, 7, 3, 1, 1): 8,
}
for case, expected in CASES.items():
    if conv_out(*case) != expected:
        raise SystemExit(f"FAIL: conv_out{case} returned {conv_out(*case)}, expected {expected}")


def tensors(n, seed, shift=2.0):
    images, labels = make_crates(n, seed, shift)
    return torch.from_numpy(images), torch.from_numpy(labels)


train_x, train_y = tensors(2000, seed=7)
test_sets = [tensors(1000, seed=100), tensors(1000, seed=200, shift=9.0)]

results = []
for seed in SEEDS:
    torch.manual_seed(seed)
    try:
        model = fit(train_x.clone(), train_y.clone(), seed).eval()
        with torch.no_grad():
            outputs = [model(images) for images, _ in test_sets]
    except RuntimeError as error:
        raise SystemExit(f"FAIL: your network raised an error: {error}")
    size = sum(q.numel() for q in model.parameters())
    if size > 10_000:
        raise SystemExit(f"FAIL: {size} parameters, the limit is 10000")
    if any(out.shape != (1000, 4) for out in outputs):
        raise SystemExit(f"FAIL: expected logits of shape (1000, 4), got {tuple(outputs[0].shape)}")
    scores = [(out.argmax(dim=1) == labels).float().mean().item()
              for out, (_, labels) in zip(outputs, test_sets)]
    results.append(scores)
    print(f"seed {seed}: {size} parameters, placed {scores[0]:.3f}, moved {scores[1]:.3f}")

placed, moved = np.median(results, axis=0)
print(f"median: placed {placed:.3f}, moved {moved:.3f}")
if placed >= 0.95 and moved >= 0.90:
    print("PASS")
else:
    print("FAIL: the targets are 0.95 placed and 0.90 moved")
```

The targets are a median accuracy of **0.95 on placed marks** and **0.90 on moved marks**. A network that reads placed marks well and fails on moved ones has learned where the paint was in training. If one of the three runs sits near 0.25, which is guessing, training broke down in that run. A lower learning rate or batch normalization usually helps.

## What to hand in

`model.py`, the checker's output, and a short notebook or report with your layer table, the comparisons from tasks 3 and 5, and your answers to tasks 6 to 8.
