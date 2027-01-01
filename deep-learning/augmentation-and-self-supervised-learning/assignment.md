# Assignment: Read the marks on harbour posts

Back to the [topic](README.md).

## The task

Posts in a harbour carry a **top mark** that tells boats how to pass. A camera on a patrol boat photographs them, and you want a program that names the mark. There are four kinds:

| Class | Name | Shape |
|---|---|---|
| 0 | cone up | a triangle with its point at the top |
| 1 | cone down | a triangle with its point at the bottom |
| 2 | dome up | a half disc, flat side at the bottom |
| 3 | dome down | a half disc, flat side at the top |

The harbour master has named only 40 pictures, 10 of each kind. The camera has also stored 1500 pictures that nobody has named. All pictures are invented and drawn by the code below.

Your job is to write a training function that reaches **at least 0.68 accuracy** on new pictures, measured as the median of three seeds, and then to find out whether the unlabelled pictures helped.

## Files

Save this as `harbour.py`.

```python
"""Invented pictures of the marks on top of harbour posts."""
import numpy as np
import torch

CLASSES = ["cone up", "cone down", "dome up", "dome down"]

def make_marks(n, seed):
    """Returns pictures (n, 3, 24, 24) with values in [0, 1] and labels 0 to 3."""
    rng = np.random.default_rng(seed)
    labels = rng.permutation(np.arange(n) % 4)              # every class equally often
    paints = np.array([(0.75, 0.12, 0.1), (0.05, 0.4, 0.2), (0.1, 0.1, 0.12), (0.5, 0.25, 0.05)])
    yy, xx = np.mgrid[0:24, 0:24] - 11.5
    images = np.zeros((n, 3, 24, 24), dtype=np.float32)
    for i in range(n):
        sky = rng.uniform(0.45, 0.85) * np.array([0.85, 0.92, 1.0])[:, None, None]
        img = sky + rng.uniform(-0.007, 0.007) * xx + rng.uniform(-0.007, 0.007) * yy
        for _ in range(rng.integers(1, 4)):                          # clouds and gulls
            cx, cy = rng.uniform(-11, 11, 2)
            blob = np.clip(1.5 - np.hypot((xx - cx) / rng.uniform(1, 3), (yy - cy) / rng.uniform(0.7, 1.5)), 0, 1)
            img = img * (1 - blob) + rng.uniform(0.2, 1.0) * blob
        cx, cy = rng.uniform(-5, 5), rng.uniform(-4, 4)              # centre of the mark
        mast = np.clip(1.3 - np.abs(xx - cx - rng.uniform(-0.5, 0.5)), 0, 1)
        img = img * (1 - mast) + rng.uniform(0.1, 0.4) * mast
        width, height = rng.uniform(4.5, 7), rng.uniform(6, 9)       # half width and full height
        u, v = (xx - cx) / width, (yy - cy) / height + 0.5           # v runs from 0 (top) to 1
        if labels[i] % 2 == 1:
            v = 1 - v                                                # "down" marks are upside down
        if labels[i] < 2:
            inside = np.minimum(v - np.abs(u), 1 - v) * min(width, height) * 0.7
        else:
            inside = np.minimum(1 - np.hypot(u, v - 1), 1 - v) * min(width, height)
        cover = np.clip(0.5 + inside, 0, 1)
        paint = paints[rng.integers(0, 4)] + rng.uniform(-0.08, 0.08, 3)
        img = img * (1 - cover) + np.clip(paint, 0, 1)[:, None, None] * cover
        images[i] = np.clip(img + rng.normal(0, 0.05, img.shape), 0, 1)
    return torch.from_numpy(images), torch.from_numpy(labels)
```

Save this as `look.py` and run it to see what you are working with.

```python
import matplotlib.pyplot as plt
from harbour import CLASSES, make_marks

images, labels = make_marks(16, 101)
fig, axes = plt.subplots(2, 8, figsize=(12, 3.6))
for ax, image, label in zip(axes.flat, images, labels):
    ax.imshow(image.permute(1, 2, 0).numpy())
    ax.set_title(CLASSES[label], fontsize=9)
    ax.axis("off")
plt.tight_layout()
plt.show()
```

## What to write

Create `solution.py` with one function.

```python
def fit(unlabelled, images, labels, seed):
    """
    unlabelled: (1500, 3, 24, 24), images: (40, 3, 24, 24), labels: (40,) with values 0 to 3.
    Returns a model: calling model(pictures) on a (n, 3, 24, 24) tensor gives logits (n, 4).
    """
```

Rules:

- Train only on the three tensors passed in. Do not call `make_marks` inside `solution.py`.
- Use `seed` for every random choice, so that a run can be repeated.
- Keep it small: the reference approach trains one seed in seconds on a laptop CPU.

## Steps

1. **Decide which changes keep the label.** For each of these, write one sentence saying whether it is safe for this task: mirroring left to right, mirroring top to bottom, quarter turns, small shifts, small zooms, colour changes, brightness changes.
2. **Make a baseline.** Train a small network on the 40 labelled pictures alone and note its accuracy.
3. **Add augmentation** built from your safe list. Choose its strength without looking at the test pictures, for example by holding out some of the 40.
4. **Use the unlabelled pictures.** Try at least one of: a pretext task or a contrastive objective followed by fine-tuning, or pseudo-labels.
5. **Compare fairly.** Make a table over at least five seeds with the mean, the lowest and the highest accuracy for: the baseline, augmentation alone, an untrained encoder with a linear probe, your method with unlabelled pictures. Give each method a similar amount of tuning.
6. **Write three to five sentences.** Did the unlabelled pictures help, by how much, and how sure are you?

<details><summary>A hint for step 4, if your pretext task puzzles you</summary>

Turn a "cone up" by 180 degrees. What do you get? Some questions about these pictures have no answer, and a network can still learn useful edges while trying. Measure it instead of guessing. If a linear probe on your pretrained features is weak, continue training the encoder on the 40 pictures and compare.
</details>

## Check your solution

Save this as `check.py` next to `harbour.py` and `solution.py`, and run `python check.py`.

```python
"""Trains your model with three seeds and checks the median accuracy on new pictures."""
import sys
import time
import torch
from harbour import make_marks
from solution import fit

TARGET = 0.68

unlabelled = make_marks(1500, 100)[0]
images, labels = make_marks(40, 101)
test_images, test_labels = make_marks(2000, 102)

scores = []
for seed in range(3):
    start = time.time()
    model = fit(unlabelled.clone(), images.clone(), labels.clone(), seed)
    if isinstance(model, torch.nn.Module):
        model.eval()                                  # dropout off, batch norm uses its running values
    with torch.no_grad():
        logits = model(test_images.clone())
    if tuple(logits.shape) != (2000, 4):
        sys.exit(f"FAIL: expected logits of shape (2000, 4), got {tuple(logits.shape)}")
    scores.append((logits.argmax(1) == test_labels).float().mean().item())
    print(f"seed {seed}: accuracy {scores[-1]:.3f}  ({time.time() - start:.0f} s)")

median = sorted(scores)[1]
print(f"median {median:.3f}, target {TARGET}")
if median < TARGET:
    sys.exit("FAIL: check your list of safe augmentations and what your training uses.")
print("PASS")
```

A `PASS` means the model reads new marks well enough. It does not show that the unlabelled pictures helped, because a network with well chosen augmentation can pass without them. Step 5 answers that question.

## Going further

- Lower the labelled set to 20 pictures (5 per class) and repeat your table. Which gap grows?
- Add test-time augmentation with the safe changes only, and measure what it adds.
- Draw a pseudo-label report: how many are kept at each threshold, and how many of those are right. You can check this only because the data is invented.
