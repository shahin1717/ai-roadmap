# Assignment: Read the Care Labels

A second-hand clothing shop sorts donations by the symbols on their care labels: wash, gentle wash, bleach, no bleach, tumble dry and dry clean. A camera takes a 32 by 32 grayscale picture of one symbol. Nobody has time to label thousands of pictures. You get **3 labelled pictures per symbol**, plus a much larger set of other line drawings that cost nothing. Your job is to build a reader that reuses what a network learned from those drawings, and that survives a change of camera. Plan on two to three hours. You need NumPy and PyTorch, and a CPU is enough. Back to the [topic](README.md).

## The data

The pictures are invented. Save this as `care_data.py`.

```python
"""Invented pictures of garment care labels, and the backbone used to read them."""
import numpy as np
import torch
from torch import nn

SYMBOLS = ["wash", "gentle wash", "bleach", "no bleach", "tumble dry", "dry clean"]


def _lines(*points):
    return list(zip(points[:-1], points[1:]))


def _circle(radius, n=24):
    angles = np.linspace(0, 2 * np.pi, n)
    return _lines(*zip(radius * np.cos(angles), radius * np.sin(angles)))


_TUB = _lines((-0.9, -0.5), (-0.65, 0.5), (0.65, 0.5), (0.9, -0.5)) + _lines(
    (-0.8, -0.15), (-0.4, -0.35), (0, -0.15), (0.4, -0.35), (0.8, -0.15))
_TRIANGLE = _lines((0, -0.8), (0.85, 0.65), (-0.85, 0.65), (0, -0.8))
_SHAPES = [
    _TUB,
    _TUB + _lines((-0.65, 0.85), (0.65, 0.85)),
    _TRIANGLE,
    _TRIANGLE + _lines((-0.8, -0.7), (0.8, 0.8)) + _lines((0.8, -0.7), (-0.8, 0.8)),
    _lines((-0.85, -0.85), (0.85, -0.85), (0.85, 0.85), (-0.85, 0.85), (-0.85, -0.85)) + _circle(0.55),
    _circle(0.75),
]


def _draw(strokes, rng):
    """One label picture (32, 32), uint8: dark ink on light cloth."""
    y, x = np.mgrid[0:32, 0:32] - 15.5 - rng.uniform(-3, 3, (2, 1, 1))
    angle, half = rng.uniform(-0.15, 0.15), rng.uniform(8, 11)
    pixels = np.stack([np.cos(angle) * x + np.sin(angle) * y,
                       np.cos(angle) * y - np.sin(angle) * x], axis=-1) / half
    distance = np.full(x.shape, np.inf)
    for a, b in strokes:
        a, b = rng.normal(a, 0.04), rng.normal(b, 0.04)
        t = np.clip((pixels - a) @ (b - a) / ((b - a) @ (b - a) + 1e-9), 0, 1)
        distance = np.minimum(distance, half * np.linalg.norm(pixels - a - t[..., None] * (b - a), axis=-1))
    ink = np.clip(rng.uniform(0.4, 1.0) + 0.5 - distance, 0, 1) * rng.uniform(0.5, 1.0)
    cloth = rng.uniform(0.7, 0.95)
    picture = cloth * (1 - ink) + rng.normal(0, 0.12, ink.shape)
    return (255 * np.clip(picture, 0, 1)).astype(np.uint8)


def _make(shapes, n_per_class, seed):
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(len(shapes)), n_per_class)
    images = np.stack([_draw(shapes[k], rng) for k in labels])[:, None]
    return torch.from_numpy(images), torch.from_numpy(labels)


def make_labels(n_per_symbol, seed, camera="old"):
    """Care symbols: uint8 images (n, 1, 32, 32) and labels 0 to 5."""
    images, labels = _make(_SHAPES, n_per_symbol, seed)
    if camera == "new":                                   # hazy: bright, with little contrast
        images = (0.4 * images.float() + 90).to(torch.uint8)
    return images, labels


def make_source(n_per_class, seed, n_classes=24):
    """A larger, different task: tell invented line drawings apart."""
    shapes_rng = np.random.default_rng(0)
    grid = [(x, y) for x in (-0.8, 0, 0.8) for y in (-0.8, 0, 0.8)]
    shapes = []
    for _ in range(n_classes):
        points = [grid[i] for i in shapes_rng.choice(9, 4, replace=False)]
        strokes = _lines(*points)
        if shapes_rng.random() < 0.5:
            strokes = strokes + _circle(shapes_rng.uniform(0.3, 0.8))
        shapes.append(strokes)
    return _make(shapes, n_per_class, seed)


def make_backbone(width=12):
    """Four convolution stages ending in 48 features per image."""
    def stage(c_in, c_out):
        return [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU()]

    return nn.Sequential(*stage(1, width), nn.MaxPool2d(2), *stage(width, 2 * width), nn.MaxPool2d(2),
                         *stage(2 * width, 4 * width), nn.MaxPool2d(2), *stage(4 * width, 4 * width),
                         nn.AdaptiveMaxPool2d(1), nn.Flatten())
```

`make_labels` returns raw pixels, whole numbers from 0 to 255. With `camera="new"` the pictures are hazy: bright and with little contrast.

## The pretrained model

Save this as `pretrain.py` and run it once with `python pretrain.py`. It trains the backbone on 24 kinds of line drawings and saves `source.pt`, which holds the backbone's `state_dict` and the `mean` and `std` of the preprocessing. It takes under a minute.

```python
"""Train the backbone on the source drawings and save it to source.pt."""
import torch
import torch.nn.functional as F
from torch import nn

from care_data import make_backbone, make_source

torch.manual_seed(0)
images, labels = make_source(200, seed=1)
x = images.float() / 255
mean, std = x.mean().item(), x.std().item()
x = (x - mean) / std                                  # the preprocessing of this model

model = nn.Sequential(make_backbone(), nn.Linear(48, 24))
for round_, lr in enumerate([0.01, 0.01, 0.002]):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for step in range(150):
        i = torch.randint(len(x), (64,))
        optimizer.zero_grad()
        F.cross_entropy(model(x[i]), labels[i]).backward()
        optimizer.step()

model.eval()
new_images, new_labels = make_source(50, seed=2)
with torch.no_grad():
    accuracy = (model((new_images.float() / 255 - mean) / std).argmax(1) == new_labels).float().mean()
print(f"source accuracy: {accuracy.item():.3f}")
torch.save({"backbone": model[0].state_dict(), "mean": mean, "std": std}, "source.pt")
```

The recipe the backbone expects is: divide the pixels by 255, subtract `mean`, divide by `std`.

## Your code

Save this as `reader.py` and fill it in.

```python
import torch
from torch import nn

from care_data import make_backbone


class Reader(nn.Module):
    """Raw uint8 images (n, 1, 32, 32) in, scores (n, 6) out."""

    def __init__(self, checkpoint):
        super().__init__()
        self.backbone = make_backbone()
        self.head = nn.Linear(48, 6)
        # TODO: load the backbone weights, mean and std from the checkpoint

    def forward(self, images):
        # TODO: prepare the images, then call self.backbone and self.head
        raise NotImplementedError


def frozen_reader(checkpoint, x, y, seed):
    """Train only the head on the labelled images. Return a Reader in eval mode."""
    raise NotImplementedError


def tuned_reader(checkpoint, x, y, seed):
    """Train backbone and head on the labelled images. Return a Reader in eval mode."""
    raise NotImplementedError


def adapt(reader, unlabelled):
    """Return a new Reader, adjusted with unlabelled images. Leave `reader` unchanged."""
    raise NotImplementedError
```

## Tasks

1. **Look.** Show a few pictures of every symbol from both cameras. Which pairs of symbols do you expect to be confused?
2. **Baseline.** Train the same network from random weights on 3 pictures per symbol. Measure its accuracy on `make_labels(100, seed=11)`, for five different training sets.
3. **Frozen features.** Write `frozen_reader`. The backbone must stay exactly as saved, including its batch-norm statistics, and must receive images prepared by the recipe above.
4. **Fine-tuning.** Write `tuned_reader`. Think about the learning rate of each part.
5. **New camera.** Measure both readers on `make_labels(100, seed=11, camera="new")`. Then write `adapt`, which may use pictures from the new camera but not their labels. `make_labels(50, seed=12, camera="new")[0]` gives you some.
6. **How much data?** Compare the baseline, the frozen reader and the fine-tuned reader with 1, 3, 10 and 30 pictures per symbol, over five seeds. Show the spread, not only the mean.
7. **Think.** What could go wrong with your `adapt` if all the unlabelled pictures showed the same symbol? Try it.

Make all your choices with the validation sets above. The checker draws its own test pictures, and you should not tune against them.

## The checker

Save this as `check_reader.py` next to your files and run `python check_reader.py`. It trains your readers on three small sets and takes less than a minute on most laptops.

```python
"""Check reader.py.  Run: python check_reader.py [seed]"""
import sys

import torch
from torch import nn

import reader
from care_data import make_labels

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
saved = torch.load("source.pt", weights_only=True)
test_x, test_y = make_labels(100, seed=999)
haze_x = make_labels(100, seed=999, camera="new")[0]
unlabelled = make_labels(50, seed=998, camera="new")[0]
failed = []


def check(name, passed, detail=""):
    print(f"{'ok  ' if passed else 'FAIL'}  {name}{detail}")
    if not passed:
        failed.append(name)


def same(a, b):
    return all(torch.equal(a[key], b[key]) for key in b)


def in_eval_mode(model):
    return not any(module.training for module in model.modules())


def sees_prepared_images(model):
    """Catch what the backbone receives and compare it with the pretraining recipe."""
    seen = []
    handle = model.backbone.register_forward_pre_hook(lambda module, inputs: seen.append(inputs[0]))
    with torch.no_grad():
        model(test_x[::75])
    handle.remove()
    expected = (test_x[::75].float() / 255 - saved["mean"]) / saved["std"]
    got = torch.cat(seen) if seen else torch.empty(0)
    return got.shape == expected.shape and torch.allclose(got, expected, atol=1e-4)


def accuracy(model, images):
    with torch.no_grad():
        return (model(images).argmax(1) == test_y).float().mean().item()


scores = {"frozen": [], "fine-tuned": [], "adapted, hazy camera": []}
flags = {}
for k in range(3):                                   # three small training sets
    x, y = make_labels(3, seed=1000 * SEED + k)
    frozen = reader.frozen_reader("source.pt", x.clone(), y.clone(), seed=k)
    flags.setdefault("frozen: returned in eval mode", []).append(in_eval_mode(frozen))
    flags.setdefault("frozen: backbone identical to source.pt", []).append(
        same(frozen.backbone.state_dict(), saved["backbone"]))
    flags.setdefault("frozen: head is a linear layer with 6 outputs", []).append(
        isinstance(frozen.head, nn.Linear) and frozen.head.out_features == 6)
    frozen.eval()
    flags.setdefault("frozen: images prepared as in pretraining", []).append(sees_prepared_images(frozen))
    scores["frozen"].append(accuracy(frozen, test_x))

    tuned = reader.tuned_reader("source.pt", x.clone(), y.clone(), seed=k)
    flags.setdefault("fine-tuned: returned in eval mode", []).append(in_eval_mode(tuned))
    flags.setdefault("fine-tuned: backbone was trained", []).append(
        not all(torch.equal(p, saved["backbone"][n]) for n, p in tuned.backbone.named_parameters()))
    tuned.eval()
    flags.setdefault("fine-tuned: images prepared as in pretraining", []).append(sees_prepared_images(tuned))
    scores["fine-tuned"].append(accuracy(tuned, test_x))

    before = {key: value.clone() for key, value in frozen.state_dict().items()}
    adapted = reader.adapt(frozen, unlabelled.clone())
    flags.setdefault("adapt: the reader passed in is unchanged", []).append(same(frozen.state_dict(), before))
    flags.setdefault("adapt: returned in eval mode", []).append(in_eval_mode(adapted))
    adapted.eval()
    scores["adapted, hazy camera"].append(accuracy(adapted, haze_x))

for name, results in flags.items():
    check(name, all(results))
for name, bar in [("frozen", 0.75), ("fine-tuned", 0.72), ("adapted, hazy camera", 0.65)]:
    mean = sum(scores[name]) / len(scores[name])
    check(f"{name}: test accuracy at least {bar:.2f}", mean >= bar, f"  (got {mean:.3f})")
print("all checks passed" if not failed else f"{len(failed)} checks failed")
sys.exit(1 if failed else 0)
```

Besides accuracy, it checks that the frozen backbone is identical to the saved one, that your models come back in eval mode, that the backbone receives correctly prepared images, and that `adapt` leaves the reader you pass in unchanged. The accuracy bars are **0.75** for the frozen reader, **0.72** for the fine-tuned one and **0.65** for the adapted reader on the hazy camera. They leave room for different choices. You can pass another number, as in `python check_reader.py 1`, to use different training sets.

<details><summary>Hints, if a check fails</summary>

- Backbone not identical: `requires_grad_(False)` stops the gradients. Which layers change without gradients?
- Images not prepared: compare the smallest and largest value your backbone receives with the recipe.
- Fine-tuned accuracy low: are you really starting from `source.pt`?
- Hazy camera: which numbers inside the network describe what a typical input looks like?

</details>

## What to hand in

`reader.py`, the checker's output, and a short notebook or report with the pictures from task 1, the comparison from task 6 and your answers to tasks 5 and 7.
