# Solutions: CNN Architectures and Transfer Learning

The problems are in [problems.md](problems.md). Every code block runs on its own. Trained numbers differ a little between machines and library versions.

## 1. Count a network by hand

The first convolution gives $(64 + 4 - 5)/2$, rounded down, plus 1, which is 32, so 16 maps of 32 by 32. Pooling gives 16 by 16, and the second convolution keeps that size with 32 channels.

- Parameters: $16 (25 + 1) = 416$, then $32 (16 \cdot 9 + 1) = 4640$, then $32 \cdot 10 + 10 = 330$. Total 5386.
- Multiply-adds: $16 \cdot 32 \cdot 32 \cdot 25 = 409600$, then $32 \cdot 16 \cdot 16 \cdot 144 = 1179648$, then $32 \cdot 10 = 320$. Total 1589568.

```python
import torch
from torch import nn

layers = [nn.Conv2d(1, 16, 5, stride=2, padding=2), nn.ReLU(), nn.MaxPool2d(2),
          nn.Conv2d(16, 32, 3, padding=1), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 10)]
x, madds, parameters = torch.zeros(1, 1, 64, 64), 0, 0
for layer in layers:
    x = layer(x)
    if isinstance(layer, (nn.Conv2d, nn.Linear)):
        madds += layer.weight[0].numel() * x[0].numel()
        parameters += sum(p.numel() for p in layer.parameters())
        print(type(layer).__name__, tuple(x.shape[1:]))
print("parameters", parameters, "multiply-adds", madds)
```

```text
Conv2d (16, 32, 32)
Conv2d (32, 16, 16)
Linear (10,)
parameters 5386 multiply-adds 1589568
```

## 2. Small filters against one large filter

1. Each 3 by 3 layer adds 2, so $1 + 5 \cdot 2 = 11$: an 11 by 11 region.
2. Five layers have $5 \cdot 9 \cdot 64 \cdot 64 = 184320$ weights. One 11 by 11 layer has $121 \cdot 64 \cdot 64 = 495616$.
3. The stack applies five non-linearities instead of one, so it can represent more complicated functions. It is also a deeper chain, which is harder to train without help such as batch normalization or shortcuts, and it keeps four extra sets of maps in memory during training.

## 3. The cost of an Inception branch

Direct: $14 \cdot 14 \cdot 25 \cdot 256 \cdot 64 = 80281600$.

With the reduction: $14 \cdot 14 \cdot 256 \cdot 32 = 1605632$ for the 1 by 1 step, plus $14 \cdot 14 \cdot 25 \cdot 32 \cdot 64 = 10035200$ for the 5 by 5 step, together 11640832. That is about 6.9 times cheaper.

```python
direct = 14 * 14 * 25 * 256 * 64
reduced = 14 * 14 * 256 * 32 + 14 * 14 * 25 * 32 * 64
print(direct, reduced, round(direct / reduced, 2))
```

```text
80281600 11640832 6.9
```

## 4. Depthwise separable ratios

For $k = 3$: $1/128 + 1/9 \approx 0.119$. For $k = 7$: $1/128 + 1/49 \approx 0.028$. The larger the kernel, the more the separable version saves.

```python
from torch import nn

standard = nn.Conv2d(64, 128, 7, padding=3, bias=False)
depthwise = nn.Conv2d(64, 64, 7, padding=3, groups=64, bias=False)
pointwise = nn.Conv2d(64, 128, 1, bias=False)
a = standard.weight.numel()
b = depthwise.weight.numel() + pointwise.weight.numel()
print(a, b, round(b / a, 4), round(1 / 128 + 1 / 49, 4))
```

```text
401408 11328 0.0282 0.0282
```

With the same output size, every weight of these convolutions is used once per position, so multiply-adds are weights times positions. The number of positions cancels in the ratio.

## 5. A gradient through three blocks

1. At $x = 0$ the slope of $\tanh$ is 1 and the output of each block is 0, so every block multiplies the gradient by $1 + 0.5 = 1.5$. Three blocks give $1.5^3 = 3.375$.
2. Without shortcuts each block is $`0.5\tanh(x)`$, with slope 0.5: $0.5^3 = 0.125$.
3. See below.
4. The slope is $1 - 1 = 0$: the branch cancels the shortcut exactly and no gradient gets through. A shortcut makes this unlikely, though it can still happen.

```python
import torch

for label, block in [("with shortcut", lambda x: x + 0.5 * torch.tanh(x)),
                     ("without", lambda x: 0.5 * torch.tanh(x)),
                     ("x - tanh(x)", lambda x: x - torch.tanh(x))]:
    x = torch.tensor(0.0, requires_grad=True)
    y = x
    for _ in range(3):
        y = block(y)
    y.backward()
    print(f"{label:14s} {x.grad.item()}")
```

```text
with shortcut  3.375
without        0.125
x - tanh(x)    0.0
```

## 6. Build a bottleneck block

The last batch norm comes before the addition, and the ReLU after it.

```python
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models.resnet import Bottleneck as TorchvisionBottleneck


class Bottleneck(nn.Module):
    def __init__(self, c_in, c_mid, stride=1):
        super().__init__()
        c_out = 4 * c_mid
        self.conv1 = nn.Conv2d(c_in, c_mid, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_mid)
        self.conv2 = nn.Conv2d(c_mid, c_mid, 3, stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_mid)
        self.conv3 = nn.Conv2d(c_mid, c_out, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(c_out)
        self.downsample = None
        if stride != 1 or c_in != c_out:
            self.downsample = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, bias=False),
                                            nn.BatchNorm2d(c_out))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        return F.relu(out + (x if self.downsample is None else self.downsample(x)))


torch.manual_seed(0)
x = torch.randn(2, 64, 16, 16)
for stride in (1, 2):
    mine = Bottleneck(64, 32, stride)
    theirs = TorchvisionBottleneck(64, 32, stride, downsample=Bottleneck(64, 32, stride).downsample)
    mine.load_state_dict(theirs.state_dict())
    print(stride, tuple(mine(x).shape), torch.allclose(mine(x), theirs(x)))
```

```text
1 (2, 128, 16, 16) True
2 (2, 128, 8, 8) True
```

## 7. Give the plain network more chances

The block builds its own drawings, with the same kind of generator as the lesson, and runs twelve trainings. It takes a minute or two.

```python
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def make_data(n_per_letter, seed):
    """Eight invented letters (a pen line through five grid points), drawn at 16 by 16."""
    shapes = np.random.default_rng(1)
    grid = np.array([(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1)])
    letters = [grid[shapes.choice(9, 5, replace=False)] for _ in range(8)]
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(8), n_per_letter)
    images = []
    for k in labels:
        y, x = np.mgrid[0:16, 0:16] - 7.5 - rng.uniform(-2.5, 2.5, (2, 1, 1))
        pixels = np.stack([x, y], axis=-1) / rng.uniform(2.5, 4)
        pen = rng.normal(letters[k], 0.18)
        distance = np.full(x.shape, np.inf)
        for a, b in zip(pen[:-1], pen[1:]):
            t = np.clip((pixels - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
            distance = np.minimum(distance, np.linalg.norm(pixels - a - t[..., None] * (b - a), axis=-1))
        ink = np.clip(1.5 - 3 * distance, 0, 1)
        images.append(ink + rng.normal(0, 0.15, ink.shape))
    return torch.tensor(np.stack(images)[:, None], dtype=torch.float32), torch.tensor(labels)


class Block(nn.Module):
    def __init__(self, width, residual):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, bias=False), nn.BatchNorm2d(width), nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1, bias=False), nn.BatchNorm2d(width))
        self.residual = residual

    def forward(self, x):
        return F.relu(self.body(x) + x if self.residual else self.body(x))


def network(residual, width=12):
    return nn.Sequential(nn.Conv2d(1, width, 3, padding=1, bias=False), nn.BatchNorm2d(width),
                         nn.ReLU(), nn.MaxPool2d(2), *[Block(width, residual) for _ in range(16)],
                         nn.AdaptiveMaxPool2d(1), nn.Flatten(), nn.Linear(width, 8))


def training_accuracy(model, x, y):
    model.eval()
    with torch.no_grad():
        accuracy = (model(x).argmax(1) == y).float().mean().item()
    model.train()
    return accuracy


x, y = make_data(100, seed=0)
for lr in (0.003, 0.01, 0.03):
    for residual in (False, True):
        after = {200: [], 400: []}
        for seed in range(2):
            torch.manual_seed(seed)
            model = network(residual)
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)
            for step in range(1, 401):
                i = torch.randint(len(x), (32,))
                optimizer.zero_grad()
                F.cross_entropy(model(x[i]), y[i]).backward()
                optimizer.step()
                if step in after:
                    after[step].append(round(training_accuracy(model, x, y), 2))
        kind = "residual" if residual else "plain"
        print(f"lr {lr:<6} {kind:9s} after 200 steps {after[200]}   after 400 steps {after[400]}")
```

```text
lr 0.003  plain     after 200 steps [0.41, 0.37]   after 400 steps [0.72, 0.66]
lr 0.003  residual  after 200 steps [0.84, 0.95]   after 400 steps [0.92, 1.0]
lr 0.01   plain     after 200 steps [0.22, 0.4]   after 400 steps [0.56, 0.3]
lr 0.01   residual  after 200 steps [0.92, 0.97]   after 400 steps [0.67, 1.0]
lr 0.03   plain     after 200 steps [0.27, 0.2]   after 400 steps [0.42, 0.31]
lr 0.03   residual  after 200 steps [0.88, 0.97]   after 400 steps [0.79, 0.98]
```

At all three rates and both step counts the residual network is ahead on average. The plain network does improve with the smaller rate and more steps, from about 0.39 to 0.69 at 0.003, so one setting and 200 steps overstated the gap. It is learning, only much more slowly here. One residual seed also dips at 0.01 (0.67 after 400 steps), a reminder that a single reading of a training run is noisy. Two seeds and 400 steps cannot tell you where the plain network would end up with more time.

## 8. Find the freezing bug

`model.train()` inside the loop switches every submodule to train mode, so it undoes `backbone.eval()`. No weight changes, but the batch-norm running statistics do. Put `backbone.eval()` after `model.train()`.

```python
import copy

import torch
from torch import nn

for fixed in (False, True):
    torch.manual_seed(0)
    backbone = nn.Sequential(nn.Linear(8, 16), nn.BatchNorm1d(16), nn.ReLU())
    head = nn.Linear(16, 3)
    model = nn.Sequential(backbone, head)
    for p in backbone.parameters():
        p.requires_grad_(False)
    backbone.eval()
    before = copy.deepcopy(backbone.state_dict())
    x, y = torch.randn(64, 8) + 2, torch.randint(3, (64,))
    optimizer = torch.optim.SGD(head.parameters(), lr=0.1)
    for step in range(5):
        model.train()
        if fixed:
            backbone.eval()
        optimizer.zero_grad()
        nn.functional.cross_entropy(model(x), y).backward()
        optimizer.step()
    changed = [k for k, v in backbone.state_dict().items() if not torch.equal(v, before[k])]
    print("fixed" if fixed else "buggy", changed)
```

```text
buggy ['1.running_mean', '1.running_var', '1.num_batches_tracked']
fixed []
```

## 9. Let the preprocessing travel with the model

Register `mean` and `std` as **buffers**. A buffer is saved in the `state_dict` and moves with the model to another device, but the optimizer does not train it.

```python
import io

import torch
from torch import nn


class Normalise(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).reshape(-1, 1, 1))
        self.register_buffer("std", torch.tensor(std).reshape(-1, 1, 1))

    def forward(self, x):
        return (x - self.mean) / self.std


def build(mean, std):
    return nn.Sequential(Normalise(mean, std), nn.Conv2d(3, 4, 3), nn.ReLU(),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4, 2))


torch.manual_seed(0)
original = build([0.6, 0.5, 0.4], [0.2, 0.25, 0.3]).eval()
file = io.BytesIO()                      # stands in for a file on disk
torch.save(original.state_dict(), file)
file.seek(0)
restored = build([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]).eval()
restored.load_state_dict(torch.load(file, weights_only=True))

images = torch.rand(5, 3, 16, 16)
print("same output:", torch.equal(original(images), restored(images)))
print("restored mean:", [round(m, 2) for m in restored[0].mean.flatten().tolist()])
print("trainable:", sum(p.numel() for p in restored[0].parameters()))
```

```text
same output: True
restored mean: [0.6, 0.5, 0.4]
trainable: 0
```

## 10. Which images to adapt on

```python
import copy

import torch
from torch import nn

CENTRES = torch.tensor([[2.0, 2.0], [-2.0, 2.0], [-2.0, -2.0], [2.0, -2.0]])


def points(classes, n, seed):
    generator = torch.Generator().manual_seed(seed)
    labels = torch.tensor(classes).repeat_interleave(n)
    return CENTRES[labels] + 0.6 * torch.randn(len(labels), 2, generator=generator), labels


def recompute(model, x):
    model = copy.deepcopy(model)
    for layer in model.modules():
        if isinstance(layer, nn.BatchNorm1d):
            layer.reset_running_stats()
            layer.momentum = None
    model.train()
    with torch.no_grad():
        model(x)
    return model.eval()


def accuracy(model, x, y):
    with torch.no_grad():
        return (model.eval()(x).argmax(1) == y).float().mean().item()


torch.manual_seed(0)
model = nn.Sequential(nn.Linear(2, 16), nn.BatchNorm1d(16), nn.ReLU(), nn.Linear(16, 4))
x, y = points([0, 1, 2, 3], 200, seed=1)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
for _ in range(200):
    optimizer.zero_grad()
    nn.functional.cross_entropy(model(x), y).backward()
    optimizer.step()


def shift(x):
    return 0.5 * x + 3


test_x, test_y = points([0, 1, 2, 3], 200, seed=2)
print("clean            ", round(accuracy(model, test_x, test_y), 3))
print("shifted          ", round(accuracy(model, shift(test_x), test_y), 3))
for name, classes, n in [("all four classes", [0, 1, 2, 3], 50), ("one class only  ", [0], 200)]:
    unlabelled = shift(points(classes, n, seed=3)[0])
    print(name, " ", round(accuracy(recompute(model, unlabelled), shift(test_x), test_y), 3))
```

```text
clean             1.0
shifted           0.25
all four classes   1.0
one class only     0.565
```

Statistics from all four classes restore the accuracy. Statistics from one class do not: batch norm then centres the features on the average of that class, which pushes points of the other classes to the wrong side. The method needs unlabelled data with roughly the mix of classes the model was trained on, and without labels that is hard to check.
