# Solutions: Augmentation and Self-Supervised Learning

Worked answers to the [problems](problems.md). Back to the [topic](../README.md). Each code block runs on its own.

## 1. Read a matrix

1. The output centre is $(0, 0)$, so it reads $x = 0.5 \cdot 0 + 0.5 = 0.5$ and $y = 0$: a point to the right of the input's centre, by $0.5 \cdot 12 = 6$ pixels.
2. Output $x$ from $-1$ to $1$ reads input $x$ from $0$ to $1$, and $y$ from $-0.5$ to $0.5$. A region half as wide and half as tall is stretched over the whole output, so objects look twice as big.
3. Each output position reads from the opposite side:

```math
\begin{pmatrix} -1 & 0 & 0 \\ 0 & 1 & 0 \end{pmatrix}.
```

## 2. Bilinear interpolation

Along the top row: $0 + 0.75 \cdot (8 - 0) = 6$. Along the bottom row: $4 + 0.75 \cdot (20 - 4) = 16$. A quarter of the way from top to bottom: $6 + 0.25 \cdot (16 - 6) = 8.5$. The nearest pixel is the top right one, so nearest-neighbour interpolation gives 8.

## 3. Keep or break?

1. Breaks. Mirroring swaps left and right, so the direction flips. You could flip the label too, which turns it into a correct augmentation.
2. Breaks. Colour is the evidence for ripeness. Small brightness changes are fine.
3. Keeps, as long as the cat does not leave the picture.
4. Breaks. The crop can cut people off, so the count changes.
5. Breaks. A turned 6 looks like a 9.
6. Keeps, while the noise stays quiet compared with the voice.
7. Often breaks. "Not bad, I loved it" and "bad, I did not love it" use nearly the same words.

## 4. CutMix from scratch

```python
import torch
import torch.nn.functional as F

def cutmix(x_a, x_b, y_a, y_b, box, classes):
    row, column, half = box
    height, width = x_a.shape[-2:]
    top, bottom = max(row - half, 0), min(row + half, height)      # clip the square
    left, right = max(column - half, 0), min(column + half, width)
    mixed = x_a.clone()
    mixed[:, top:bottom, left:right] = x_b[:, top:bottom, left:right]
    share_b = (bottom - top) * (right - left) / (height * width)
    target = (1 - share_b) * F.one_hot(torch.tensor(y_a), classes) + share_b * F.one_hot(torch.tensor(y_b), classes)
    return mixed, target

zeros, ones = torch.zeros(3, 8, 8), torch.ones(3, 8, 8)
for box in [(4, 4, 2), (0, 7, 3)]:
    mixed, target = cutmix(zeros, ones, 1, 3, box, classes=4)
    print(box, "share of ones:", mixed.mean().item(), "target:", target.tolist())
```

```text
(4, 4, 2) share of ones: 0.25 target: [0.0, 0.75, 0.0, 0.25]
(0, 7, 3) share of ones: 0.1875 target: [0.0, 0.8125, 0.0, 0.1875]
```

The first box is 4 by 4, a quarter of the image. The second is centred on a corner: only 3 rows and 4 columns of it lie inside, so it covers 12 of the 64 pixels although its full size is 36. The weight must come from the clipped box.

## 5. NT-Xent by hand

1. The three terms are $e^{0.9 / 0.5} = 6.050$ for the partner, $6.050$ for $b_1$ and $e^{0.2} = 1.221$ for $b_2$. The partner's probability is $6.050 / 13.321 = 0.454$, and $L = -\ln 0.454 = 0.789$.
2. Each of the three views then has probability $1/3$, so $L = \ln 3 = 1.099$.
3. The best case is a similarity of 1 with the partner and $-1$ with both negatives:

```math
L_{\min} = -\ln \frac{e^{2}}{e^{2} + 2 e^{-2}} = \ln \left( 1 + 2 e^{-4} \right) \approx 0.036 .
```

The loss cannot reach 0, because cosines are bounded. A smaller temperature lowers this floor.

```python
import torch
import torch.nn.functional as F

for similarities in ([0.9, 0.9, 0.1], [0.5, 0.5, 0.5], [1.0, -1.0, -1.0]):
    logits = torch.tensor([similarities]) / 0.5                 # the partner is listed first
    print(similarities, round(F.cross_entropy(logits, torch.tensor([0])).item(), 3))
```

```text
[0.9, 0.9, 0.1] 0.789
[0.5, 0.5, 0.5] 1.099
[1.0, -1.0, -1.0] 0.036
```

## 6. Predict the output

```python
import torch
from torchvision.transforms import v2

image = (torch.arange(3 * 16 * 16) % 200).to(torch.uint8).reshape(3, 16, 16)
batch = image.repeat(8, 1, 1, 1)
crop = v2.RandomCrop(12)
torch.manual_seed(0)
together = crop(batch)
apart = torch.stack([crop(one) for one in batch])
print(len(torch.unique(together.flatten(1), dim=0)), len(torch.unique(apart.flatten(1), dim=0)))
print(v2.ToDtype(torch.float32)(image).max().item())
print(round(v2.ToDtype(torch.float32, scale=True)(image).max().item(), 3))
```

```text
1 7
199.0
0.78
```

The batch in one call gets one crop position, so its eight results are identical. Eight separate calls draw eight positions, and some may coincide. Without `scale=True` the largest value stays 199, now stored as a float. With it, 199 becomes $199 / 255$.

## 7. The same numbers twice

The output is

```text
epoch 1  NumPy [[85, 63], [85, 63]]  torch [[6, 10], [24, 2]]
epoch 2  NumPy [[85, 63], [85, 63]]  torch [[26, 83], [32, 14]]
```

The generator `self.rng` is created once, in the main program, and each worker gets a copy of the dataset, generator included. Both workers therefore produce 85 and then 63. By default the workers are shut down after each epoch and new copies are made from the untouched original, so epoch 2 repeats epoch 1. PyTorch gives each worker a different torch seed, and a new one every epoch, so the torch numbers differ. The exact torch numbers can differ between versions.

**Fix 1.** Delete `self.rng` and draw with torch in `__getitem__`.

**Fix 2.** Keep NumPy, and give each worker its own generator when it starts:

```python
import numpy as np
from torch.utils.data import get_worker_info

def reseed(worker_id):
    info = get_worker_info()
    info.dataset.rng = np.random.default_rng(info.seed)     # differs per worker and per epoch

# loader = DataLoader(Shifts(), batch_size=2, num_workers=2, worker_init_fn=reseed)
```

## 8. Pseudo-labels by hand

1. At 0.5 all six are kept and pictures 1, 2, 4 and 6 are right, so $4/6 = 0.67$. At 0.9 pictures 1, 2 and 3 are kept and $2/3$ are right. At 0.97 only picture 1 is kept, and it is right. A higher threshold gives fewer labels, and here cleaner ones only at the top.
2. Picture 3, a dog, would be taught as a cat. A confident mistake passes any threshold below its probability.
3. Cats pass the threshold more often than dogs, so the new training set leans towards cats, and the next network leans further. Keeping a fixed number per class, or a threshold per class, is a common remedy.

## 9. Has it collapsed?

```python
import torch
import torch.nn.functional as F

def check(z):
    spread = F.normalize(z, dim=1).std(0)
    return round(spread.mean().item(), 4), int((spread > 0.01).sum())

g = torch.Generator().manual_seed(0)
fixed = torch.randn(64, generator=g) + 0.001 * torch.randn(1000, 64, generator=g)
t = 2 * torch.pi * torch.rand(1000, generator=g)
circle = torch.zeros(1000, 64)
circle[:, 0], circle[:, 1] = torch.cos(t), torch.sin(t)
healthy = torch.randn(1000, 64, generator=g)
for name, z in [("one vector", fixed), ("circle", circle), ("normal", healthy)]:
    print(f"{name:10s} (average spread, columns that vary) = {check(z)}")
```

```text
one vector (average spread, columns that vary) = (0.0001, 0)
circle     (average spread, columns that vary) = (0.0221, 2)
normal     (average spread, columns that vary) = (0.1249, 64)
```

The constant outputs have a spread near 0 in every column. The circle varies a lot in two columns and not at all in 62, which is **dimensional collapse**. Its average, about $2 \cdot 0.707 / 64 = 0.022$, is well above zero, so the average alone could pass for a weak but working encoder. The count of varying columns shows it. The count depends on the axes, though: rotate the circle and many columns vary. The singular values of the centred matrix give a test that does not depend on the axes.

## 10. Leaks in the unlabelled pool

```python
import torch
import torch.nn.functional as F

def smooth(n, g):
    return F.interpolate(torch.rand(n, 1, 6, 6, generator=g), size=24, mode="bilinear", align_corners=False)

g = torch.Generator().manual_seed(0)
test = smooth(200, g)
noise = lambda x: x + 0.03 * torch.randn(x.shape, generator=g)
pool = torch.cat([smooth(930, g), noise(test[:50]), noise(torch.roll(test[50:70], 2, dims=3))])

def closest(pool, test, shifts):
    """Smallest RMS difference between each pool picture and any shifted test picture."""
    best = torch.full((len(pool),), float("inf"))
    for dy in shifts:
        for dx in shifts:
            moved = torch.roll(test, (dy, dx), dims=(2, 3))
            distance = torch.cdist(pool.flatten(1), moved.flatten(1)) / 24      # 24 = sqrt(576 pixels)
            best = torch.minimum(best, distance.min(1).values)
    return best

for name, shifts in [("pixel by pixel", [0]), ("with shifts", [-2, -1, 0, 1, 2])]:
    flagged = closest(pool, test, shifts) < 0.06
    print(f"{name:15s} noisy copies {int(flagged[930:980].sum())} of 50, shifted {int(flagged[980:].sum())} of 20,"
          f" innocent {int(flagged[:930].sum())}")
```

```text
pixel by pixel  noisy copies 50 of 50, shifted 0 of 20, innocent 0
with shifts     noisy copies 50 of 50, shifted 20 of 20, innocent 0
```

A shift of two pixels moves every value to another place, so the pixel-by-pixel difference is large although the picture is the same. Trying all shifts finds them. Rotated, rescaled, recoloured or recompressed copies, and two photos of one object, would still slip through. Comparing features from an encoder catches more of these, and recording where each picture came from is safer than any search. The 0.06 is specific to these data: look at the distribution of distances before choosing it.
