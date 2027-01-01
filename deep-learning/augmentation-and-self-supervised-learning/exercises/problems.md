# Exercises: Augmentation and Self-Supervised Learning

Ten problems, easy to harder. Do 1, 2, 3 and 8 on paper, and try 5 on paper before you check it in code. The others need PyTorch, and 6 also needs torchvision. All the data is invented. Worked answers are in [solutions.md](solutions.md); give each problem a real attempt before you open them. Back to the [topic](../README.md).

## Warm up

**1. Read a matrix.** A 24 by 24 image is warped with `affine_grid` and `grid_sample` (`align_corners=False`). Coordinates run from $-1$ to $1$, and the matrix maps output positions to input positions:

```math
\begin{pmatrix} 0.5 & 0 & 0.5 \\ 0 & 0.5 & 0 \end{pmatrix}.
```

1. Which input position does the centre of the output read?
2. Which part of the input fills the output? Do objects in it look bigger or smaller?
3. Write the matrix that mirrors an image left to right.

**2. Bilinear interpolation.** Four neighbouring pixels have the values 0 and 8 in the top row and 4 and 20 in the bottom row. Find the bilinear value at the position 0.75 of the way to the right and 0.25 of the way down. What would nearest-neighbour interpolation give?

**3. Keep or break?** For each change and task, say whether the answer stays true. If it does not, say why.

1. Mirroring a street photo, task: is the car driving to the left or to the right?
2. Strong random hue changes, task: is this banana ripe?
3. A small shift, task: is there a cat in the picture?
4. A random crop of half the picture, task: how many people are in it?
5. Turning by 180 degrees, task: is this handwritten digit a 6 or a 9?
6. Adding quiet background noise, task: which word was spoken?
7. Shuffling the word order, task: is this review positive?

## Core

**4. CutMix from scratch.** Write `cutmix(x_a, x_b, y_a, y_b, box, classes)`. It pastes a square of `x_b` into a copy of `x_a`, where `box = (row, column, half)` gives the centre and half side, and the square is clipped to the image. It returns the mixed image and the soft target, weighted by the share of pixels from each image. Test it on an 8 by 8 image of zeros (class 1) and one of ones (class 3), with 4 classes and the boxes `(4, 4, 2)` and `(0, 7, 3)`. Predict both targets before you run it.

**5. NT-Xent by hand.** A batch has two pictures, so four views: $a_1, b_1, a_2, b_2$. View $a_1$ has cosine similarity 0.9 with its partner $a_2$, 0.9 with $b_1$ and 0.1 with $b_2$. The temperature is $\tau = 0.5$.

1. Compute the loss of view $a_1$.
2. What is the loss if all three similarities are equal?
3. Cosines lie between $-1$ and $1$. What is the smallest loss a view can have with $N = 2$ and $\tau = 0.5$? Can the loss reach 0?

**6. Predict the output.** Before running this, write down what you expect each `print` to show.

```python
import torch
from torchvision.transforms import v2

image = (torch.arange(3 * 16 * 16) % 200).to(torch.uint8).reshape(3, 16, 16)
batch = image.repeat(8, 1, 1, 1)                       # eight copies
crop = v2.RandomCrop(12)
torch.manual_seed(0)
together = crop(batch)
apart = torch.stack([crop(one) for one in batch])
print(len(torch.unique(together.flatten(1), dim=0)), len(torch.unique(apart.flatten(1), dim=0)))
print(v2.ToDtype(torch.float32)(image).max().item())
print(round(v2.ToDtype(torch.float32, scale=True)(image).max().item(), 3))
```

**7. The same numbers twice.** Save this as `workers.py` and run it with `python workers.py`. Explain both columns of the output, then fix the dataset in two different ways.

```python
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

class Shifts(Dataset):
    """Stands for a dataset that draws a random shift for each picture."""
    def __init__(self):
        self.rng = np.random.default_rng(0)

    def __len__(self):
        return 4

    def __getitem__(self, i):
        return int(self.rng.integers(100)), int(torch.randint(100, ()))

if __name__ == "__main__":                  # required when workers are started by spawning
    torch.manual_seed(0)
    loader = DataLoader(Shifts(), batch_size=2, num_workers=2)
    for epoch in (1, 2):
        batches = [(a.tolist(), b.tolist()) for a, b in loader]
        print(f"epoch {epoch}  NumPy {[a for a, _ in batches]}  torch {[b for _, b in batches]}")
```

**8. Pseudo-labels by hand.** A network predicts six unlabelled pictures. We peek at the truth, which a real project cannot.

| Picture | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Predicted class | cat | dog | cat | dog | cat | dog |
| Its probability | 0.99 | 0.95 | 0.92 | 0.80 | 0.65 | 0.55 |
| True class | cat | dog | dog | dog | dog | dog |

1. For the thresholds 0.5, 0.9 and 0.97, how many pseudo-labels are kept and what share of them is right?
2. Which mistake would the next round of training learn with the threshold at 0.9?
3. Suppose the network is much more confident about cats than about dogs. What happens to the class balance of the kept labels?

## Harder

**9. Has it collapsed?** Write `check(z)` for a matrix of outputs, one row per input. Scale each row to length 1, then return the average standard deviation over the columns and the number of columns whose standard deviation is above 0.01. Apply it to three sets of 1000 outputs in 64 dimensions:

1. one fixed vector plus noise of size 0.001;
2. points $(\cos t, \sin t, 0, \ldots, 0)$ with random angles $t$;
3. independent standard normal numbers.

Which of the two returned values tells case 2 apart from case 3, and why can the average alone mislead you?

**10. Leaks in the unlabelled pool.** The code below makes 200 test pictures and an unlabelled pool that secretly holds 50 noisy copies and 20 shifted copies of test pictures.

```python
import torch
import torch.nn.functional as F

def smooth(n, g):                                   # soft random patterns
    return F.interpolate(torch.rand(n, 1, 6, 6, generator=g), size=24, mode="bilinear", align_corners=False)

g = torch.Generator().manual_seed(0)
test = smooth(200, g)
noise = lambda x: x + 0.03 * torch.randn(x.shape, generator=g)
pool = torch.cat([smooth(930, g), noise(test[:50]), noise(torch.roll(test[50:70], 2, dims=3))])
```

1. For each pool picture, compute the root mean square pixel difference to the closest test picture. Flag those below 0.06. How many of the 70 leaked pictures do you find, and how many innocent ones do you flag?
2. Which copies are missed, and why?
3. Change the distance so that shifts of up to 2 pixels are found. Name one kind of near duplicate that your method still misses.
