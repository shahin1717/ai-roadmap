# Solutions: Detection Segmentation and Pose

Back to the [problems](problems.md) or the [topic](../README.md). The code of problems 10 and 11 runs on its own.

## 1. Shapes

1. Logits $(4, 5, 96, 128)$. The target holds one class number per pixel, $(4, 96, 128)$.
2. The grid is $96/16 = 6$ by $128/16 = 8$. There are $1 + 4 + 5 = 10$ channels, so $(4, 10, 6, 8)$.
3. One per cell, $6 \times 8 = 48$.

## 2. Formats

1. In pixels, $c_x = 0.4 \times 320 = 128$, $c_y = 0.25 \times 240 = 60$, $w = 0.2 \times 320 = 64$ and $h = 0.3 \times 240 = 72$. The corners are $(96, 24, 160, 96)$.
2. $(320 - 160,\ 24,\ 320 - 96,\ 96) = (160, 24, 224, 96)$.
3. Both sizes are halved: $(48, 12, 80, 48)$. The normalized box does not change.

## 3. IoU and GIoU

$A$ has area $8 \times 6 = 48$ and $B$ has $6 \times 8 = 48$. They share $x$ from 6 to 10 and $y$ from 4 to 8, an area of 16. The IoU is $16/(48 + 48 - 16) = 0.2$.

$A$ and $D$ do not touch, so their IoU is 0. The smallest box around both is $(2, 2, 18, 8)$ with area 96. The union is $48 + 24 = 72$, so 24 of the 96 are covered by neither. GIoU $= 0 - 24/96 = -0.25$.

## 4. Target assignment

1. Column $\lfloor 40/16 \rfloor = 2$, row $\lfloor 100/16 \rfloor = 6$. The targets are $40/16 - 2 = 0.5$, $100/16 - 6 = 0.25$, $\ln(48/32) = 0.405$ and $\ln(24/32) = -0.288$.
2. It falls in column 2, row 6 as well. With one target per cell, one object overwrites the other, and the network is never taught to report both.
3. Yes for this pair. The cells become column 5, row 12 and column 5, row 13. It does not remove the problem: two closer centres would collide again, and anchors of different shapes are the other remedy.

## 5. NMS by hand

The IoUs that matter: $A$ and $B$ share $9 \times 10 = 90$ of a union of 110, so 0.82. $A$ and $C$: $50/150 = 0.33$. $B$ and $C$: $60/140 = 0.43$. $D$ touches nothing.

The order is $D$, $A$, $B$, $C$. $D$ is kept and removes nothing. Then $A$ is kept.

- At 0.5, $A$ removes $B$ only. $C$ survives: kept $D$, $A$, $C$.
- At 0.35, the same, since 0.33 is not above 0.35. The 0.43 between $B$ and $C$ plays no part, because $B$ is already gone when $C$ is examined.
- At 0.3, $A$ removes $B$ and $C$: kept $D$, $A$.

## 6. Average precision

| Rank | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| precision | 1.00 | 0.50 | 0.67 | 0.75 | 0.60 | 0.67 |
| recall | 0.2 | 0.2 | 0.4 | 0.6 | 0.6 | 0.8 |

The envelope at the four ranks where recall rises (1, 3, 4, 6) is 1, 0.75, 0.75 and 0.667. At rank 3 it takes the 0.75 that comes later.

2. AP $= 0.2 \times (1 + 0.75 + 0.75 + 0.667) = 0.633$.
3. Recall levels 0, 0.1 and 0.2 read 1. Levels 0.3 to 0.6 read 0.75. Levels 0.7 and 0.8 read 0.667. Levels 0.9 and 1.0 read 0. AP $= (3 \times 1 + 4 \times 0.75 + 2 \times 0.667)/11 = 0.667$.
4. Nothing. A miss below the last hit adds no recall and raises no envelope value.

## 7. Segmentation metrics

Pixel accuracy is $(900 + 30 + 15)/1000 = 0.945$.

| Class | TP | FP | FN | IoU |
|---|---|---|---|---|
| clean | 900 | 20 | 30 | $900/950 = 0.947$ |
| crack | 30 | 20 | 20 | $30/70 = 0.429$ |
| rust | 15 | 15 | 5 | $15/35 = 0.429$ |

Mean IoU is $(0.947 + 0.429 + 0.429)/3 = 0.601$. The Dice score of crack is $60/(60 + 20 + 20) = 0.6$.

"Clean" everywhere has accuracy 0.93, only 1.5 points lower, and mean IoU $(0.93 + 0 + 0)/3 = 0.31$.

## 8. U-Net sizes

1. The bottom has 128 channels at 16 by 16. Level 3 receives $128 + 64 = 192$ channels at 32 by 32 and outputs 64. Level 2 receives $64 + 32 = 96$ and outputs 32. Level 1 receives $32 + 16 = 48$ and outputs 16.
2. The encoder sizes are 100, 50, 25 and 12, because pooling drops the odd row. Doubling 12 gives 24, which cannot be concatenated with the 25 by 25 maps. Pad the input to a multiple of 8, such as 104, and crop the output back, or upsample to the exact size of the skip maps with `F.interpolate(h, size=skip.shape[-2:])`.

## 9. Heatmaps and OKS

1. The offset is $(\ell_{-1} - \ell_{+1}) / (2(\ell_{-1} - 2\ell_0 + \ell_{+1}))$. The numerator is $-0.72 + 0.22 = -0.5$ and the denominator $2 \times (-0.72 + 0.04 - 0.22) = -1.8$. The offset is $0.278$, towards the larger neighbour. The column is 7.278, which is image position $4 \times 7.278 = 29.1$.
2. $\exp(-64/(2 \times 6400 \times 0.01)) = \exp(-0.5) = 0.607$. The PCK limit is $0.1 \times 50 = 5$ pixels, so it fails.

## 10. Pairwise GIoU

```python
import numpy as np
import torch
from torchvision import ops


def giou(a, b):
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    wh = np.clip(np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2]), 0, None)
    inter = wh[..., 0] * wh[..., 1]
    union = area_a[:, None] + area_b[None, :] - inter
    hull = np.maximum(a[:, None, 2:], b[None, :, 2:]) - np.minimum(a[:, None, :2], b[None, :, :2])
    hull = hull[..., 0] * hull[..., 1]
    return inter / union - (hull - union) / hull


rng = np.random.default_rng(3)
xy = rng.uniform(0, 100, (2, 40, 2))
a, b = (np.concatenate([c, c + rng.uniform(1, 20, (40, 2))], axis=1) for c in xy)
mine = giou(a, b)
theirs = ops.generalized_box_iou(torch.from_numpy(a), torch.from_numpy(b)).numpy()
print("same as torchvision:", np.allclose(mine, theirs))
i, j = np.unravel_index(mine.argmin(), mine.shape)
print("lowest GIoU", mine[i, j].round(3), "IoU", ops.box_iou(torch.from_numpy(a), torch.from_numpy(b))[i, j].item())
print(a[i].round(1).tolist(), b[j].round(1).tolist())
```

```text
same as torchvision: True
lowest GIoU -0.994 IoU 0.0
[47.9, 16.0, 49.1, 18.2] [94.7, 84.2, 96.1, 97.8]
```

GIoU nears $-1$ when two **small** boxes are **far apart**: the union then fills almost none of the box around both. It can never reach $-1$.

## 11. A scorer with a hole

The function asks whether each prediction overlaps **some** true box. It never records that a box has been claimed, so duplicates all count as hits.

```python
import numpy as np
import torch
from torchvision.ops import box_iou


def mark_hits(predicted, truth, threshold=0.5):
    iou = box_iou(torch.tensor(predicted), torch.tensor(truth)).numpy()
    return (iou.max(axis=1) >= threshold).astype(int)


def mark_hits_once(predicted, truth, threshold=0.5):
    iou = box_iou(torch.tensor(predicted), torch.tensor(truth)).numpy()
    claimed = np.zeros(len(truth), bool)
    hits = np.zeros(len(predicted), int)
    for n, row in enumerate(iou):
        row = np.where(claimed, 0, row)
        if row.max() >= threshold:
            claimed[row.argmax()] = True
            hits[n] = 1
    return hits


def ap(hits, total):
    recall = np.cumsum(hits) / total
    precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum(np.diff(recall, prepend=0) * envelope))


truth = [[0.0, 0, 10, 10], [20, 0, 30, 10], [40, 0, 50, 10]]
predicted = [[0.0, 0, 10, 10], [1, 0, 11, 10], [20, 0, 30, 10], [60, 0, 70, 10]]
for name, function in [("faulty", mark_hits), ("correct", mark_hits_once)]:
    hits = function(predicted, truth)
    print(name, hits.tolist(), round(ap(hits, len(truth)), 4))
copies = [truth[0]] * 10
print("ten copies:", round(ap(mark_hits(copies, truth), 3), 4), round(ap(mark_hits_once(copies, truth), 3), 4))
```

```text
faulty [1, 1, 1, 0] 1.0
correct [1, 0, 1, 0] 0.5556
ten copies: 3.3333 0.3333
```

By hand: the faulty hits are (1, 1, 1, 0). Recall reaches 1 with precision 1, so AP is 1.0 although the third object was never found. The correct hits are (1, 0, 1, 0), with precision 1 at recall $1/3$ and $2/3$ at recall $2/3$, so AP $= (1 + 2/3)/3 = 0.556$.

With ten copies, the faulty version counts ten hits among three objects. "Recall" climbs to $10/3$ and so does the "AP". The correct version gives $1/3$. An AP above 1 is a sure sign of this bug, and a value below 1 does not rule it out.
