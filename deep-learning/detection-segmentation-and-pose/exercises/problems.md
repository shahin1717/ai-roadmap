# Exercises: Detection Segmentation and Pose

Eleven problems, easy to harder. Do 1 to 9 on paper. For 10 and 11 you need NumPy, PyTorch and torchvision. All the data is invented. Worked answers are in [solutions.md](solutions.md); give each problem a real attempt before you open them. Back to the [topic](../README.md).

Boxes are corners $(x_1, y_1, x_2, y_2)$ in edge coordinates unless a problem says otherwise.

## Warm up

**1. Shapes.** A batch holds 4 colour images, each 96 pixels high and 128 wide, and there are 5 classes.

1. What is the shape of the logits of a semantic segmentation network, and of its target?
2. A grid detector has total stride 16 and one prior per cell, with objectness, 4 box numbers and the class logits. What is the shape of its output?
3. How many boxes per image can it report before NMS?

**2. Formats.** A label file gives a normalized box $(c_x, c_y, w, h) = (0.4, 0.25, 0.2, 0.3)$ for an image 320 wide and 240 high.

1. Convert it to corners in pixels.
2. Give the corners after the image is mirrored left to right.
3. Give the corners of the original box after the image is resized to 160 wide and 120 high.

**3. IoU and GIoU.** Let $A = (2, 2, 10, 8)$, $B = (6, 4, 12, 12)$ and $D = (14, 2, 18, 8)$. Compute the IoU of $A$ and $B$, the IoU of $A$ and $D$, and the GIoU of $A$ and $D$.

## Core

**4. Target assignment.** An image is 128 by 128, the stride is 16 and the prior is 32 pixels. One object has centre $(40, 100)$, width 48 and height 24.

1. Which cell is responsible for it, and what are its four box targets, in the form used in the lesson?
2. A second object has its centre at $(46, 105)$. What goes wrong?
3. Would a stride of 8 help?

**5. NMS by hand.** Four boxes of one class, with scores:

| Box | Corners | Score |
|---|---|---|
| A | (0, 0, 10, 10) | 0.90 |
| B | (1, 0, 11, 10) | 0.80 |
| C | (5, 0, 15, 10) | 0.70 |
| D | (20, 0, 30, 10) | 0.95 |

Which boxes are kept at thresholds 0.5, 0.35 and 0.3?

**6. Average precision.** There are 5 true objects. In score order, the predictions are: hit, miss, hit, hit, miss, hit.

1. Give precision and recall after each prediction.
2. Compute the all-point AP.
3. Compute the 11-point AP.
4. What happens to the all-point AP if a seventh prediction, a miss, is added at the bottom?

**7. Segmentation metrics.** A model labels 1000 pixels of a metal plate. Rows are the truth and columns the prediction.

| Truth | clean | crack | rust |
|---|---|---|---|
| clean | 900 | 20 | 10 |
| crack | 15 | 30 | 5 |
| rust | 5 | 0 | 15 |

Compute pixel accuracy, the IoU of each class, mean IoU and the Dice score of the crack class. Compare with a model that answers "clean" everywhere.

**8. U-Net sizes.** An encoder halves height and width three times with 2 by 2 max pooling, and the decoder doubles them three times, concatenating the encoder maps of the same level.

1. The input is 128 by 128 and the three encoder levels have 16, 32 and 64 channels, with 128 at the bottom. The decoder upsamples without changing channels, then concatenates. How many channels enter the first convolution of each decoder level, if each level outputs as many channels as its encoder partner?
2. What goes wrong with a 100 by 100 input? Give two fixes.

**9. Heatmaps and OKS.**

1. A heatmap with stride 4 has its largest value in column 7. The logarithms of the values in columns 6, 7 and 8 of that row are $-0.72$, $-0.02$ and $-0.22$. Refine the column and give the position in image pixels, using the convention that cell $u$ stands for position $4u$.
2. A predicted keypoint is 8 pixels from the truth. The object's area is 6400 and the keypoint's constant is $k = 0.1$. What is its OKS term? Does it pass PCK with reference length 50 and $\alpha = 0.1$?

## Harder

**10. Pairwise GIoU.** Write `giou(a, b)` in NumPy for boxes of shape $(n, 4)$ and $(m, 4)$, returning $(n, m)$. Check it against `torchvision.ops.generalized_box_iou` on random boxes. Then find a pair of your boxes with IoU 0 and GIoU close to $-1$, and explain what makes it so low.

**11. A scorer with a hole.** The function below is meant to mark each prediction as a hit or a miss. Predictions arrive best first.

```python
import numpy as np
from torchvision.ops import box_iou
import torch


def mark_hits(predicted, truth, threshold=0.5):
    iou = box_iou(torch.tensor(predicted), torch.tensor(truth)).numpy()
    return (iou.max(axis=1) >= threshold).astype(int)


truth = [[0.0, 0, 10, 10], [20, 0, 30, 10], [40, 0, 50, 10]]
predicted = [[0.0, 0, 10, 10], [1, 0, 11, 10], [20, 0, 30, 10], [60, 0, 70, 10]]
```

1. Find the mistake and write the correct version.
2. Compute the all-point AP both ways for this data.
3. What is the worst that the faulty version can do with `predicted` made of ten copies of the first box?
