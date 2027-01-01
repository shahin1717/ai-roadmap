# Detection Segmentation and Pose

**Course:** [Deep Learning](../README.md) · **Hands-on:** [notebook.ipynb](notebook.ipynb) · **Practice:** [exercises](exercises/problems.md), [assignment](assignment.md)

A classifier can say that a photo of a workbench contains washers. It cannot say how many there are, where they lie or which pixels belong to each one. This topic covers models that answer those questions with boxes, masks and keypoints. You will build a small object detector, its scoring metric and the clean-up step that removes duplicate boxes.

## Learning goals

By the end of this topic you can:

- say what a detection, segmentation or pose model outputs, with shapes;
- convert between box formats and compute IoU by hand and in NumPy;
- explain how a grid detector assigns objects to cells and turns its outputs back into boxes;
- write non-maximum suppression and average precision from scratch;
- choose losses and metrics for segmentation and keypoints, and say what each one hides;
- move boxes, masks and keypoints correctly when an image is mirrored.

## Prerequisites

- [Convolutional networks](../convolutional-networks/README.md): feature maps, [stride](../convolutional-networks/README.md#5-padding-stride-and-dilation), the [receptive field](../convolutional-networks/README.md#9-the-receptive-field) and [upsampling](../convolutional-networks/README.md#11-upsampling).
- [Logits and losses](../neural-network-basics/README.md#7-outputs-and-losses): binary and multiclass cross-entropy.
- [Precision and recall](../../machine-learning/knn-and-model-evaluation/README.md#8-the-confusion-matrix-precision-and-recall) and [metrics for rare positives](../../machine-learning/imbalanced-data/README.md#2-metrics-for-rare-positives).
- NumPy and PyTorch. torchvision checks our code, and one baseline uses SciPy (installed with scikit-learn).

## Outline

Boxes: [tasks](#1-one-image-several-questions), [formats](#2-boxes-and-their-formats), [IoU](#3-intersection-over-union), [localizer](#4-from-classifier-to-localizer). Detectors: [grid](#5-a-one-stage-grid-detector), [other designs](#6-anchors-two-stages-and-focal-loss), [NMS](#7-non-maximum-suppression), [average precision](#8-average-precision). Pixels and points: [segmentation](#9-segmentation), [keypoints](#10-keypoints-and-pose). Then a [mini-project](#mini-project-count-the-parts-on-a-tray).

> [!NOTE]
> **Concept ownership.** This topic teaches boxes, IoU, non-maximum suppression, mean average precision, masks and keypoints (see the [ownership map](../../docs/design-notes.md)).

| Left for later | Where |
|---|---|
| Backbones, residual blocks, pretrained weights, fine-tuning | [CNN architectures](../cnn-architectures-and-transfer-learning/README.md) |
| Augmentation policies | [Augmentation and self-supervised learning](../augmentation-and-self-supervised-learning/README.md) |

## Key intuition

| Term | Meaning |
|---|---|
| bounding box | an upright rectangle around one object |
| ground truth | the labelled answer that a prediction is compared with, "truth" for short |
| backbone | the convolutional layers that turn an image into feature maps |
| head | the last layers, which turn features into one kind of output |
| mask | a grid the size of the image that marks the pixels of a class or object |
| keypoint | a named point, such as a left eye or the tip of a tool |

All images and numbers here are invented. Run the code blocks in order in one Python session. Trained results differ a little between machines and library versions.

### 1. One image, several questions

![Four panels of one drawn tray with a ring, two discs and two touching squares: labelled boxes, a mask with one colour per class, a mask with one colour per object, and a marker at each object's centre and right edge.](assets/tasks.png)

For an image of height $H$ and width $W$, with $n$ objects found and $C$ classes:

| Task | Question | Output for one image |
|---|---|---|
| classification | what is in it? | $C$ scores |
| localization | where is the one object? | $C$ scores and 4 numbers |
| object detection | what is where? | $n$ boxes, each with 4 numbers, a class and a score |
| semantic segmentation | which class is each pixel? | $H \times W$ class numbers |
| instance segmentation | which pixels are each object? | $n$ masks of $H \times W$, each with a class and a score |
| panoptic segmentation | both, for every pixel | $H \times W$ pairs (class, object number) |
| keypoint detection, pose | where are the named points? | $n \times K \times 2$ positions for $K$ points, plus visibility or scores |

The class mask cannot separate two touching objects of one class, and the instance mask can. The number $n$ changes from image to image, while a network produces tensors of fixed size. Much of detection is about bridging that gap. In panoptic segmentation, countable things such as washers get object numbers, and uncountable "stuff" such as the tray surface does not.

**Check yourself:** (1) Which task do you need to count cells that touch each other? (2) What shape are the logits of a semantic segmentation network for 8 images of 64 by 64 pixels and 3 classes?

<details><summary>Answers</summary>

(1) Instance segmentation, or detection if boxes are enough. (2) $(8, 3, 64, 64)$.
</details>

### 2. Boxes and their formats

Image coordinates start at the **top left**: $x$ grows to the right and $y$ grows **downwards**. A box is four numbers, and libraries disagree about which four. **Corner** form is $(x_1, y_1, x_2, y_2)$, called `xyxy` in torchvision. Other tools use a corner and a size, $(x_1, y_1, w, h)$, or a centre and a size, $(c_x, c_y, w, h)$. A **normalized** box divides $x$ values by the image width and $y$ values by the height.

From the centre form, $x_1 = c_x - w/2$ and $x_2 = c_x + w/2$, and the same for $y$. Back again, $c_x = (x_1 + x_2)/2$ and $w = x_2 - x_1$. In an image 200 wide and 100 high, the corner box $(10, 20, 50, 80)$ has centre $(30, 50)$ and size $(40, 60)$, which normalizes to $(0.15, 0.5, 0.2, 0.6)$. `torchvision.ops.box_convert` does these conversions.

This page uses corners in pixels, with coordinates that mark pixel **edges**, so a box has width $x_2 - x_1$. Some older tools count pixel indices and use $x_2 - x_1 + 1$.

The usual bugs raise no error: feeding one format to code that expects another, indexing `image[x, y]` when the array is `image[row, column]`, and resizing or mirroring an image while leaving its boxes alone. For a horizontal flip of width $W$, a box becomes $(W - x_2, y_1, W - x_1, y_2)$, with the two $x$ values swapping places. Draw boxes on their images before you train anything.

**Check yourself:** (1) Convert the corner box $(0, 10, 30, 50)$ to centre and size. (2) Which slice crops it from a grayscale array `image`?

<details><summary>Answers</summary>

(1) $(15, 30, 30, 40)$. (2) `image[10:50, 0:30]`: rows are $y$ and come first.
</details>

### 3. Intersection over union

How close is a predicted box to the true one? **Intersection over union** (IoU) divides the area two boxes share by the area they cover together. It is 1 for identical boxes, 0 for boxes that do not overlap, and unchanged when both are scaled: $`\text{IoU} = |A \cap B| \,/\, (|A| + |B| - |A \cap B|)`$.

By hand, take $A = (1, 1, 5, 4)$ and $B = (3, 2, 7, 6)$. The shared part runs from the larger left edge, 3, to the smaller right edge, 5, and from 2 to 4 vertically, so its area is $2 \times 2 = 4$. The areas are 12 and 16, the union is $12 + 16 - 4 = 24$, and the IoU is $4/24 = 1/6$.

The trap is boxes that do not overlap at all. For $(0, 0, 2, 2)$ and $(3, 3, 5, 5)$, "smaller right edge minus larger left edge" is $2 - 3 = -1$, and so is the height. Their product is a **positive** area of 1, and the formula reports an IoU of $1/7$ for boxes that are far apart. Clip each side at zero first.

The vectorized version compares every box in one set with every box in another. `a[:, None, :2]` has shape $(n, 1, 2)$, so broadcasting it against $(1, m, 2)$ gives all $n \times m$ pairs:

```python
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision import ops


def box_iou(a, b):
    """IoU of every box in a (n, 4) with every box in b (m, 4), corners. Returns (n, m)."""
    top_left = np.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(bottom_right - top_left, 0, None)          # no negative sides
    inter = wh[..., 0] * wh[..., 1]
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter)


print(box_iou(np.array([[1.0, 1, 5, 4]]), np.array([[3.0, 2, 7, 6], [1, 1, 5, 4], [6, 5, 8, 7]])).round(4).tolist())
rng = np.random.default_rng(0)
xy = rng.uniform(0, 80, (2, 50, 2))
a, b = (np.concatenate([c, c + rng.uniform(1, 40, (50, 2))], axis=1) for c in xy)
print("same as torchvision:", np.allclose(box_iou(a, b), ops.box_iou(torch.from_numpy(a), torch.from_numpy(b))))
```

```text
[[0.1667, 1.0, 0.0]]
same as torchvision: True
```

**Check yourself:** (1) A $2 \times 2$ box lies wholly inside a $4 \times 4$ box. What is the IoU? (2) Two equal squares are shifted by half a side. What is the IoU?

<details><summary>Answers</summary>

(1) $4/16 = 0.25$. (2) The shared area is half a square and the union is one and a half, so $1/3$.
</details>

### 4. From classifier to localizer

When each image holds exactly one object, give the [backbone](../convolutional-networks/README.md#10-a-cnn-layer-by-layer) two heads: one for class logits and one for four box numbers. Train both with one summed loss, $`L = L_{\text{class}} + \lambda L_{\text{box}}`$, where $\lambda$ balances them.

The box head needs to know **where** things are, so do not put [global pooling](../convolutional-networks/README.md#8-pooling) before it. Flatten the maps instead, or keep them as maps, as section 5 does.

**Smooth L1** is the usual box loss. For an error $e$ and a switch point $\beta$, it is $`0.5\,e^2/\beta`$ when $|e| < \beta$ and $`|e| - 0.5\,\beta`$ otherwise. With $\beta = 1$, errors of 0.2, 0.5 and 3 cost 0.02, 0.125 and 2.5. Small errors follow a square and large ones grow only linearly, so one bad label cannot dominate.

Smooth L1 treats the four numbers separately, but you score boxes by IoU. **IoU losses** use $1 - \text{IoU}$ directly. That is 1 for any two boxes that do not touch, however far apart, so it gives no gradient to follow. **Generalized IoU** (GIoU) also subtracts the fraction of the smallest enclosing box that neither box covers. For a box at $(0, 0, 2, 2)$, the GIoU loss is 1.68 against $(3, 3, 5, 5)$ and 1.92 against $(8, 8, 10, 10)$, while the IoU loss is 1 for both. DIoU and CIoU add terms for the distance between centres and for shape.

**Check yourself:** (1) Smooth L1 with $\beta = 1$ for an error of $-4$? (2) Why can't this localizer handle a tray with five washers?

<details><summary>Answers</summary>

(1) $4 - 0.5 = 3.5$. (2) It has one class output and one box output, whatever the image holds.
</details>

### 5. A one-stage grid detector

For several objects you could run a localizer on every window of the image. A 64 pixel window moved 8 pixels at a time across a 640 by 640 image has $73^2 = 5329$ positions, and you would repeat that for several sizes and shapes. That is **sliding window** detection, and it is slow because overlapping windows recompute the same features again and again.

A convolutional network shares that work. Our 64 by 64 images pass through three 2 by 2 poolings, so the last map is 8 by 8. Read it as a **grid** of cells, each 8 pixels wide. A last 1 by 1 convolution gives every cell 8 numbers in one pass:

| Channels | Meaning | Decoded as |
|---|---|---|
| 0 | objectness: is an object centred here? | sigmoid |
| 1, 2 | where the centre lies inside the cell | sigmoid, then cell size |
| 3, 4 | width and height relative to a prior of 14 pixels | $`14\,e^{t}`$ |
| 5 to 7 | class logits: ring, disc, square | softmax |

![A drawn tray with an 8 by 8 grid. Three cells are shaded, one around the centre of each of a ring, a square and a disc, and each object is outlined by its box.](assets/grid.png)

*Only the cell that holds an object's centre is taught to report it, even when the object covers many cells.*

**Target assignment** decides what each cell should say. An object goes to column $\lfloor c_x/8 \rfloor$ and row $\lfloor c_y/8 \rfloor$. For the ring below that is column 1 and row 2, its place inside the cell is $13/8 - 1 = 0.625$ and $21/8 - 2 = 0.625$, and its size target is $\ln(10/14) = -0.336$ for width and height.

| Object (centre, side) | Column, row | Place in the cell | Size target |
|---|---|---|---|
| ring, $(13, 21)$, 10 | 1, 2 | 0.625, 0.625 | $-0.336$ |
| square, $(44, 30)$, 16 | 5, 3 | 0.5, 0.75 | 0.134 |
| disc, $(50, 52)$, 12 | 6, 6 | 0.25, 0.5 | $-0.154$ |

The other 61 cells get objectness 0 and no box or class target.

```python
STRIDE, GRID, PRIOR = 8, 8, 14.0


def make_targets(boxes, labels):
    n = len(boxes)
    obj = torch.zeros(n, GRID, GRID)
    box = torch.zeros(n, 4, GRID, GRID)
    cls = torch.zeros(n, GRID, GRID, dtype=torch.long)
    for i, (image_boxes, image_labels) in enumerate(zip(boxes, labels)):
        for (x1, y1, x2, y2), k in zip(image_boxes, image_labels):
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            col, row = int(cx // STRIDE), int(cy // STRIDE)
            obj[i, row, col] = 1
            box[i, :, row, col] = torch.tensor([cx / STRIDE - col, cy / STRIDE - row,
                                                np.log((x2 - x1) / PRIOR), np.log((y2 - y1) / PRIOR)])
            cls[i, row, col] = int(k)
    return obj, box, cls
```

The **loss** adds three parts. Objectness uses [binary cross-entropy](../neural-network-basics/README.md#7-outputs-and-losses) over all cells, with object cells weighted up because they are rare. Box and class losses count **only** at object cells. **Decoding** reverses the assignment and scores each cell by objectness times class probability:

```python
def detector_loss(out, obj, box, cls):
    at = obj == 1
    obj_loss = F.binary_cross_entropy_with_logits(out[:, 0], obj, pos_weight=torch.tensor(5.0))
    p = out.permute(0, 2, 3, 1)[at]                         # (objects, 8)
    t = box.permute(0, 2, 3, 1)[at]
    predicted = torch.cat([p[:, 1:3].sigmoid(), p[:, 3:5]], dim=1)
    box_loss = F.smooth_l1_loss(predicted, t, beta=0.1)
    return obj_loss + 5 * box_loss + F.cross_entropy(p[:, 5:], cls[at])


def decode(out):
    """(n, 8, 8, 8) raw outputs to boxes (n, 8, 8, 4), scores and labels (n, 8, 8)."""
    prob, label = out[:, 5:].softmax(dim=1).max(dim=1)
    rows, cols = torch.meshgrid(torch.arange(GRID), torch.arange(GRID), indexing="ij")
    cx = (cols + out[:, 1].sigmoid()) * STRIDE
    cy = (rows + out[:, 2].sigmoid()) * STRIDE
    w, h = PRIOR * out[:, 3].exp(), PRIOR * out[:, 4].exp()
    boxes = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=-1)
    return boxes, out[:, 0].sigmoid() * prob, label
```

The notebook checks that outputs built from the targets decode to the original boxes. One limit is visible already: two objects with centres in the same cell share one target, and one of them is lost.

**Check yourself:** (1) Which cell gets an object centred at $(40, 7)$? (2) Why must the box loss skip empty cells?

<details><summary>Answers</summary>

(1) Column 5, row 0. (2) There is no true box there, and the network would be pushed towards an invented target of zeros.
</details>

### 6. Anchors, two stages and focal loss

Our single prior of 14 pixels is a very small case of **anchors**: reference boxes of several sizes and shapes at every cell, each with its own score and correction. In training, an anchor counts as an object if its IoU with a true box is high, as background if it is low, and is ignored in between. Small objects get lost on a coarse grid, so a **feature pyramid network** upsamples the coarse maps, adds them to finer ones and detects on several levels.

**Two-stage** detectors first propose regions that might hold something, then classify and refine each. **One-stage** detectors, like our grid, skip the proposals.

| Detector | Main idea, and what it removed |
|---|---|
| R-CNN (2013) | about 2000 hand-built proposals, each resized and run through a CNN; removed hand-designed features |
| Fast R-CNN (2015) | one CNN pass, proposals cut from the feature map; removed the repeated passes and separate training stages |
| Faster R-CNN (2015) | a **region proposal network** scores anchors on the same map; removed the external proposals |
| YOLO (2015 onwards), SSD (2015) | boxes and classes in one pass, from a grid or from anchors on several maps |
| RetinaNet (2017) | one stage with a feature pyramid, dense anchors and focal loss |
| FCOS, CenterNet (2019) | anchor-free: distances to the box sides, or centres as heatmap peaks |
| DETR (2020) | a [transformer](../transformers/README.md) predicts a set of boxes matched one to one with the truth, with no NMS |

Cutting a proposal out of a feature map needs a fixed output size. **RoI pooling** (RoI means region of interest) rounds the box to whole cells and max pools. A box from 35 to 99 pixels on a map of stride 16 spans 2.1875 to 6.1875 cells, and rounding moves it. **RoI align** samples the map at the exact positions with bilinear interpolation. The shift barely matters for a class label and matters a lot for a pixel mask.

A dense detector scores many thousands of positions, and nearly all are easy background. Write $p_t$ for the probability given to the correct answer: $p$ for an object and $1 - p$ for background. Cross-entropy is $-\ln p_t$. **Focal loss** shrinks it when the model is already right:

```math
\text{FL}(p_t) = -\alpha_t\,(1 - p_t)^{\gamma}\,\ln p_t
```

With $\gamma = 0$ and $\alpha_t = 1$ it is cross-entropy, and $\alpha_t$ is an optional class weight. Take 100000 easy background positions with $p_t = 0.99$ and 10 missed objects with $p_t = 0.1$:

| Total loss | Background | Objects | Share of the objects |
|---|---|---|---|
| cross-entropy | 1005 | 23 | 2% |
| focal, $\gamma = 2$, $\alpha_t = 1$ | 0.10 | 18.7 | over 99% |

With cross-entropy the gradient is mostly about background. `ops.sigmoid_focal_loss` uses $\gamma = 2$ and $\alpha = 0.25$ by default, with $\alpha_t$ equal to $\alpha$ for objects and $1 - \alpha$ for background. The RetinaNet paper also starts the output bias so that each position first predicts an object with probability 0.01.

**Check yourself:** (1) What did Faster R-CNN compute with a network that Fast R-CNN took from outside? (2) By what factor does $\gamma = 2$ scale the loss at $p_t = 0.5$?

<details><summary>Answers</summary>

(1) The region proposals. (2) 0.25.
</details>

### 7. Non-maximum suppression

Neighbouring positions often report the same object. **Non-maximum suppression** (NMS) is the greedy clean-up. Keep the remaining box with the highest score, delete every remaining box whose IoU with it is above a threshold, and repeat until none remain.

```python
def nms(boxes, scores, threshold=0.5):
    order = np.argsort(-scores, kind="stable")          # best first
    keep = []
    while len(order):
        best, rest = order[0], order[1:]
        keep.append(int(best))
        order = rest[box_iou(boxes[best:best + 1], boxes[rest])[0] <= threshold]
    return np.array(keep, dtype=int)


found = np.array([[10, 10, 30, 30], [12, 11, 32, 31], [9, 13, 29, 33], [40, 40, 60, 60], [43, 40, 63, 60]], float)
scores = np.array([0.9, 0.8, 0.6, 0.7, 0.95])
print("kept:", nms(found, scores).tolist())
many = np.random.default_rng(1).random(50)              # scores for the 50 random boxes a
theirs = ops.nms(torch.from_numpy(a), torch.from_numpy(many), 0.5).numpy()
print("same as torchvision on 50 boxes:", np.array_equal(nms(a, many), theirs))
```

```text
kept: [4, 0]
same as torchvision on 50 boxes: True
```

By hand: box 4 has the top score, 0.95, and removes box 3 (IoU 0.74). The best box left is box 0, which removes boxes 1 and 2 (IoU 0.75 and 0.68).

**Class-wise** NMS (`batched_nms`) runs separately for each class, so a cup in front of a plate does not delete the plate.

NMS cannot tell a duplicate from a second object. Two discs that overlap with IoU above the threshold come out as one, and raising the threshold to keep both also keeps more duplicates. **Soft-NMS** lowers the scores of overlapping boxes instead of deleting them. NMS also cannot repair a confident wrong box.

**Check yourself:** (1) What does threshold 1.0 do with our rule "delete if above"? (2) In the five boxes, what is kept at threshold 0.7?

<details><summary>Answers</summary>

(1) Nothing is deleted, since no IoU exceeds 1. (2) Boxes 4, 0 and 2. Box 3 (0.74) and box 1 (0.75) go, while box 2 has only 0.68 with box 0.
</details>

### 8. Average precision

To score a detector, sort **all** its predictions of one class, over all test images, by score. Go down the list. A prediction is a **true positive** if it has IoU of at least a threshold, often 0.5, with a true box in its image that no earlier prediction has claimed. Otherwise it is a **false positive**, so a duplicate counts against you. True boxes that nobody claims lower recall.

**Average precision** (AP) summarizes the precision-recall curve of that list, after replacing each precision by the best precision at that recall **or higher** (the envelope). Take 4 true objects and 6 predictions:

| Rank | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| true positive? | yes | yes | no | yes | no | no |
| precision | 1.00 | 1.00 | 0.67 | 0.75 | 0.60 | 0.50 |
| recall | 0.25 | 0.50 | 0.50 | 0.75 | 0.75 | 0.75 |

Recall rises by a quarter at ranks 1, 2 and 4, where the envelope is 1, 1 and 0.75. The last quarter is never found and adds 0. So AP $= 0.25 \times (1 + 1 + 0.75) = 0.6875$.

```python
def ap_from_hits(hits, total):
    """hits: 1 (true positive) or 0 for each prediction, best score first. total: true objects."""
    recall = np.cumsum(hits) / total
    precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]      # best precision here or further on
    return float(np.sum(np.diff(recall, prepend=0) * envelope))  # area under the envelope


print(ap_from_hits(np.array([1, 1, 0, 1, 0, 0]), 4))
```

```text
0.6875
```

Conventions differ. COCO's code instead averages the envelope at 101 recall levels, which here gives $(51 \times 1 + 25 \times 0.75)/101 = 0.6906$. Pascal VOC used 11 levels before 2010, giving $(6 + 2 \times 0.75)/11 = 0.6818$, and then took all points. This page uses **all points** and IoU of at least 0.5 unless stated.

**Mean average precision** (mAP) is the mean of AP over classes. "mAP@0.5" fixes the IoU threshold at 0.5. The main COCO figure, which COCO calls simply AP, also averages over thresholds 0.50, 0.55, up to 0.95, so it rewards tight boxes. Always say which one you report.

**Check yourself:** (1) Does a false positive ranked below the last true positive change AP? (2) Every box is right but only half of the objects are found. What is the AP?

<details><summary>Answers</summary>

(1) No, under the envelope definition. Precision at a fixed score threshold would drop. (2) 0.5.
</details>

### 9. Segmentation

**Semantic segmentation** is classification at every pixel. Logits have shape $(N, C, H, W)$, targets $(N, H, W)$, and `F.cross_entropy` accepts exactly these. A network first shrinks the image (the **encoder**), which builds context and loses position, then grows it back (the **decoder**) with [upsampling](../convolutional-networks/README.md#11-upsampling). **U-Net** adds **skip connections**: each decoder level concatenates the encoder maps of the same size, so fine edges reach the output.

**Metrics** differ in what they hide. **Pixel accuracy** is the share of pixels that are right. The **IoU** of a class is the IoU of section 3 on pixel sets, $TP/(TP + FP + FN)$, and **mean IoU** averages it over classes. The **Dice** score is $2TP/(2TP + FP + FN)$, which equals $`2\,\text{IoU}/(1 + \text{IoU})`$. Take a thin object of 5 pixels in a 10 by 10 image, and two predictions: nothing at all, or 6 pixels of which 3 are right.

| Prediction | Pixel accuracy | Object IoU | Mean IoU | Dice |
|---|---|---|---|---|
| nothing | 0.95 | 0 | 0.475 | 0 |
| 3 right, 3 wrong, 2 missed | 0.95 | 0.375 | 0.662 | 0.545 |

Both are 95% accurate, and one of them found nothing. This is [class imbalance](../../machine-learning/imbalanced-data/README.md#2-metrics-for-rare-positives) at pixel level. Remedies in training are a weighted cross-entropy, focal loss, more crops that contain the rare class, and **Dice loss**: $1$ minus a Dice score computed from probabilities, so that it has a gradient. For this image, logits of $-6$ everywhere cost only 0.30 in binary cross-entropy and 0.84 in Dice loss (with 1 added to the top and bottom). Training often adds the two losses.

**Instance segmentation** must also separate objects. **Mask R-CNN** adds a third head to Faster R-CNN, which predicts a small mask per class for each region, with a sigmoid at every pixel. Only the mask of the true class enters the loss, so classes do not compete inside it. Its features are cut out with RoI align.

**Check yourself:** (1) A prediction has IoU 0.5 for a class. What is its Dice score? (2) Why report IoU per class as well as the mean?

<details><summary>Answers</summary>

(1) $2 \times 0.5 / 1.5 = 2/3$. (2) A large, easy class can hide a poor score on a rare one.
</details>

### 10. Keypoints and pose

**Pose estimation** finds named points, such as the joints of a person. One option is to regress $K \times 2$ coordinates. The more common one predicts a **heatmap** per keypoint, with a high value where the point is. The target is a Gaussian bump around the true point $(u^*, v^*)$, that is $`h(u, v) = \exp(-((u - u^*)^2 + (v - v^*)^2) / (2\sigma^2))`$.

**Decoding** takes the position of the largest value. Heatmaps are usually smaller than the image. At stride 4, a true point at image position $(37, 22)$ sits at heatmap position $(9.25, 5.5)$. The largest cell is $(9, 5)$, which decodes to $(36, 20)$, an error of 2.24 pixels.

The neighbours of the peak hold the missing fraction. With $\ell_{-1}, \ell_0, \ell_{+1}$ the **logarithms** of the values left of, at and right of the peak, a parabola through them has its top at the offset $`\delta = (\ell_{-1} - \ell_{+1}) / (2\,(\ell_{-1} - 2\ell_0 + \ell_{+1}))`$, and the same holds along the other axis. For a clean Gaussian this is exact: here the refined answer is $(37, 22)$. A trained network's maps are noisier, so it removes only part of the error.

With several people, **top-down** methods detect each person and run a single-person model on each crop. Their cost grows with the number of people, and a missed person has no pose. **Bottom-up** methods find all joints at once and then group them, as OpenPose does with fields that point along each limb.

Each labelled point carries a **visibility** flag. In COCO, 0 means not labelled, 1 labelled but hidden and 2 visible. Leave points with flag 0 out of the loss and the metric, or the model learns that they sit at $(0, 0)$.

**PCK** (percentage of correct keypoints) counts a point as correct if its error is at most $\alpha$ times a reference length, such as the torso or head size. **OKS** (object keypoint similarity, used by COCO) gives each labelled point $\exp(-d^2 / (2 s^2 k^2))$ and averages. Here $d$ is the error in pixels, $s^2$ the object's area, and $k$ a constant per keypoint, larger for points that people label less precisely. With area 10000, a wrist ($k = 0.124$) that is 10 pixels off scores $\exp(-100 / (2 \times 10000 \times 0.124^2)) = 0.72$. A hip ($k = 0.214$) that is 15 pixels off scores 0.78, higher despite the larger error. PCK with a 12 pixel limit would pass the wrist and fail the hip.

**Mirroring moves the labels.** For an image of width $W$, with coordinates at pixel edges, a box $(x_1, y_1, x_2, y_2)$ becomes $(W - x_2, y_1, W - x_1, y_2)$, so the two $x$ values swap places. A mask is reversed along its width. A keypoint at $x$ moves to $W - x$, and **left and right names swap**, because the mirror image of a left eye is a right eye. Crops, rotations and resizing need the same care. Which changes to use is [augmentation](../augmentation-and-self-supervised-learning/README.md).

**Check yourself:** (1) What does OKS give a perfect prediction? (2) Flip the box $(0, 2, 10, 8)$ in an image of width 100.

<details><summary>Answers</summary>

(1) 1. (2) $(90, 2, 100, 8)$.
</details>

## Mini-project: count the parts on a tray

A camera looks down on a tray of rings, discs and square plates. The pictures are 64 by 64, with 3 to 6 parts of different sizes, some touching or overlapping, plus noise, uneven light and bright scratches.

```python
from scipy import ndimage


def draw_tray(rng):
    """An image, its boxes (n, 4) as corners and labels: 0 ring, 1 disc, 2 square."""
    y, x = np.mgrid[0:64, 0:64] + 0.5                       # pixel centres
    image = rng.uniform(0.05, 0.25) + rng.uniform(-0.1, 0.1) * (x + y) / 64
    boxes, labels = [], []
    for _ in range(rng.integers(3, 7)):
        for attempt in range(50):                           # find a spot that overlaps little
            r = rng.uniform(4, 11)                          # half of the side
            cx, cy = rng.uniform(r, 64 - r, 2)
            if all(max(abs(cx - (a + c) / 2), abs(cy - (b + d) / 2)) > 0.8 * (r + (c - a) / 2)
                   for a, b, c, d in boxes):
                break
        else:
            continue
        kind, dist = int(rng.integers(3)), np.hypot(x - cx, y - cy)
        inside = [(dist <= r) & (dist >= 0.5 * r), dist <= r,
                  np.maximum(abs(x - cx), abs(y - cy)) <= r][kind]
        image = np.where(inside, rng.uniform(0.4, 0.95), image)
        boxes.append([cx - r, cy - r, cx + r, cy + r])
        labels.append(kind)
    for _ in range(4):                                      # scratches
        (ax, ay), (bx, by) = rng.uniform(0, 64, (2, 2))
        t = np.clip(((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / ((bx - ax) ** 2 + (by - ay) ** 2), 0, 1)
        image = np.where(np.hypot(x - ax - t * (bx - ax), y - ay - t * (by - ay)) < 0.7,
                         rng.uniform(0.4, 0.8), image)
    image = np.clip(image + rng.normal(0, 0.12, image.shape), 0, 1)
    return image.astype(np.float32), np.array(boxes), np.array(labels)


def make_trays(n, seed):
    rng = np.random.default_rng(seed)
    images, boxes, labels = zip(*(draw_tray(rng) for _ in range(n)))
    return torch.from_numpy(np.stack(images))[:, None], list(boxes), list(labels)


train_x, train_boxes, train_labels = make_trays(1500, seed=1)
val_x, val_boxes, val_labels = make_trays(300, seed=2)
test_x, test_boxes, test_labels = make_trays(500, seed=3)
```

The **baseline** is classical image processing with no learning: smooth, keep pixels well above the median, remove thin lines, and call each connected blob one part. A blob with a hole is a ring, and otherwise its fill of the bounding box tells a disc from a square. Its one threshold is chosen on the validation set.

```python
def baseline(images, level):
    results = []
    for image in images[:, 0].numpy():
        smooth = ndimage.median_filter(image, 3)
        mask = ndimage.binary_opening(smooth > np.median(smooth) + level, np.ones((2, 2)))
        parts, _ = ndimage.label(mask)
        boxes, scores, labels = [], [], []
        for number, (rows, cols) in enumerate(ndimage.find_objects(parts), start=1):
            part, (h, w) = parts[rows, cols] == number, parts[rows, cols].shape
            if part.sum() >= 30:
                holed = ndimage.binary_fill_holes(part).sum() > 1.15 * part.sum()
                labels.append(0 if holed else 1 if part.mean() < 0.89 else 2)    # a disc fills 0.785
                boxes.append([cols.start, rows.start, cols.stop, rows.stop])
                scores.append(min(w, h) / max(w, h))                             # squarer ranks first
        results.append((np.array(boxes, float).reshape(-1, 4), np.array(scores), np.array(labels, int)))
    return results
```

**Evaluation** matches predictions to true boxes as in section 8 and calls `ap_from_hits`:

```python
def average_precision(results, boxes, labels, k, threshold=0.5):
    found = [(s, i, b) for i, (bs, ss, ls) in enumerate(results) for b, s, l in zip(bs, ss, ls) if l == k]
    found.sort(key=lambda item: -item[0])                    # best score first, over all images
    claimed = [np.zeros((ls == k).sum(), bool) for ls in labels]
    hits = np.zeros(len(found))
    for n, (_, i, b) in enumerate(found):
        true_boxes = boxes[i][labels[i] == k]
        if len(true_boxes):
            iou = np.where(claimed[i], 0, box_iou(b[None], true_boxes)[0])   # only unclaimed ones
            if iou.max() >= threshold:
                claimed[i][iou.argmax()] = True
                hits[n] = 1
    return ap_from_hits(hits, sum(len(c) for c in claimed))


def mean_ap(results, boxes, labels, threshold=0.5):
    return np.mean([average_precision(results, boxes, labels, k, threshold) for k in range(3)])


level = max([0.15, 0.2, 0.25, 0.3], key=lambda v: mean_ap(baseline(val_x, v), val_boxes, val_labels))
print(f"baseline on test: level {level}, mAP@0.5 {mean_ap(baseline(test_x, level), test_boxes, test_labels):.3f}")
```

```text
baseline on test: level 0.25, mAP@0.5 0.370
```

**The detector** is the grid of section 5 on a network with three poolings and under 100000 parameters. [Batch normalization](../regularization/README.md#5-batch-and-layer-normalization) and a one-cycle [learning-rate schedule](../optimization/README.md#4-learning-rate-and-schedules) help it train quickly, in about half a minute per seed on a laptop CPU. Detection keeps cells with a score above 0.05 and applies class-wise NMS.

```python
def block(i, o):
    return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU()]


def train(seed, epochs=10):
    torch.manual_seed(seed)
    model = nn.Sequential(*block(1, 16), nn.MaxPool2d(2), *block(16, 32), nn.MaxPool2d(2),
                          *block(32, 64), nn.MaxPool2d(2), *block(64, 64), *block(64, 64), nn.Conv2d(64, 8, 1))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    steps = epochs * len(range(0, len(train_x), 64))
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 0.01, total_steps=steps)
    targets = make_targets(train_boxes, train_labels)
    for _ in range(epochs):
        for batch in torch.randperm(len(train_x)).split(64):
            optimizer.zero_grad()
            detector_loss(model(train_x[batch]), *(t[batch] for t in targets)).backward()
            optimizer.step()
            schedule.step()
    return model.eval()


@torch.no_grad()
def detect(model, images, nms_iou=0.4):
    results = []
    for boxes, scores, labels in zip(*decode(model(images))):
        on = scores > 0.05
        b, s, l = boxes[on].numpy(), scores[on].numpy(), labels[on].numpy()
        if nms_iou is not None:
            keep = np.concatenate([np.flatnonzero(l == k)[nms(b[l == k], s[l == k], nms_iou)] for k in range(3)])
            b, s, l = b[keep], s[keep], l[keep]
        results.append((b, s, l))
    return results


print(f"true parts per image: {np.mean([len(l) for l in test_labels]):.2f}")
for seed in range(3):
    model = train(seed)
    kept, everything = detect(model, test_x), detect(model, test_x, nms_iou=None)
    strict = np.mean([mean_ap(kept, test_boxes, test_labels, t) for t in np.linspace(0.5, 0.95, 10)])
    print(f"seed {seed}: mAP@0.5 {mean_ap(kept, test_boxes, test_labels):.3f}  over thresholds {strict:.3f}  "
          f"without NMS {mean_ap(everything, test_boxes, test_labels):.3f}  "
          f"boxes over 0.5: {np.mean([(s > 0.5).sum() for _, s, _ in kept]):.2f} "
          f"(no NMS {np.mean([(s > 0.5).sum() for _, s, _ in everything]):.2f})")
```

```text
true parts per image: 4.40
seed 0: mAP@0.5 0.962  over thresholds 0.716  without NMS 0.955  boxes over 0.5: 4.27 (no NMS 4.65)
seed 1: mAP@0.5 0.960  over thresholds 0.715  without NMS 0.954  boxes over 0.5: 4.26 (no NMS 4.70)
seed 2: mAP@0.5 0.963  over thresholds 0.725  without NMS 0.956  boxes over 0.5: 4.29 (no NMS 4.72)
```

- The learned detector reaches about 0.96 against 0.37 for the baseline. The baseline has no way to split touching parts into two blobs.
- The stricter average is much lower, near 0.72, so many boxes that pass IoU 0.5 are not tight.
- NMS changes mAP only a little, because only one cell per object is taught to fire. It still matters for counting: without it there are about 4.7 boxes over 0.5 per image, against 4.4 true parts.

![Three noisy test images with true boxes dashed blue and predictions solid orange. In the first, overlapping parts are confused. In the second, two discs are called squares. In the third, a square is missed and one box is much too large.](assets/failures.png)

*Failures picked on purpose: these are among the test images with the most mistakes. Dashed boxes are the truth.*

## Common mistakes

- **Mixing box formats,** or transforming an image without its labels. Draw them to check.
- **Forgetting to clip the intersection** at zero.
- **Computing box or keypoint losses everywhere,** including empty cells and unlabelled points.
- **Comparing mAP values** computed with different IoU thresholds or interpolation rules.

## Why this matters for AI/ML

Boxes count products, masks measure areas and keypoints drive motion analysis. All are a backbone with task-specific heads, usually started from [pretrained weights](../cnn-architectures-and-transfer-learning/README.md). Match the metric to the decision: a counter cares about duplicates and misses at its score threshold, which mAP alone does not show. Pose sequences can also identify people by how they walk, so decide what may be recorded first ([responsible AI](../alignment-and-responsible-ai/README.md)).

## Summary

Detection predicts a variable number of boxes from fixed-size tensors. A grid detector gives each object to the cell holding its centre, and decoding reverses that assignment. IoU compares boxes, NMS removes duplicates, and average precision scores the ranked list under a stated rule. Two-stage detectors add a proposal step, and focal loss keeps easy background from swamping dense ones. Segmentation classifies pixels with an encoder, a decoder and skip connections. Pose models usually predict heatmaps. Every position label has to move with its image.

## Further reading

Free books, documentation and papers are in [resources.md](resources.md). [paper.md](paper.md) summarizes the Faster R-CNN paper.

## Practice

- [Notebook](notebook.ipynb): repeat the ideas on an invented pond, with a detector, a small U-Net and a keypoint heatmap model.

  | Lesson sections | Notebook sections |
  |---|---|
  | 2, 3, 5, 7, 8 | boxes and IoU, a grid detector, NMS and AP |
  | 6, 9, 10 | focal loss, a small U-Net, keypoint heatmaps, mirroring |

- [Exercises](exercises/problems.md) (with [solutions](exercises/solutions.md)): eleven problems, easy to harder.
- [Assignment](assignment.md): find pests on sticky traps and pass a checker.

---

[← Previous: CNN Architectures and Transfer Learning](../cnn-architectures-and-transfer-learning/README.md) | [Next: Augmentation and Self Supervised Learning →](../augmentation-and-self-supervised-learning/README.md)
