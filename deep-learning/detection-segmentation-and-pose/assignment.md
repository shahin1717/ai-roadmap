# Assignment: Count the Pests on a Sticky Trap

A grower hangs sticky cards between the plants and counts what lands on them, to decide when to act. Your job is to build a detector that draws a box round every insect on a card and says which of three kinds it is. Plan on three to four hours. You need NumPy, SciPy, PyTorch, torchvision and Matplotlib. Back to the [topic](README.md).

## The data

The data are invented. Each card is a 64 by 64 grayscale picture with two to five dark insects on a pale, unevenly lit surface:

- a **fly** is a thin ellipse,
- a **moth** is a wide triangle,
- a **beetle** is a rounder ellipse with a pale seam down its back.

Blades of grass and specks of dirt land on the card too, and they are not to be counted. Boxes are `x1, y1, x2, y2` in pixels, measured on pixel edges, so a single pixel in column 0 and row 0 has the box `0, 0, 1, 1`. Save this as `traps.py`.

```python
import numpy as np
import torch

PESTS = ["fly", "moth", "beetle"]
SIZE = 64


def draw_card(rng):
    """One card, its boxes (n, 4) as x1, y1, x2, y2 and its labels (n,)."""
    y, x = np.mgrid[0:SIZE, 0:SIZE] + 0.5
    card = rng.uniform(0.65, 0.85) + rng.uniform(-0.08, 0.08) * (x - y) / SIZE
    boxes, labels, placed = [], [], []
    for _ in range(rng.integers(2, 6)):
        for _try in range(50):
            r = rng.uniform(5, 9)                                    # half length
            cx, cy = rng.uniform(r, SIZE - r, 2)
            if all(np.hypot(cx - a, cy - b) > 0.9 * (r + c) for a, b, c in placed):
                break
        else:
            continue
        kind = int(rng.integers(len(PESTS)))
        turn = rng.uniform(0, 2 * np.pi)
        u = (x - cx) * np.cos(turn) + (y - cy) * np.sin(turn)        # along the insect
        v = (y - cy) * np.cos(turn) - (x - cx) * np.sin(turn)        # across it
        if kind == 0:                                                # fly: a thin ellipse
            body = (u / r) ** 2 + (v / (0.45 * r)) ** 2 <= 1
        elif kind == 1:                                              # moth: a wide triangle
            body = (u >= -0.6 * r) & (u <= r) & (np.abs(v) <= 0.6 * (r - u))
        else:                                                        # beetle: round, with a seam
            body = (u / (0.85 * r)) ** 2 + (v / (0.75 * r)) ** 2 <= 1
        shade = rng.uniform(0.1, 0.4)
        card = np.where(body, shade, card)
        if kind == 2:
            card = np.where(body & (np.abs(v) < 0.7), shade + 0.35, card)
        rows, cols = np.nonzero(body)                                # the box of the drawn pixels
        boxes.append([cols.min(), rows.min(), cols.max() + 1, rows.max() + 1])
        labels.append(kind)
        placed.append((cx, cy, r))
    for _ in range(3):                                               # blades of grass
        (ax, ay), (bx, by) = rng.uniform(0, SIZE, (2, 2))
        t = np.clip(((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / ((bx - ax) ** 2 + (by - ay) ** 2), 0, 1)
        card = np.where(np.hypot(x - ax - t * (bx - ax), y - ay - t * (by - ay)) < 0.6,
                        rng.uniform(0.3, 0.5), card)
    for sx, sy in rng.uniform(0, SIZE, (12, 2)):                     # specks of dirt
        card = np.where(np.hypot(x - sx, y - sy) < 1.2, rng.uniform(0.2, 0.5), card)
    card = np.clip(card + rng.normal(0, 0.08, card.shape), 0, 1)
    return card.astype(np.float32), np.array(boxes, np.float32), np.array(labels, np.int64)


def make_cards(n, seed):
    """Images (n, 1, 64, 64) in [0, 1], and lists of boxes and labels, one entry per image."""
    rng = np.random.default_rng(seed)
    images, boxes, labels = zip(*(draw_card(rng) for _ in range(n)))
    return torch.from_numpy(np.stack(images))[:, None], list(boxes), list(labels)
```

Train on `make_cards(1500, seed=1)` and make your choices with `make_cards(300, seed=2)`. The checker draws another set, which is your test set.

## Tasks

1. **Look.** Draw several cards with their boxes and class names. Report the smallest and largest box side in your training data.
2. **IoU.** Write `iou(a, b)` for two NumPy arrays of boxes, shapes `(n, 4)` and `(m, 4)`, returning shape `(n, m)`. Compare it with `torchvision.ops.box_iou` on random boxes, and make sure some of your pairs do not overlap.
3. **NMS.** Write `nms(boxes, scores, threshold)`. It returns the indices of the kept boxes, best score first, and drops a box when its IoU with a better kept box is above the threshold.
4. **Average precision.** Write `average_precision(hits, total)`. `hits` holds 1 for a correct detection and 0 for a wrong one, in order of falling score, and `total` is the number of true objects. Use all-point interpolation. Check it on a list you have worked by hand.
5. **Baseline.** With no learning, keep the dark pixels, group them into connected blobs and box each blob. Give each blob one class or all three, and report mAP at IoU 0.5 on the validation cards. Show where it goes wrong.
6. **Targets first.** Build a grid detector: choose a stride and a prior size, and turn the boxes into target tensors. Before training anything, decode the targets and check that you get the boxes back. How many insects share a cell with another one?
7. **Train.** Report mAP at 0.5 and at 0.75 on the validation cards, and show your worst images.
8. **Duplicates.** Evaluate with and without NMS. Report mAP and the number of boxes per image both times, and explain why one of them changes much more than the other.
9. **Move the labels.** Mirror the training cards left to right, together with their boxes, and train on both copies. Draw a few mirrored cards with their boxes first. Did the scores change by more than they change between two seeds?

## The checker

Put your final solution in `model.py`. It must define four functions: `iou`, `nms` and `average_precision` from tasks 2 to 4, and

```python
def fit(images, boxes, labels, seed):
    """Train a detector.

    images: float tensor (n, 1, 64, 64). boxes: list of n arrays (k, 4).
    labels: list of n integer arrays (k,), with 0 fly, 1 moth, 2 beetle.
    Return predict(images), which gives one (boxes, scores, labels) triple per image:
    arrays of shapes (k, 4), (k,) and (k,), with at most 100 boxes.
    """
```

The checker calls `torch.manual_seed(seed)` before each `fit`. Use `seed` for anything else that is random. Save this as `check.py` in the same folder and run `python check.py`. It first tests your three functions. Then it trains your detector three times and judges the **median** scores, so that one unlucky run does not decide the result. The script computes mAP itself: in order of falling score, each detection takes the unclaimed true box of its class that it overlaps most, if that IoU reaches the threshold.

```python
import numpy as np
import torch

from model import average_precision, fit, iou, nms
from traps import make_cards


def stop(message):
    raise SystemExit(f"FAIL: {message}")


def true_iou(a, b):
    wh = np.clip(np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2]), 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter)


def true_ap(hits, total):
    precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum(envelope * hits) / total)


# 1. your three functions
a = np.array([[0.0, 0, 10, 10], [2, 2, 6, 6], [20, 20, 30, 30], [10, 0, 20, 10]])
b = np.array([[5.0, 5, 15, 15], [0, 0, 10, 10], [14, 14, 18, 18]])
got = np.asarray(iou(a, b))
if got.shape != (4, 3) or not np.allclose(got, true_iou(a, b)):
    stop("iou is wrong. Try boxes that do not overlap, boxes inside boxes and a 4 against 3 call.")
rng = np.random.default_rng(0)
for _ in range(100):
    corner = rng.uniform(0, 40, (25, 2))
    boxes = np.concatenate([corner, corner + rng.uniform(5, 25, (25, 2))], axis=1)
    scores, limit = rng.random(25), float(rng.choice([0.3, 0.5, 0.7]))
    order, expected = list(np.argsort(-scores)), []
    while order:
        expected.append(int(order.pop(0)))
        order = [i for i in order if true_iou(boxes[expected[-1:]], boxes[i:i + 1])[0, 0] <= limit]
    if [int(i) for i in nms(boxes, scores, limit)] != expected:
        stop("nms is wrong: return the kept indices, best score first")
    hits = (rng.random(20) < 0.6).astype(float)
    total = int(hits.sum()) + int(rng.integers(0, 4)) + 1
    if not np.isclose(average_precision(hits, total), true_ap(hits, total)):
        stop("average_precision is wrong: use the all-point rule, and count missed objects in total")
print("iou, nms and average_precision: ok")


# 2. your detector
def score(results, boxes, labels, threshold):
    values = []
    for k in range(3):
        found = [(s, i, b) for i, (bs, ss, ls) in enumerate(results)
                 for b, s, l in zip(bs, ss, ls) if l == k]
        found.sort(key=lambda item: -item[0])
        claimed = [np.zeros((ls == k).sum(), bool) for ls in labels]
        hits = np.zeros(len(found))
        for n, (_, i, box) in enumerate(found):
            truth = boxes[i][labels[i] == k]
            if len(truth):
                overlap = np.where(claimed[i], 0, true_iou(box[None], truth)[0])
                if overlap.max() >= threshold:
                    claimed[i][overlap.argmax()] = True
                    hits[n] = 1
        values.append(true_ap(hits, sum(len(c) for c in claimed)))
    return float(np.mean(values))


def duplicates(results):
    count = 0
    for boxes, _, labels in results:
        if len(boxes):
            close = (true_iou(boxes, boxes) > 0.6) & (labels[:, None] == labels[None, :])
            count += int(np.triu(close, 1).sum())
    return count


train_x, train_boxes, train_labels = make_cards(1500, seed=1)
test_x, test_boxes, test_labels = make_cards(500, seed=900)
rows = []
for seed in (0, 1, 2):
    torch.manual_seed(seed)
    predict = fit(train_x.clone(), [b.copy() for b in train_boxes], [l.copy() for l in train_labels], seed)
    results = predict(test_x.clone())
    if len(results) != len(test_x):
        stop(f"predict must return one entry per image, got {len(results)} for {len(test_x)}")
    results = [(np.asarray(b, float).reshape(-1, 4), np.asarray(s, float).reshape(-1),
                np.asarray(l).reshape(-1).astype(int)) for b, s, l in results]
    if any(not len(b) == len(s) == len(l) for b, s, l in results):
        stop("boxes, scores and labels of an image must have the same length")
    if max(len(s) for _, s, _ in results) > 100:
        stop("return at most 100 boxes per image")
    rows.append((score(results, test_boxes, test_labels, 0.5),
                 score(results, test_boxes, test_labels, 0.75), duplicates(results)))
    print(f"seed {seed}: mAP@0.5 {rows[-1][0]:.3f}  mAP@0.75 {rows[-1][1]:.3f}  duplicate pairs {rows[-1][2]}")

loose, tight = np.median([r[:2] for r in rows], axis=0)
print(f"median: mAP@0.5 {loose:.3f}, mAP@0.75 {tight:.3f}")
problems = []
if loose < 0.80:
    problems.append("median mAP@0.5 is below 0.80")
if tight < 0.45:
    problems.append("median mAP@0.75 is below 0.45")
if any(r[2] for r in rows):
    problems.append("some returned boxes of one class overlap with IoU above 0.6")
if problems:
    stop("; ".join(problems))
print("PASS")
```

To pass you need a median **mAP of 0.80 at IoU 0.5** and **0.45 at IoU 0.75**, and in no run may two returned boxes of the same class overlap with IoU above 0.6. The last rule is there because mAP hardly notices duplicates that rank low, while a grower counting insects would. Three training runs of a small network fit in a few minutes on a laptop CPU.

## What to hand in

`model.py`, the checker's output, and a short notebook or report with your pictures, the baseline score, the comparisons from tasks 8 and 9, and your answer to the question in task 6.
