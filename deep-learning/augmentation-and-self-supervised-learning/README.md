# Augmentation and Self-Supervised Learning

**Course:** [Deep Learning](../README.md) · **Hands-on:** [notebook.ipynb](notebook.ipynb) · **Practice:** [exercises](exercises/problems.md), [assignment](assignment.md)

Labelled examples are expensive, and unlabelled ones often pile up for free. This topic gets more out of both. Augmentation makes new training examples from the labelled ones you have, and self-supervised learning lets a network practise on unlabelled data before it sees a single label.

## Learning goals

By the end of this topic you can:

- write a geometric transform as a function on a batch of image tensors, and build a pipeline that is random for every example;
- choose the strength of augmentation by validation, and measure what test-time augmentation adds;
- train an encoder on a pretext task and judge its features with a linear probe, k-NN and fine-tuning;
- compute the contrastive NT-Xent loss by hand and in code;
- predict which information an encoder will ignore, and detect collapsed features.

## Prerequisites

- [Regularization](../regularization/README.md): [data augmentation and label-preserving changes](../regularization/README.md#6-data-augmentation), [mixup](../regularization/README.md#7-label-smoothing-mixup-and-noise) and batch normalization.
- [Convolutional Networks](../convolutional-networks/README.md) and [Optimization](../optimization/README.md) (mini-batches, AdamW).
- [k-NN and Model Evaluation](../../machine-learning/knn-and-model-evaluation/README.md) (validation sets, [data leakage](../../machine-learning/knn-and-model-evaluation/README.md#6-data-leakage)) and [softmax](../../machine-learning/logistic-regression-and-naive-bayes/README.md#6-more-than-two-classes-softmax).

## Outline

Augmentation: [transforms](#1-transforms-are-functions-on-tensors), [pipelines](#2-pipelines-and-ready-made-transforms), [strength](#3-how-strong-should-it-be). Without labels: [pretext tasks](#4-pretext-tasks-and-how-to-judge-them), [contrastive learning](#5-contrastive-learning), [what gets ignored](#6-augmentations-decide-what-features-ignore), [collapse](#7-collapse), [more methods and traps](#8-masked-images-pseudo-labels-and-leaks). Then a [mini-project](#9-mini-project-what-to-do-with-100-labels).

> [!NOTE]
> **Concept ownership.** This topic teaches augmentation policies and self-supervised learning. The idea of augmentation and mixup come from [Regularization](../regularization/README.md).

| Left for later | Where |
|---|---|
| Fine-tuning, frozen features, domain shift | [CNN Architectures and Transfer Learning](../cnn-architectures-and-transfer-learning/README.md) |
| Augmenting boxes, masks and keypoints | [Detection, Segmentation and Pose](../detection-segmentation-and-pose/README.md) |
| Masked language modelling | [Pretrained Language Models](../pretrained-language-models/README.md) |

## Key intuition

| Term | Meaning |
|---|---|
| augmentation | a random change to a training input that keeps what you want to predict |
| encoder | the part of a network that turns an input into a list of features |
| representation | that list of features |
| self-supervised learning | training on targets that the program builds from unlabelled data |
| invariance | the output stays the same when the input changes in some way |

Images are tensors of shape $(n, C, H, W)$: $n$ examples, $C$ colour channels, height $H$ and width $W$, with values from 0 to 1. The **logits** are raw outputs before softmax. The code blocks build on each other, so run them in order. All data are invented, and numbers from trained networks can differ a little between machines and library versions.

### 1. Transforms are functions on tensors

An office for lost property photographs every item on its shelf. There are five kinds of item in four colours, and a clerk has named 100 of the photos. Many more photos have no names. This block draws them all.

```python
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ITEMS = ["mug", "umbrella", "key", "glasses", "hat"]
COLOURS = np.array([(0.85, 0.25, 0.2), (0.2, 0.7, 0.3), (0.2, 0.35, 0.9), (0.9, 0.8, 0.2)])

def bar(u, v, x1, y1, x2, y2, r):                 # distance to a thick line segment
    dx, dy = x2 - x1, y2 - y1
    t = np.clip(((u - x1) * dx + (v - y1) * dy) / (dx**2 + dy**2), 0, 1)
    return np.hypot(u - x1 - t * dx, v - y1 - t * dy) - r

def ring(u, v, cx, cy, radius, r):
    return np.abs(np.hypot(u - cx, v - cy) - radius) - r

def box(u, v, cx, cy, w, h):
    return np.maximum(np.abs(u - cx) - w, np.abs(v - cy) - h)

def dome(u, v, radius):
    return np.maximum(np.hypot(u, v) - radius, v)

SHAPES = {  # the parts of each item, in units of its half-size; v points down
    "mug": [(box, -0.2, 0, 0.55, 0.7), (ring, 0.45, 0, 0.38, 0.11)],
    "umbrella": [(dome, 0.95), (bar, 0, 0, 0, 0.85, 0.09), (bar, 0, 0.85, -0.3, 0.85, 0.09)],
    "key": [(ring, 0, -0.55, 0.34, 0.14), (bar, 0, -0.2, 0, 0.95, 0.12),
            (bar, 0, 0.55, 0.45, 0.55, 0.11), (bar, 0, 0.92, 0.45, 0.92, 0.11)],
    "glasses": [(ring, -0.52, 0.1, 0.36, 0.1), (ring, 0.52, 0.1, 0.36, 0.1), (bar, -0.2, -0.1, 0.2, -0.1, 0.09)],
    "hat": [(box, 0, -0.1, 0.45, 0.45), (box, 0, 0.45, 0.95, 0.13)],
}

def outline(item, u, v):                          # negative inside the object
    return np.min([part(u, v, *sizes) for part, *sizes in SHAPES[item]], axis=0)

def make_shelf(n, seed):
    """Invented photos of lost property. Returns images (n, 3, 24, 24), item and colour labels."""
    rng = np.random.default_rng(seed)
    item, colour = rng.integers(0, 5, n), rng.integers(0, 4, n)
    yy, xx = np.mgrid[0:24, 0:24] - 11.5
    images = np.zeros((n, 3, 24, 24), dtype=np.float32)
    for i in range(n):
        shade = rng.uniform(0.25, 0.75) * np.array([1.0, 0.93, 0.85])[:, None, None]
        img = shade + rng.uniform(-0.006, 0.006) * xx + rng.uniform(-0.006, 0.006) * yy
        cx, cy = rng.uniform(-11, 11, 2)          # one scrap of paper on the shelf
        scrap = (np.abs(xx - cx) < rng.uniform(1, 2.5)) & (np.abs(yy - cy) < rng.uniform(0.5, 1.5))
        img = np.where(scrap, rng.uniform(0, 1, 3)[:, None, None], img)
        half, angle = rng.uniform(6, 9), rng.uniform(-0.3, 0.3)
        x, y = xx - rng.uniform(-4, 4), yy - rng.uniform(-4, 4)
        u = (np.cos(angle) * x + np.sin(angle) * y) / half
        v = (-np.sin(angle) * x + np.cos(angle) * y) / half
        cover = np.clip(0.5 - half * outline(ITEMS[item[i]], u, v), 0, 1)
        paint = COLOURS[colour[i]] * rng.uniform(0.6, 1.2) + rng.uniform(-0.12, 0.12, 3)
        img = img * (1 - cover) + np.clip(paint, 0, 1)[:, None, None] * cover
        images[i] = np.clip(img + rng.normal(0, 0.05, img.shape), 0, 1)
    return torch.from_numpy(images), torch.from_numpy(item), torch.from_numpy(colour)

few, val, test = make_shelf(100, 1), make_shelf(500, 2), make_shelf(2000, 3)
unlabelled = make_shelf(1500, 4)[0]               # the labels are thrown away
```

**Geometric transforms** move pixels. An **affine transform** covers shifting, zooming, rotating, mirroring and shearing with six numbers. Software works backwards: for every output pixel it asks where in the input to read,

```math
x_{\text{in}} = a x_{\text{out}} + b y_{\text{out}} + c, \qquad y_{\text{in}} = d x_{\text{out}} + e y_{\text{out}} + f .
```

Here $x$ runs to the right and $y$ down, both from $-1$ to $1$ across the image. `F.affine_grid` turns one matrix with rows $(a, b, c)$ and $(d, e, f)$ per image into a grid of reading positions, and `F.grid_sample` reads them.

A reading position usually falls between pixels, so the value has to be **interpolated**. Nearest-neighbour interpolation takes the closest pixel. **Bilinear** interpolation blends the four around the position, first along the columns and then between the rows. For pixel values 10 and 20 above 30 and 40, a position 0.25 of the way right and 0.5 of the way down gives 12.5 on the top row, 32.5 on the bottom and 22.5 in between.

The block checks a quarter turn against `torch.rot90` and shifts a picture by one pixel.

```python
def warp(x, matrix):
    """x: (n, C, H, W). matrix: (n, 2, 3), taking output positions to input positions."""
    grid = F.affine_grid(matrix, x.shape, align_corners=False)      # (n, H, W, 2)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)

ramp = torch.arange(16.0).reshape(1, 1, 4, 4)
quarter = torch.tensor([[[0.0, -1, 0], [1, 0, 0]]])                 # rotate by 90 degrees
print("equals rot90:", torch.allclose(warp(ramp, quarter), torch.rot90(ramp, 1, dims=(2, 3))))
one_right = torch.tensor([[[1.0, 0, -2 / 4], [0, 1, 0]]])           # one pixel is 2 / width
print("first row after the shift:", warp(ramp, one_right)[0, 0, 0].tolist())
```

```text
equals rot90: True
first row after the shift: [0.0, 0.0, 1.0, 2.0]
```

The picture moved right although the matrix entry is negative, because each output pixel reads from its left. The first row was 0, 1, 2, 3. Its new first pixel has nothing to its left, and `padding_mode="reflection"` fills it by mirroring the image at the edge.

**Colour transforms** change values and leave positions alone, for example $\text{out} = g \cdot \text{in} + o$ with a random gain $g$ and offset $o$. The next function combines both kinds and draws new random numbers for **every image**. Later sections use it with one dial, `strength`.

```python
def augment(x, g, strength=1.0):
    """A different random shift, zoom, tilt, mirroring and lighting for every image in x."""
    if strength == 0:
        return x
    n, s = len(x), strength
    def uniform(*shape):                                   # numbers in [-1, 1]
        return 2 * torch.rand(*shape, generator=g) - 1
    zoom, angle = (1 + 0.3 * s * uniform(n)).clamp(min=0.3), 0.2 * s * uniform(n)
    mirror = torch.sign(uniform(n))
    matrix = torch.zeros(n, 2, 3)
    matrix[:, 0, 0] = torch.cos(angle) * zoom * mirror
    matrix[:, 0, 1] = -torch.sin(angle) * zoom
    matrix[:, 1, 0] = torch.sin(angle) * zoom * mirror
    matrix[:, 1, 1] = torch.cos(angle) * zoom
    matrix[:, :, 2] = 0.3 * s * uniform(n, 2)              # shift
    x = warp(x, matrix)                                    # then contrast per channel and brightness
    x = x * (1 + 0.5 * s * uniform(n, 3, 1, 1)) + 0.25 * s * uniform(n, 1, 1, 1)
    return x.clamp(0, 1)
```

Because the matrix maps output to input, a `zoom` above 1 reads a wider area and makes the item **smaller**.

**Check yourself:** (1) Which way does the picture move for the matrix entry $c = +0.5$ on a 24 pixel wide image? (2) Why interpolate at all?

<details><summary>Answers</summary>

(1) Left, by 6 pixels: one pixel is $2/24$, and each output pixel reads from further right. (2) The reading positions usually fall between input pixels.
</details>

### 2. Pipelines and ready-made transforms

`torchvision.transforms.v2` has ready-made transforms, and `v2.Compose` chains them. Order matters. Do geometry and colour on the image, convert to floats from 0 to 1 with `ToDtype(..., scale=True)`, then add what needs floats, such as noise or `Normalize`.

```python
from torchvision.transforms import v2

pipeline = v2.Compose([
    v2.RandomResizedCrop(24, scale=(0.6, 1.0), antialias=True),    # geometry first
    v2.RandomHorizontalFlip(p=0.5),
    v2.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),  # then colour
    v2.ToDtype(torch.float32, scale=True),                         # uint8 0..255 to float 0..1
    v2.GaussianNoise(sigma=0.03),                                  # needs floats
])
```

A v2 transform draws its random numbers **once per call**: give it a batch of eight pictures and all eight get the same crop. Apply it per image, typically inside a `Dataset`, or use a batched function such as `augment` above. And `ToDtype(torch.float32)` without `scale=True` changes the dtype while the values stay between 0 and 255. [Exercise 6](exercises/problems.md) shows both. To repeat a run, call `torch.manual_seed` first.

`DataLoader` workers, which are copies of the program that load data in parallel, set one more trap. A NumPy generator created in a dataset's `__init__` is copied into every worker, so all workers draw the same "random" numbers, and draw them again in the next epoch. PyTorch [gives each worker its own torch seed](https://docs.pytorch.org/docs/stable/data.html), so draw with torch inside `__getitem__`. [Exercise 7](exercises/problems.md) shows the bug.

The transforms you will meet most often are these:

- **Random crop and resize** cuts a random region and scales it to the input size, which changes position and scale at once.
- **Colour jitter** varies brightness, contrast, saturation and hue, and **Gaussian blur** imitates a picture out of focus.
- **Random erasing** blanks a random rectangle, so the network cannot depend on one small part. [Cutout](https://arxiv.org/abs/1708.04552) is the square version.
- **CutMix** (`v2.CutMix`, applied to a batch) pastes a box from one training image into another and mixes their labels by area. [Mixup](../regularization/README.md#7-label-smoothing-mixup-and-noise) blends whole images instead.
- **[RandAugment](https://arxiv.org/abs/1909.13719)** replaces a long list of settings by two: how many operations to apply to each image (`num_ops`) and how strong they are (`magnitude`). In torchvision it expects `uint8` tensors.

**CutMix by hand.** Let $\lambda = 0.64$ be the share of the first image that you aim to keep. The box sides are $\sqrt{1 - \lambda} = 0.6$ of the image sides. On 24 pixels torchvision takes a half side of $\lfloor 0.3 \cdot 24 \rfloor = 7$, so the box is 14 by 14. The first picture keeps $1 - 196/576 = 0.660$ of its pixels, and that is its weight in the target. A box that sticks out over an edge is clipped, which changes the weight.

For other data the rule is the same: the change must keep the answer true, and only you know what the answer depends on.

| Data | Common changes | Caution |
|---|---|---|
| text | replace words by synonyms, delete or swap a few; [translate to another language and back](https://arxiv.org/abs/1511.06709) | dropping "not" reverses a review |
| sound | shift in time, add noise, change speed or pitch; [mask bands of the spectrogram](https://arxiv.org/abs/1904.08779) | pitch may carry the speaker or the musical note |
| tables | small noise on measurements; mixing rows; [SMOTE for rare classes](../../machine-learning/imbalanced-data/README.md) | new rows can break rules between columns, such as a total and its parts |

**Synthetic data** creates whole examples from a simulator, a renderer or a [generative model](../generative-models/README.md). The labels come free, but the data may differ from reality in ways you do not notice, so always evaluate on real examples. Every picture in this topic is synthetic, which is why no number here says anything about real lost property.

**Check yourself:** (1) A CutMix box covers 25% of a cat picture and comes from a dog picture. What is the target? (2) Your training batches all look flipped or all look unflipped. Why?

<details><summary>Answers</summary>

(1) 0.75 cat and 0.25 dog. (2) The flip was applied to the batch in one call, which makes one decision for all images.
</details>

### 3. How strong should it be?

Too little augmentation leaves the network free to memorise 100 photos. Too much produces pictures that no longer resemble real ones, or that push the item out of view. Strength is a hyperparameter, so choose it on the validation set. The block also defines the small **encoder** used from here on: three convolution layers and a global maximum, giving 48 features.

```python
def make_encoder(seed):                                       # image -> 48 features
    torch.manual_seed(seed)
    def block(c_in, c_out):
        return [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU()]
    return nn.Sequential(*block(3, 12), nn.MaxPool2d(2), *block(12, 24), nn.MaxPool2d(2),
                         *block(24, 48), nn.AdaptiveMaxPool2d(1), nn.Flatten())

def fit(modules, n, loss_of, seed, epochs, lr, batch, weight_decay=1e-4):
    """loss_of(rows, g) returns the loss of the examples in rows. One generator draws everything."""
    opt = torch.optim.AdamW([p for m in modules for p in m.parameters()], lr=lr, weight_decay=weight_decay)
    g = torch.Generator().manual_seed(seed)
    for m in modules:
        m.train()
    for epoch in range(epochs):
        for rows in torch.randperm(n, generator=g).split(batch):
            loss = loss_of(rows, g)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return [m.eval() for m in modules]

def train_classifier(encoder, data, strength, seed, epochs=80, lr=1e-2):
    torch.manual_seed(seed)
    model = nn.Sequential(encoder, nn.Linear(48, 5))          # head: 5 logits
    x, y = data[0], data[1]
    def loss_of(rows, g):
        return F.cross_entropy(model(augment(x[rows], g, strength)), y[rows])
    return fit([model], len(x), loss_of, seed, epochs, lr, batch=32, weight_decay=1e-2)[0]

def accuracy(model, data):
    with torch.no_grad():
        return (model(data[0]).argmax(1) == data[1]).float().mean().item()

kept = {}
for strength in [0, 0.5, 1, 2, 3]:
    kept[strength] = [train_classifier(make_encoder(seed), few, strength, seed) for seed in range(5)]
    train, valid, tested = np.array([[accuracy(m, d) for d in (few, val, test)] for m in kept[strength]]).T
    print(f"strength {strength:3}: train {train.mean():.2f}  validation {valid.mean():.2f}"
          f"  test {tested.mean():.2f} (seeds {tested.min():.2f} to {tested.max():.2f})")
```

```text
strength   0: train 0.99  validation 0.67  test 0.68 (seeds 0.55 to 0.86)
strength 0.5: train 0.96  validation 0.80  test 0.81 (seeds 0.74 to 0.86)
strength   1: train 0.67  validation 0.57  test 0.57 (seeds 0.49 to 0.68)
strength   2: train 0.27  validation 0.22  test 0.22 (seeds 0.20 to 0.26)
strength   3: train 0.26  validation 0.21  test 0.21 (seeds 0.20 to 0.22)
```

The train column measures the **clean** 100 photos. Without augmentation the network gets 99% of them right and only 68% of new ones. Validation picks strength 0.5. At 2 and above the accuracy is near 0.2, which is guessing among five items, even on the training photos: that is **underfitting**. The best strength depends on the data, the network and the training time.

![Three lost-property photos, an umbrella, a key and a mug. Each row shows the original, three random augmentations at strength 0.5 in which the item stays easy to see, and three at strength 2, where one picture is black and others cut the item off or recolour the whole scene.](assets/strength.png)

**Test-time augmentation** (TTA) applies the idea at prediction time: make a few changed copies of a test input, such as a mirror image and small shifts, and average the predicted probabilities. It costs one forward pass per copy, and the copies must keep the label true, as in training. The [notebook](notebook.ipynb) tries six views on its own pictures: the mean accuracy of three networks went from 0.916 to 0.922, a small gain for six times the prediction cost.

**Check yourself:** (1) Training accuracy on clean data is low and so is validation accuracy. More augmentation or less? (2) Why not pick the strength by test accuracy?

<details><summary>Answers</summary>

(1) Less. The network is underfitting. (2) The test score would then be optimistic, because you chose the setting that suits it.
</details>

### 4. Pretext tasks, and how to judge them

Someone has to look at each photo to name it, while the 1500 unnamed photos still show what items look like. **Self-supervised learning** invents a task whose answers the program already knows, trains an encoder on it, and then reuses the encoder. The invented task is the **pretext task**, and the job you care about is the **downstream task**.

Common pretext tasks ask which quarter turn was applied ([rotation](https://arxiv.org/abs/1803.07728)), what colours a grey picture had ([colourization](https://arxiv.org/abs/1603.08511)), or in which order shuffled tiles belong ([jigsaw](https://arxiv.org/abs/1603.09246)). The hope is that solving the task requires knowing something about objects: to see that an umbrella is upside down, it helps to know where its handle belongs.

The pretext accuracy is not the goal. Judge the encoder by what its 48 features let you do with the few labels:

- **Linear probe:** freeze the encoder and fit a [logistic regression](../../machine-learning/logistic-regression-and-naive-bayes/README.md#6-more-than-two-classes-softmax) on its features. It shows what a simple model can read from them.
- **k-NN on features:** label a photo like its [nearest labelled neighbours](../../machine-learning/knn-and-model-evaluation/README.md#1-predict-from-the-nearest-neighbours) in feature space. There is nothing to train, and the [notebook](notebook.ipynb) runs it.
- **Fine-tuning:** continue training the whole encoder on the few labels ([transfer learning](../cnn-architectures-and-transfer-learning/README.md) covers it).

Always compare with two references: a **random, untrained encoder**, because a random convolutional network already carries some information, and a **supervised** network trained on the same labels. A nice [t-SNE map](../../machine-learning/dimensionality-reduction/README.md#11-t-sne-and-umap-maps-of-neighbours) of the features is not a measurement.

```python
from sklearn.linear_model import LogisticRegression

def turn(x, k):                                   # k[i] quarter turns for picture i
    return torch.stack([torch.rot90(image, int(q), dims=(1, 2)) for image, q in zip(x, k)])

def pretrain_rotation(x, seed, epochs=15):        # pictures only, no labels
    encoder = make_encoder(seed)
    torch.manual_seed(seed)
    head = nn.Linear(48, 4)                       # which of the 4 turns?
    def loss_of(rows, g):
        k = torch.randint(0, 4, (len(rows),), generator=g)
        return F.cross_entropy(head(encoder(turn(x[rows], k))), k)
    return fit([encoder, head], len(x), loss_of, seed, epochs, lr=3e-3, batch=128)

def features(encoder, x):
    encoder.eval()
    with torch.no_grad():
        return encoder(x).numpy()

def linear_probe(encoder, train, valid, tested):
    """Each argument is (pictures, targets). C is chosen on valid; returns accuracy on tested."""
    A, B, C = [features(encoder, d[0]) for d in (train, valid, tested)]
    mean, std = A.mean(0), A.std(0) + 1e-6                 # statistics of the training set only
    A, B, C = [(M - mean) / std for M in (A, B, C)]
    fits = [LogisticRegression(C=c, max_iter=5000).fit(A, train[1].numpy()) for c in (0.01, 0.1, 1, 10)]
    best = max(fits, key=lambda m: m.score(B, valid[1].numpy()))
    return best.score(C, tested[1].numpy())

rot_encoder = pretrain_rotation(unlabelled, seed=0)[0]
for name, encoder in [("random, untrained", make_encoder(0).eval()), ("rotation-pretrained", rot_encoder)]:
    print(f"{name:20s} linear probe on 100 labels: {linear_probe(encoder, few, val, test):.2f}")
```

```text
random, untrained    linear probe on 100 labels: 0.29
rotation-pretrained  linear probe on 100 labels: 0.77
```

The encoder never saw the name of an item, yet 100 labels on top of its features give 0.77, against 0.29 on untrained features. This is one seed; the mini-project repeats it over five.

A pretext task teaches only what its answer depends on. Rotation prediction needs pictures with a natural "up". On photos taken straight down at coins on a table, the turn cannot be guessed and there is nothing to learn from it.

**Check yourself:** (1) Why freeze the encoder for a linear probe? (2) Would rotation prediction suit satellite images?

<details><summary>Answers</summary>

(1) So that the score measures the features as they are. (2) Poorly. A view from above has no natural up.
</details>

### 5. Contrastive learning

Take one photo and augment it twice. The two **views** show the same item, so their features should be close, and far from the features of other photos. The two views of one photo are a **positive pair**, and views of different photos are **negative pairs**.

Closeness is measured by **cosine similarity**, the [dot product](../../math/linear-algebra/vectors-and-matrices/README.md) of two vectors after scaling each to length 1. It runs from $-1$ to $1$. With $N$ photos in a batch there are $2N$ views. For view $i$ with partner $j$, the **NT-Xent** loss (a form of InfoNCE) asks the network to pick $j$ out of the other $2N - 1$:

```math
L_i = -\ln \frac{\exp(s_{ij} / \tau)}{\sum_{k \ne i} \exp(s_{ik} / \tau)} ,
```

where $s_{ik}$ is the cosine similarity and $\tau$ is the **temperature**. This is a softmax cross-entropy whose "classes" are the other views.

**By hand.** Take two photos $a$ and $b$, and suppose view $a_1$ has similarity 0.1 with $b_1$, 0.8 with its partner $a_2$ and 0.3 with $b_2$. With $\tau = 0.5$ the three terms are $e^{0.2} = 1.221$, $e^{1.6} = 4.953$ and $e^{0.6} = 1.822$. The partner's probability is $4.953 / 7.997 = 0.619$, so $L = -\ln 0.619 = 0.479$. With $\tau = 0.1$ the same similarities give a probability of 0.992. A small temperature magnifies differences, so the most similar negatives get most of the attention.

```python
def nt_xent(z, temperature=0.2):
    """z: (2N, d). Rows i and i + N are two views of the same picture."""
    z = F.normalize(z, dim=1)                               # dot products become cosines
    logits = z @ z.T / temperature
    logits = logits.masked_fill(torch.eye(len(z), dtype=torch.bool), float("-inf"))   # never itself
    partner = torch.arange(len(z)).roll(len(z) // 2)        # the "class" each row must pick
    return F.cross_entropy(logits, partner)

S = torch.tensor([[1.0, 0.1, 0.8, 0.3],      # a made-up similarity matrix for a1, b1, a2, b2
                  [0.1, 1.0, 0.2, 0.6],
                  [0.8, 0.2, 1.0, 0.0],
                  [0.3, 0.6, 0.0, 1.0]], dtype=torch.float64)
partner = torch.tensor([2, 3, 0, 1])
for temperature in (0.5, 0.1):
    weight = torch.exp(S / temperature) * (1 - torch.eye(4, dtype=torch.float64))    # drop k = i
    losses = -torch.log(weight[torch.arange(4), partner] / weight.sum(1))            # the formula
    logits = (S / temperature).masked_fill(torch.eye(4, dtype=torch.bool), float("-inf"))
    print(f"temperature {temperature}: {losses.numpy().round(3)}  mean {losses.mean().item():.4f}"
          f"  F.cross_entropy {F.cross_entropy(logits, partner).item():.4f}")
```

```text
temperature 0.5: [0.479 0.597 0.408 0.615]  mean 0.5248  F.cross_entropy 0.5248
temperature 0.1: [0.008 0.025 0.003 0.051]  mean 0.0215  F.cross_entropy 0.0215
```

The first number of the first line is the hand calculation. `nt_xent` does the same for embeddings, and `F.cross_entropy` handles the softmax and the logarithm.

**SimCLR** ([paper note](paper.md)) puts the pieces together. The loss is not applied to the encoder's features $h$ directly. A small network called the **projection head** maps $h$ to $z$, the loss compares the vectors $z$, and afterwards the head is thrown away. The authors' explanation is that the loss pushes $z$ to ignore whatever the augmentations change, while the head lets $h$ keep more of that information.

Every other view in the batch serves as a negative, $2N - 2$ of them, so the batch size is part of the method. The SimCLR authors found that large batches helped most when training was short.

```python
def pretrain_contrastive(x, view, seed, epochs=40, temperature=0.2, loss_fn=nt_xent):
    encoder = make_encoder(seed)
    torch.manual_seed(seed)
    head = nn.Sequential(nn.Linear(48, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Linear(128, 64))
    def loss_of(rows, g):
        two = torch.cat([view(x[rows], g), view(x[rows], g)])      # two views of each picture
        return loss_fn(head(encoder(two)), temperature)
    return fit([encoder, head], len(x), loss_of, seed, epochs, lr=1e-2, batch=128)

def light_view(x, g):                  # shift, zoom, tilt, mirror and lighting
    return augment(x, g, 1.0)

con_encoder, con_head = pretrain_contrastive(unlabelled, light_view, seed=0)
print(f"contrastive encoder: linear probe on 100 labels: {linear_probe(con_encoder, few, val, test):.2f}")
```

```text
contrastive encoder: linear probe on 100 labels: 0.77
```

Both views of a photo share the shade of the shelf and the scrap of paper, so a network could solve the pretext task by matching those, without looking at the item. Lighting jitter and cropping exist partly to weaken such shortcuts.

**Check yourself:** (1) What is the loss if all $2N$ views get the same vector $z$? (2) Why is a view never compared with itself?

<details><summary>Answers</summary>

(1) All similarities are equal, so the partner has probability $1/(2N - 1)$ and the loss is $\ln(2N - 1)$. (2) Its similarity with itself is always 1, so it would compete with the partner while saying nothing about the data.
</details>

### 6. Augmentations decide what features ignore

A contrastive encoder is rewarded for giving both views the same output. Whatever differs between views is therefore something it learns to **ignore**. That is good when the change is a nuisance and harmful when a later task needs it.

Test this with two downstream questions: which item, and which colour. Compare the encoder above with one whose views also shuffle the red, green and blue channels.

```python
def shuffle_view(x, g):                          # also shuffle red, green and blue
    order = torch.rand(len(x), 3, generator=g).argsort(1)
    return light_view(x.gather(1, order[:, :, None, None].expand_as(x)), g)

tasks = {"item": [(d[0], d[1]) for d in (few, val, test)],
         "colour": [(d[0], d[2]) for d in (few, val, test)]}
encoders = {"random, untrained": make_encoder(0).eval(),
            "supervised on items": kept[0.5][0][0],
            "contrastive, light views": con_encoder,
            "+ channel shuffle": pretrain_contrastive(unlabelled, shuffle_view, seed=0)[0]}
for name, encoder in encoders.items():
    scores = [f"{task} {linear_probe(encoder, *sets):.2f}" for task, sets in tasks.items()]
    print(f"{name:26s}", "   ".join(scores))
```

```text
random, untrained          item 0.29   colour 0.84
supervised on items        item 0.88   colour 0.91
contrastive, light views   item 0.77   colour 0.94
+ channel shuffle          item 0.56   colour 0.45
```

With light views, colour stays easy to read from the features. Once the views shuffle the channels, the colour probe falls to 0.45, well below the untrained encoder (guessing is 0.25). The choice of views alone taught the network to forget colour. The item score fell too, from 0.77 to 0.56, so here the shuffle hurt both tasks. The pattern held over five seeds, with colour between 0.41 and 0.49 and item between 0.47 and 0.56.

**Check yourself:** (1) You must tell ripe from unripe fruit. Which augmentation is risky? (2) Why does label-preserving depend on the task and not on the image?

<details><summary>Answers</summary>

(1) Strong colour changes, since colour is the signal. (2) The same change, a quarter turn, keeps "which item" true and changes "which way is up".
</details>

### 7. Collapse

Suppose you only pull positive pairs together and drop the negatives. One perfect solution is to give every input the **same vector**: all pairs match, the loss is zero, and the features are useless. This is **collapse**.

You can detect it. Scale the outputs to length 1 and take the standard deviation of each of the $d$ dimensions over many inputs. Collapsed outputs give about 0. Outputs spread evenly over all directions give about $1 / \sqrt{d}$. A milder form, where only a few dimensions vary, shows up when you look at each dimension separately.

The [notebook](notebook.ipynb) trains the contrastive network with the negatives removed. After 5 epochs the spread is 0.0016 and a linear probe is at chance. With NT-Xent the spread is 0.12, close to $1 / \sqrt{64} = 0.125$ for its 64 outputs. Measure a trained network, since an untrained one can have a small spread too.

NT-Xent cannot collapse for free, because the negatives would all match too. Other methods do without negatives and need another safeguard:

| Method | Negatives? | What keeps it from collapsing |
|---|---|---|
| [SimCLR](https://arxiv.org/abs/2002.05709) | yes, the rest of the batch | a constant output cannot pick out the partner |
| [MoCo](https://arxiv.org/abs/1911.05722) | yes, a queue of earlier outputs | negatives; the queue, which allows many of them with a small batch, comes from a **momentum encoder**, a slow average of the trained one |
| [BYOL](https://arxiv.org/abs/2006.07733) | no | an extra **predictor** on one branch; the target branch is a slow average and gets no gradient |
| [SimSiam](https://arxiv.org/abs/2011.10566) | no | a predictor and **stop-gradient** on the target branch, without the slow average |
| [DINO](https://arxiv.org/abs/2104.14294) | no | a slow-average **teacher** whose outputs are centred and sharpened |
| [VICReg](https://arxiv.org/abs/2105.04906) | no | penalties that keep every dimension spread out and the dimensions uncorrelated |

**Check yourself:** (1) Your loss went to zero very quickly and the linear probe is at chance. What do you check? (2) What does a momentum encoder learn from?

<details><summary>Answers</summary>

(1) The spread of the outputs, for collapse. (2) Not from gradients: its weights are a running average of the other encoder's weights.
</details>

### 8. Masked images, pseudo-labels and leaks

**Masked image modelling** hides parts of a picture and asks the network to fill them in. In the [masked autoencoder](https://arxiv.org/abs/2111.06377) (MAE), the image is cut into patches and about 75% are hidden. A [vision transformer](../vision-transformers-and-multimodal/README.md) encodes only the visible patches, a small decoder rebuilds the pixels, and the squared error counts only on the hidden patches. The decoder is then discarded. The [notebook](notebook.ipynb) tries a small convolutional version. Language models use the same idea with hidden words, called [masked language modelling](../pretrained-language-models/README.md).

**Semi-supervised learning** uses labelled and unlabelled data together. The simplest form is **pseudo-labelling**: train on the labelled examples, predict the unlabelled ones, keep the confident predictions as if they were labels, and train again. The danger is that confident mistakes get taught back to the network. [FixMatch](https://arxiv.org/abs/2001.07685) takes the pseudo-label from a lightly augmented view and trains on a strongly augmented one.

Unlabelled data can still [leak](../../machine-learning/knn-and-model-evaluation/README.md#6-data-leakage). If **test pictures** are in the unlabelled pool, the encoder has studied the very pictures you test on, even though it saw no label. **Near duplicates**, such as two frames of one video or two shots of the same item, can land on both sides of a split, so split by item or by recording session.

**Check yourself:** (1) Why keep only confident pseudo-labels? (2) In an MAE, which pixels does the loss look at?

<details><summary>Answers</summary>

(1) Unconfident ones are more often wrong, and wrong labels are taught back. (2) Only those in the hidden patches.
</details>

### 9. Mini-project: what to do with 100 labels?

Compare the approaches on the item task. Every method gets the same 100 labelled photos, and the self-supervised ones also get the 1500 unlabelled photos. Each method that trains a classifier tries two learning rates and keeps the better one on **validation**; each probe tries four values of `C` the same way. The 500 validation labels are a luxury that a real project with 100 training labels would rarely have. Five seeds change the starting weights and the batch order. Expect about three minutes on a CPU.

```python
import copy

def supervised(encoder, strength, seed):
    """Train copies of encoder at two learning rates; keep the better one on validation."""
    models = [train_classifier(copy.deepcopy(encoder), few, strength, seed, lr=lr) for lr in (3e-3, 1e-2)]
    return accuracy(max(models, key=lambda m: accuracy(m, val)), test)

results = {}
for seed in range(5):
    random_encoder = make_encoder(seed).eval()
    rot = pretrain_rotation(unlabelled, seed)[0]
    con = pretrain_contrastive(unlabelled, light_view, seed)[0]
    row = {"supervised, no augmentation": supervised(random_encoder, 0, seed),
           "supervised, augmented": supervised(random_encoder, 0.5, seed),
           "random encoder, linear probe": linear_probe(random_encoder, few, val, test),
           "rotation, linear probe": linear_probe(rot, few, val, test),
           "contrastive, linear probe": linear_probe(con, few, val, test),
           "rotation, fine-tuned": supervised(rot, 0.5, seed),
           "contrastive, fine-tuned": supervised(con, 0.5, seed)}
    for name, score in row.items():
        results.setdefault(name, []).append(score)

for name, scores in results.items():
    print(f"{name:30s} {np.mean(scores):.2f}  (seeds {min(scores):.2f} to {max(scores):.2f})")
```

```text
supervised, no augmentation    0.68  (seeds 0.58 to 0.86)
supervised, augmented          0.82  (seeds 0.74 to 0.86)
random encoder, linear probe   0.30  (seeds 0.28 to 0.32)
rotation, linear probe         0.80  (seeds 0.76 to 0.87)
contrastive, linear probe      0.75  (seeds 0.73 to 0.77)
rotation, fine-tuned           0.90  (seeds 0.79 to 0.94)
contrastive, fine-tuned        0.86  (seeds 0.82 to 0.90)
```

Augmentation alone is the cheapest gain, from 0.68 to 0.82 without any unlabelled photo. The linear probes did not beat the augmented supervised network, although their encoders learned from 1500 extra photos. Fine-tuning a pretrained encoder did best on average. Paired by seed, fine-tuned rotation beat augmented supervised training in four of five runs and fine-tuned contrastive in three of five, and the ranges overlap.

The order belongs to these photos and this budget. Rotation suits pictures in which every item has a natural up, and the contrastive encoder trained for only 40 epochs on 1500 photos.

**Check yourself:** (1) Why give every method the same kind of choice on validation data? (2) Two methods differ by 0.02 and each spreads over 0.08 across seeds. What do you report?

<details><summary>Answers</summary>

(1) Otherwise the method you tuned more looks better for that reason. (2) Both means with their spreads, and that this experiment does not separate them.
</details>

## Common mistakes

- **A change that alters the answer**, such as mirroring letters or turning pictures when direction matters.
- **Reporting a probe without the random-encoder baseline**, or tuning anything on the test set.
- **Keeping the projection head** for the downstream task instead of the encoder's features.

## Why this matters for AI/ML

A factory camera or a hospital archive holds far more images than anyone has labelled, and pretraining on them before [fine-tuning](../cnn-architectures-and-transfer-learning/README.md) on a few labels is a standard way to use them. [Language models](../pretrained-language-models/README.md) learn by predicting hidden or next words, image encoders such as [DINOv2](https://arxiv.org/abs/2304.07193) are trained without labels, and models that pair [images with text](../vision-transformers-and-multimodal/README.md) use a contrastive loss much like NT-Xent.

## Summary

- Augmentation is random per example, keeps the answer true, and has a best strength that validation finds.
- Self-supervised learning builds targets from the data. Judge the features against random and supervised baselines.
- NT-Xent is a cross-entropy that picks the partner view among all the others in the batch.
- An encoder learns to ignore what its augmentations change, and methods without negatives need a safeguard against collapse.

## Further reading

See [resources.md](resources.md) for books, papers and documentation, and [paper.md](paper.md) for a one-page account of the SimCLR paper.

## Practice

- [Notebook](notebook.ipynb): the same ideas on drawn leaf pictures, plus a masked-reconstruction and a pseudo-label experiment.

  | Lesson section | Notebook section |
  |---|---|
  | 1 to 3. Augmentation | 1. Leaves to 4. How strong, with test-time augmentation |
  | 4. Pretext tasks and probes | 5. Rotation and probes |
  | 5 to 7. Contrastive learning, collapse | 6. Contrastive learning, 7. Collapse |
  | 8. Masking, pseudo-labels | 8. Masked reconstruction, 9. Pseudo-labels |

- [Exercises](exercises/problems.md) (with [solutions](exercises/solutions.md)): ten problems, easy to harder.
- [Assignment](assignment.md): read the marks on harbour posts with 40 labels and many unlabelled pictures, and check it with a script.

---

[← Previous: Detection Segmentation and Pose](../detection-segmentation-and-pose/README.md) | [Next: Text Representations →](../text-representations/README.md)
