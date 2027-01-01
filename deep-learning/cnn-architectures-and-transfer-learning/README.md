# CNN Architectures and Transfer Learning

**Course:** [Deep Learning](../README.md) · **Hands-on:** [notebook.ipynb](notebook.ipynb) · **Practice:** [exercises](exercises/problems.md), [assignment](assignment.md)

Few people design a convolutional network from a blank page. They pick a known architecture, and when labelled data is short they start from weights that were trained on another task. This topic shows how to read those architectures, why the residual connection made very deep ones trainable, and how to reuse a trained network without fooling yourself.

## Learning goals

By the end of this topic you can:

- count the parameters, multiply-adds and activation memory of a network, by hand and with your own function;
- say what LeNet, AlexNet, VGG, Inception, ResNet, MobileNet, EfficientNet and ConvNeXt each changed;
- derive the gradient through a residual connection and build a residual block that matches torchvision;
- choose between training from scratch, feature extraction and fine-tuning, and freeze a network correctly;
- recognise domain shift and negative transfer, and test for them.

## Prerequisites

- [Convolutional networks](../convolutional-networks/README.md), especially [parameter counts and 1 by 1 convolution](../convolutional-networks/README.md#6-channels-parameters-and-conv2d-from-scratch) and the [receptive field](../convolutional-networks/README.md#9-the-receptive-field).
- [Batch normalization and train versus eval mode](../regularization/README.md#5-batch-and-layer-normalization), and [vanishing gradients](../backpropagation/README.md#9-vanishing-and-exploding-gradients).
- [Initialization](../optimization/README.md#2-initialization-keep-the-signal-alive), [training, validation and test sets](../../machine-learning/knn-and-model-evaluation/README.md#4-training-validation-and-test-sets), PyTorch and torchvision.

## Outline

Architectures: [reading one](#1-reading-an-architecture), [the landmarks](#2-the-landmarks-and-their-ideas). Depth: [residual connections](#3-residual-connections), [an experiment](#4-plain-against-residual-measured). Reuse: [borrowing a backbone](#5-borrowing-a-backbone), [freezing and choosing](#6-freezing-fine-tuning-and-choosing), [domain shift](#7-domain-shift). Then a [mini-project](#mini-project-how-many-drawings-do-you-need).

**Concept ownership.** This topic teaches the well-known CNN architectures, residual connections, transfer learning, fine-tuning and domain shift. Convolution, batch normalization and optimizers are recapped and linked (see the [ownership map](../../docs/design-notes.md)).

| Left for later | Where |
|---|---|
| Boxes, masks and keypoints on top of a backbone | [Detection, segmentation and pose](../detection-segmentation-and-pose/README.md) |
| Augmentation policies, pretraining without labels | [Augmentation and self-supervised learning](../augmentation-and-self-supervised-learning/README.md) |
| Fine-tuning language models | [Pretrained language models](../pretrained-language-models/README.md) |

## Key intuition

| Term | Meaning |
|---|---|
| backbone | the convolutional layers that turn an image into features |
| head | the last layers, which turn features into the answer |
| pretrained | already trained on some other task |
| source / target | the task a network was trained on / the task you care about |

Images on this page are invented and drawn by code. Run the code blocks in order in one Python session; together they take a few minutes on a CPU. Trained numbers differ a little between machines and library versions.

### 1. Reading an architecture

Most image classifiers have three parts. The **stem** is the first layer or two, which shrink the image quickly. Then come several **stages**, groups of layers that work at one resolution; between stages the height and width are usually halved and the channels increased. The **head** pools the last maps and predicts the classes.

Three costs describe a network. **Parameters** are the learned numbers. A **multiply-add** is one multiplication plus one addition, the unit of work of a convolution (some sources count it as two floating-point operations). **Activation memory** is the space for the outputs of the layers, which training keeps for the backward pass. As an example, take a 32 by 32 colour image through a small network, with a 2 by 2 max pooling (no parameters) between its two convolutions. Each output value of a convolution costs one multiply-add per weight in its filter.

| Layer | Output | Parameters | Multiply-adds | Activation values |
|---|---|---|---|---|
| conv 3 to 8, 3 by 3 | 8 × 32 × 32 | 8 × (3·9 + 1) = 224 | 8192 × 27 = 221184 | 8192 |
| conv 8 to 16, 3 by 3 | 16 × 16 × 16 | 16 × (8·9 + 1) = 1168 | 4096 × 72 = 294912 | 4096 |
| global pool, linear 16 to 4 | 4 | 68 | 64 | 4 |

In 32-bit numbers the 12292 activation values take about 48 KiB per image, and a batch needs that much for every image. A function can do the counting with [forward hooks](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html), which run after a layer has produced its output:

```python
import copy
import os
import tempfile

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models.resnet import BasicBlock as TorchvisionBlock


def profile(model, input_shape):
    """Parameters, multiply-adds and activation values of conv and linear layers, for one input."""
    totals = {"madds": 0, "values": 0}

    def hook(layer, inputs, output):                   # weight[0]: the weights behind one output value
        totals["madds"] += layer.weight[0].numel() * output[0].numel()
        totals["values"] += output[0].numel()

    handles = [m.register_forward_hook(hook) for m in model.modules()
               if isinstance(m, (nn.Conv2d, nn.Linear))]
    with torch.no_grad():
        model.eval()(torch.zeros(1, *input_shape))
    for handle in handles:
        handle.remove()
    return sum(p.numel() for p in model.parameters()), totals["madds"], totals["values"]


tiny = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                     nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(),
                     nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(16, 4))
print("parameters %d, multiply-adds %d, activation values %d" % profile(tiny, (3, 32, 32)))
```

```text
parameters 1460, multiply-adds 516160, activation values 12292
```

**Check yourself:** (1) You double the input height and width. What happens to parameters and multiply-adds of the convolutions? (2) Which layer in the table needs the most memory for its output?

<details><summary>Answers</summary>

(1) Parameters stay the same and multiply-adds grow four times. (2) The first convolution: its maps are still large.
</details>

### 2. The landmarks and their ideas

Each network below introduced or popularized an idea that later designs reuse. The two cost columns come from building torchvision's version with `weights=None` (no download) and counting its convolution and linear layers for a 224 by 224 image, as the [notebook](notebook.ipynb) does.

| Network | What changed and why it mattered | Parameters | Multiply-adds |
|---|---|---|---|
| [LeNet-5](../convolutional-networks/paper.md), 1998 | convolution, subsampling and dense layers trained end to end, so features are learned | about 60 thousand (paper) | small images |
| [AlexNet](https://proceedings.neurips.cc/paper_files/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html), 2012 | far larger, with ReLU, dropout, augmentation and GPU training; won the ImageNet contest by a wide margin | 61.1M | 0.71G |
| [VGG-16](https://arxiv.org/abs/1409.1556), 2014 | only 3 by 3 convolutions: a uniform way to add depth | 138.4M | 15.47G |
| [GoogLeNet](https://arxiv.org/abs/1409.4842), 2014 | Inception modules and global average pooling: deeper at a fraction of the size | 6.6M | 1.50G |
| [ResNet-18](https://arxiv.org/abs/1512.03385), 2015 | residual connections, which made networks of over 100 layers trainable | 11.7M | 1.81G |
| ResNet-50 | the same with bottleneck blocks | 25.6M | 4.09G |
| [MobileNet](https://arxiv.org/abs/1704.04861) (V2 here), 2017 | depthwise separable convolutions, for phones | 3.5M | 0.30G |
| [EfficientNet-B0](https://arxiv.org/abs/1905.11946), 2019 | depth, width and resolution scaled together | 5.3M | 0.39G |
| [ConvNeXt-Tiny](https://arxiv.org/abs/2201.03545), 2022 | a ResNet updated with design choices from vision transformers | 28.6M | 4.46G |

The library versions are not always the paper versions. Its AlexNet starts with 64 filters where the paper has 96, and its GoogLeNet adds batch normalization and uses 3 by 3 filters in the branch the paper gives 5 by 5. Its ResNet-50 moves the stride inside the block ([called V1.5](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html)), so it does more work than the 3.8 billion in the paper.

**Why VGG stacks 3 by 3.** Two such layers see a 5 by 5 region and three see 7 by 7. With $C$ channels in and out and no biases, three layers have $27C^2$ weights against $49C^2$ for one 7 by 7 layer, and they apply three non-linearities instead of one. For $C = 256$ that is 1769472 weights against 3211264.

**Parallel branches with bottlenecks.** An Inception module applies 1 by 1, 3 by 3 and 5 by 5 convolutions and a pooling step side by side, then concatenates their channels. Done directly, this is expensive. The fix is a 1 by 1 convolution that first reduces the number of channels. Take the module the paper calls 3a: 192 channels in, maps of 28 by 28.

| Branch | Direct multiply-adds | With 1 by 1 reductions |
|---|---|---|
| 1 by 1, 64 filters | 9633792 | 9633792 |
| 3 by 3, 128 filters | 173408256 | reduce to 96 first: 101154816 |
| 5 by 5, 32 filters | 120422400 | reduce to 16 first: 12443648 |
| 1 by 1 after pooling | none | 32 filters: 4816896 |
| total | 303464448 | 128049152 |

The reduced module does less than half the work, and the paper lists 128M for it. It also has 256 output channels instead of 416, which makes the next module cheaper.

**Depthwise separable convolution** splits one layer into a [depthwise](../convolutional-networks/README.md#6-channels-parameters-and-conv2d-from-scratch) filter per channel and a 1 by 1 mix. With kernel size $k$, $M$ input channels, $N$ output channels and maps of size $H \times H$:

```math
\frac{\text{separable}}{\text{standard}} = \frac{k^2 M H^2 + M N H^2}{k^2 M N H^2} = \frac{1}{N} + \frac{1}{k^2}
```

For $k = 3$, $M = N = 512$ and $H = 14$, a layer used in MobileNet, the standard convolution needs 462422016 multiply-adds and the pair 52283392, a ratio of 0.113. The paper reports 8 to 9 times less computation for its 3 by 3 layers, at a small cost in accuracy.

**Compound scaling.** EfficientNet starts from a small network found by automated search and makes it bigger in three ways at once: depth by $1.2^{\phi}$, width by $1.1^{\phi}$ and resolution by $1.15^{\phi}$, where $\phi$ sets the budget. Work grows roughly as depth times width squared times resolution squared, so each step of $\phi$ about doubles it. **ConvNeXt** changes a ResNet step by step, with a patch-like stem, 7 by 7 depthwise filters, layer normalization and the GELU activation. Fewer multiply-adds do not guarantee a faster model, so time it on the target device.

**Check yourself:** (1) What is the separable ratio for $k = 5$ and $N = 100$? (2) Why is VGG-16 so much larger than ResNet-18 in parameters?

<details><summary>Answers</summary>

(1) $1/100 + 1/25 = 0.05$. (2) VGG flattens its last maps into large dense layers; ResNet uses global average pooling and one small linear layer.
</details>

### 3. Residual connections

He and coauthors trained ever deeper plain networks, with batch normalization, and found that beyond some depth the **training** error went up. They call this the **degradation problem**. It is not overfitting, which would lower the training error. A deeper network could copy a shallower one by making its extra layers do nothing, so a good solution exists and training fails to find it.

A **residual block** adds the input of a few layers to their output, $`y = x + F(x)`$. The layers learn $F$, the change to make, and doing nothing only needs $F = 0$.

The gradient shows a second effect. Let $J$ be the matrix of derivatives of $F$ (its Jacobian) and $g_y$ the gradient of the loss with respect to $y$. Leaving out the final ReLU, the [chain rule](../../math/calculus-and-optimization/multivariable-calculus/README.md) gives

```math
\frac{\partial y}{\partial x} = I + J, \qquad g_x = (I + J)^\top g_y = g_y + J^\top g_y .
```

The gradient $g_y$ reaches $x$ unchanged, plus whatever the branch adds. With one number per layer and a slope of $F$ equal to 0.1, ten plain layers multiply the gradient by $0.1^{10} = 10^{-10}$, while ten residual blocks multiply it by $1.1^{10} \approx 2.59$.

This arithmetic does not by itself explain degradation. The ResNet authors checked their plain networks and found that batch normalization kept the gradients at healthy sizes, so they argue that vanishing gradients were not the cause of the degradation, and they leave the cause open. The ReLU after the addition also means the path is not a pure identity; a [follow-up paper](https://arxiv.org/abs/1603.05027) moves it inside the branch.

The addition needs both sides to have the same shape. When a block changes the number of channels or uses stride 2, a **projection shortcut**, a 1 by 1 convolution with batch norm, reshapes $x$. The **basic block** has two 3 by 3 convolutions. Deeper ResNets use the **bottleneck block**: 1 by 1 to shrink the channels, 3 by 3, then 1 by 1 to restore them. On 256 channels with 64 inside, that is 69632 convolution weights, while two 3 by 3 layers on all 256 channels would need 1179648. Here is a basic block from scratch. It uses the same attribute names as torchvision's, so the weights can be copied across and the outputs compared.

```python
class BasicBlock(nn.Module):
    def __init__(self, c_in, c_out, stride=1, residual=True):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.residual = residual                       # False gives the "plain" twin
        self.downsample = None
        if residual and (stride != 1 or c_in != c_out):           # projection shortcut
            self.downsample = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, bias=False),
                                            nn.BatchNorm2d(c_out))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.residual:
            out = out + (x if self.downsample is None else self.downsample(x))
        return F.relu(out)


torch.manual_seed(0)
x = torch.randn(4, 64, 16, 16)
for c_out, stride in [(64, 1), (128, 2)]:
    parts = nn.Conv2d(64, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out)
    projection = None if stride == 1 else nn.Sequential(*parts)
    theirs = TorchvisionBlock(64, c_out, stride, projection)
    mine = BasicBlock(64, c_out, stride)
    mine.load_state_dict(theirs.state_dict())          # same names, same weights
    print(tuple(mine(x).shape), "same output:", torch.allclose(mine(x), theirs(x)))
```

```text
(4, 64, 16, 16) same output: True
(4, 128, 8, 8) same output: True
```

**Check yourself:** (1) Does an identity shortcut add parameters? (2) If $J = -I$, what is $g_x$?

<details><summary>Answers</summary>

(1) No, only the projection does. (2) Zero: the branch cancels the shortcut.
</details>

### 4. Plain against residual, measured

The drawings for the rest of this page come from two invented alphabets. The **common** script has 16 letters, each one pen line of four strokes. The **rare** script has 5 other letters and stands for the task where labelled examples are scarce.

```python
def make_alphabet(n_letters, seed):
    """Invented letters: one pen line through five points of a 3 by 3 grid."""
    rng = np.random.default_rng(seed)
    grid = np.array([(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1)])
    return [grid[rng.choice(9, 5, replace=False)] for _ in range(n_letters)]


def draw(letter, rng):
    """One 32 by 32 drawing with a random position, size, tilt, ink and noise."""
    y, x = np.mgrid[0:32, 0:32] - 15.5 - rng.uniform(-5, 5, (2, 1, 1))
    angle, half = rng.uniform(-0.4, 0.4), rng.uniform(5, 8)
    turned = [np.cos(angle) * x + np.sin(angle) * y, np.cos(angle) * y - np.sin(angle) * x]
    pixels, pen = np.stack(turned, axis=-1) / half, rng.normal(letter, 0.18)    # wobbly hand
    distance = np.full(x.shape, np.inf)
    for a, b in zip(pen[:-1], pen[1:]):
        t = np.clip((pixels - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
        nearest = a + t[..., None] * (b - a)
        distance = np.minimum(distance, half * np.linalg.norm(pixels - nearest, axis=-1))
    ink = np.clip(rng.uniform(0.6, 1.4) + 0.5 - distance, 0, 1) * rng.uniform(0.5, 1.0)
    return np.clip(ink + rng.normal(0, 0.25, ink.shape), 0, 1)


def make_set(letters, n_per_letter, seed):
    """Images (n, 1, 32, 32) in [0, 1] and their labels."""
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(len(letters)), n_per_letter)
    images = np.stack([draw(letters[k], rng) for k in labels])[:, None]
    return torch.tensor(images, dtype=torch.float32), torch.tensor(labels)


common, rare = make_alphabet(16, seed=1), make_alphabet(5, seed=7)
```

![Three rows of small grayscale drawings: letters of the common script, letters of the rare script, and washed-out copies with a grey background and little contrast.](assets/scripts.png)

Now the experiment. Build networks from `BasicBlock` with 5 or 33 convolution layers, each with and without shortcuts. Identity shortcuts add no parameters, so each pair is the same size. All get 1200 drawings of 8 letters (shrunk to 16 by 16), 200 steps of Adam at one learning rate, and five seeds.

```python
def train(model, images, labels, optimizer, steps, seed=0, batch=32):
    """Mini-batch training. It leaves train/eval mode as the caller set it."""
    generator = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        i = torch.randint(len(images), (batch,), generator=generator)
        optimizer.zero_grad()
        F.cross_entropy(model(images[i]), labels[i]).backward()
        optimizer.step()
    return model


def accuracy(model, images, labels):
    """Accuracy in eval mode (the model is left in eval mode)."""
    model.eval()
    with torch.no_grad():
        return (model(images).argmax(1) == labels).float().mean().item()


def summary(values):
    return f"{np.mean(values):.2f} ({min(values):.2f} to {max(values):.2f})"


def deep_net(blocks, residual, width=12):
    return nn.Sequential(
        nn.Conv2d(1, width, 3, padding=1, bias=False), nn.BatchNorm2d(width), nn.ReLU(),
        nn.MaxPool2d(2), *[BasicBlock(width, width, residual=residual) for _ in range(blocks)],
        nn.AdaptiveMaxPool2d(1), nn.Flatten(), nn.Linear(width, 8))


small_x, small_y = make_set(common[:8], 150, seed=2)
held_x, held_y = make_set(common[:8], 60, seed=3)
small_x, held_x = F.avg_pool2d(small_x, 2), F.avg_pool2d(held_x, 2)     # 16 by 16

for blocks in (2, 16):
    for residual in (False, True):
        scores = []
        for seed in range(5):
            torch.manual_seed(seed)
            net = deep_net(blocks, residual)
            train(net, small_x, small_y, torch.optim.Adam(net.parameters(), lr=0.01), 200, seed)
            scores.append((accuracy(net, small_x, small_y), accuracy(net, held_x, held_y)))
        fit, val = zip(*scores)
        kind = "residual" if residual else "plain"
        print(f"{2 * blocks + 1:2d} conv layers {kind:8s}  training {summary(fit)}  "
              f"validation {summary(val)}")
```

```text
 5 conv layers plain     training 0.86 (0.74 to 0.93)  validation 0.82 (0.69 to 0.89)
 5 conv layers residual  training 0.89 (0.84 to 0.93)  validation 0.85 (0.81 to 0.89)
33 conv layers plain     training 0.28 (0.15 to 0.33)  validation 0.27 (0.14 to 0.32)
33 conv layers residual  training 0.83 (0.75 to 0.87)  validation 0.80 (0.73 to 0.85)
```

![Training loss against step, mean of five seeds with a band from lowest to highest. Both 5-layer networks and the 33-layer residual network end below 0.5; the 33-layer plain network stays near 1.5 or above.](assets/plain-vs-residual.png)

Chance is 0.125. The plain network with 33 layers fits its own **training** drawings far worse than the 5-layer plain one, in all five seeds: 0.28 on average against 0.86. That is degradation. The 33-layer residual network does not collapse like this. At 5 layers the two kinds have overlapping ranges, and the 33-layer residual network is not better than the 5-layer one. Shortcuts helped the deep network train; they did not make depth pay off on this small task, and the run is short. [Exercise 7](exercises/problems.md) gives the plain network more chances.

**Check yourself:** (1) Why look at training accuracy to diagnose degradation? (2) What would make this comparison unfair?

<details><summary>Answers</summary>

(1) Overfitting keeps training accuracy high, so a low one points at optimization. (2) Different data, budgets, sizes or a learning rate tuned for one side only.
</details>

### 5. Borrowing a backbone

**Transfer learning** starts the target task from a network trained on a source task. It can work because early layers learn general features. In networks trained on photographs, the first layer tends to find edges and colour blobs whatever the classes are, and later layers grow more specific to their task ([Yosinski and coauthors](https://arxiv.org/abs/1411.1792)).

Here the source is the common script, with plenty of drawings. The network **normalises** its input with the mean and standard deviation of the source images. After training we save its `state_dict` to a temporary folder, as if someone had handed us the file. The old head answers a question about 16 letters, so `load_pretrained` **replaces the head** with a new one for the 5 rare letters and keeps the backbone.

```python
source_x, source_y = make_set(common, 250, seed=2)
MEAN, STD = source_x.mean().item(), source_x.std().item()


def prepare(images):
    return (images - MEAN) / STD               # the preprocessing the model learns to expect


def make_net(n_classes, width=12):
    def stage(c_in, c_out):
        return [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU()]

    backbone = nn.Sequential(*stage(1, width), nn.MaxPool2d(2), *stage(width, 2 * width),
                             nn.MaxPool2d(2), *stage(2 * width, 4 * width), nn.MaxPool2d(2),
                             *stage(4 * width, 4 * width), nn.AdaptiveMaxPool2d(1), nn.Flatten())
    return nn.Sequential(backbone, nn.Linear(4 * width, n_classes))


torch.manual_seed(0)
source_net = make_net(16)
for round_, lr in enumerate([0.01, 0.01, 0.002]):
    optimizer = torch.optim.Adam(source_net.parameters(), lr=lr)
    train(source_net, prepare(source_x), source_y, optimizer, 150, seed=round_, batch=64)

check_x, check_y = make_set(common, 50, seed=3)
print(f"parameters: {sum(p.numel() for p in source_net.parameters())}")
print(f"source accuracy on new drawings: {accuracy(source_net, prepare(check_x), check_y):.3f}")
checkpoint = os.path.join(tempfile.mkdtemp(), "source.pt")
torch.save(source_net.state_dict(), checkpoint)


def load_pretrained(n_classes, seed):
    torch.manual_seed(seed)                                 # the new head starts random
    model = make_net(16)
    model.load_state_dict(torch.load(checkpoint, weights_only=True))
    model[1] = nn.Linear(model[1].in_features, n_classes)   # replace the head
    return model


few_x, few_y = make_set(rare, 3, seed=100)                  # 3 drawings of each rare letter
valid_x, valid_y = make_set(rare, 100, seed=50)
```

```text
parameters: 34852
source accuracy on new drawings: 0.940
```

**Check yourself:** (1) Why can the saved head not be reused? (2) What does `weights_only=True` protect against?

<details><summary>Answers</summary>

(1) It has 16 outputs, for other classes. (2) A checkpoint file that would run arbitrary code while being unpickled.
</details>

### 6. Freezing, fine-tuning and choosing

**Feature extraction** keeps the backbone fixed and trains only the head. **Fine-tuning** trains the backbone too, gently. Freezing takes two steps. `requires_grad_(False)` stops gradient updates, but batch norm's running mean and variance are not trained by gradients. In train mode they move on every forward pass. You also need `eval()` on the frozen part. The other thing to get right is the input: a pretrained network expects its inputs prepared as during its training, and nothing raises an error if you skip that. The block below checks both.

```python
def frozen_run(seed, keep_eval, images, labels):
    model = load_pretrained(5, seed)
    model[0].requires_grad_(False)              # no gradients for the backbone
    model.train()
    if keep_eval:
        model[0].eval()                         # and no batch-norm updates either
    before = copy.deepcopy(model[0].state_dict())
    optimizer = torch.optim.Adam(model[1].parameters(), lr=0.03)
    train(model, prepare(images), labels, optimizer, 100, seed)
    changed = [k for k, v in model[0].state_dict().items() if not torch.equal(v, before[k])]
    return model, changed


for keep_eval in (False, True):
    scores = []
    for seed in range(5):
        x3, y3 = make_set(rare, 3, seed=100 + seed)
        model, changed = frozen_run(seed, keep_eval, x3, y3)
        scores.append(accuracy(model, prepare(valid_x), valid_y))
    print(f"backbone in eval mode: {keep_eval!s:5}  changed backbone entries: {len(changed):2d}  "
          f"validation accuracy {summary(scores)}")

model, _ = frozen_run(0, True, few_x, few_y)           # now feed it inputs three ways
for name, images in [("as in training", prepare(valid_x)), ("none", valid_x), ("0 to 255", 255 * valid_x)]:
    print(f"preprocessing {name:15s} accuracy {accuracy(model, images, valid_y):.3f}")
```

```text
backbone in eval mode: False  changed backbone entries: 12  validation accuracy 0.79 (0.76 to 0.84)
backbone in eval mode: True   changed backbone entries:  0  validation accuracy 0.79 (0.76 to 0.82)
preprocessing as in training  accuracy 0.788
preprocessing none            accuracy 0.444
preprocessing 0 to 255        accuracy 0.514
```

The accuracies barely differ here, because the rare drawings look much like the common ones. Without `eval()`, 12 backbone entries still changed (running means, running variances and batch counters of four batch-norm layers), and with unlike data or tiny batches that can matter. Preprocessing matters far more: the same model scored 0.788 with the source normalisation, 0.444 without it and 0.514 on pixels from 0 to 255. Five other trainings of the source network also lost much accuracy both ways.

**Different learning rates.** When fine-tuning, the backbone usually gets a smaller rate than the new head, so useful features are not thrown away in the first noisy steps. Use [parameter groups](../regularization/README.md#2-weight-decay-in-networks), as `fine_tune` does in the mini-project. A common refinement trains the head alone first and then everything; [Kumar and coauthors](https://arxiv.org/abs/2202.10054) analyse why that protects the features.

**With real pretrained weights**, torchvision offers a weights enum such as `ResNet18_Weights.DEFAULT`, and `weights.transforms()` returns the preprocessing that goes with it. Loading them downloads a file, so the lesson does not; the [notebook](notebook.ipynb) shows the optional call.

**Which strategy?** Two questions guide the choice: how much labelled target data you have, and how similar the target is to the source. These are starting points to test on validation data.

| Target data | Similar to the source | Unlike the source |
|---|---|---|
| little | feature extraction | try features from an earlier stage, or careful fine-tuning; compare with no transfer |
| plenty | fine-tune everything | fine-tune everything and compare with training from scratch |

**Negative transfer** means that starting from the source makes the target result worse than not using it ([Wang and coauthors](https://arxiv.org/abs/1811.09751)). In the [notebook](notebook.ipynb), a backbone trained to name stitched shapes in any thread colour is asked to name the thread colour. With frozen features it scores 0.26 where guessing gives 0.25, and training from scratch on the same 40 patches reaches 0.87.

**Check yourself:** (1) You call `model.train()` after freezing. Which call must follow? (2) A backbone learned to ignore colour, and your target grades fruit by colour. How would you notice the problem?

<details><summary>Answers</summary>

(1) `eval()` on the frozen backbone, since `train()` switches every submodule back. (2) By comparing with a baseline without transfer on the same validation data.
</details>

### 7. Domain shift

**Domain shift** means that the inputs in use come from a different distribution than the training inputs: a new camera, other lighting, another kind of paper. **Domain adaptation** tries to repair it, often with target images that have no labels. One cheap method recomputes the batch-norm statistics on unlabelled target images ([AdaBN](https://arxiv.org/abs/1603.04779)). No weight is trained. Below, the source network reads washed-out copies of its own script.

```python
def washed_out(images):
    return 0.35 * images + 0.55                 # greyer paper, much less contrast


def recompute_batchnorm(model, unlabelled):
    model = copy.deepcopy(model)
    for layer in model.modules():
        if isinstance(layer, nn.BatchNorm2d):
            layer.reset_running_stats()
            layer.momentum = None               # plain average over all batches
    model.train()                               # statistics update in train mode
    with torch.no_grad():                       # no labels, no gradients
        for batch in unlabelled.split(200):
            model(batch)
    return model.eval()


shifted = prepare(washed_out(check_x))
other_x = make_set(common, 50, seed=4)[0]                   # fresh drawings, labels thrown away
adapted = recompute_batchnorm(source_net, prepare(washed_out(other_x)))
print(f"clean drawings:              {accuracy(source_net, prepare(check_x), check_y):.3f}")
print(f"washed out:                  {accuracy(source_net, shifted, check_y):.3f}")
print(f"washed out, new statistics:  {accuracy(adapted, shifted, check_y):.3f}")
inverted = recompute_batchnorm(source_net, prepare(1 - other_x))
print(f"inverted, new statistics:    {accuracy(inverted, prepare(1 - check_x), check_y):.3f}")
```

```text
clean drawings:              0.940
washed out:                  0.062
washed out, new statistics:  0.916
inverted, new statistics:    0.121
```

Washing out took the network to chance (1/16 = 0.0625), and new statistics brought it back to 0.916, close to 0.940 on clean drawings. Inverted drawings stayed poor: a new mean and variance can shift and stretch a channel but cannot flip its sign. The same pattern held for five other trainings of the source network. Other methods train on the unlabelled images, for example by making source and target features hard to tell apart ([DANN](https://arxiv.org/abs/1505.07818)) or by treating confident predictions as labels (**pseudo-labelling**).

**Check yourself:** (1) Did the adaptation use target labels? (2) You still need some labelled target images. Why?

<details><summary>Answers</summary>

(1) No, only the images. (2) To measure whether the adaptation helped.
</details>

## Mini-project: how many drawings do you need?

Read the 5 rare letters three ways: **from scratch**, with **frozen features**, and by **fine-tuning**, with 3, 10, 30 and 100 drawings per letter. To be fair, every run gets the same drawings for a given seed, 100 Adam steps of batch 32, and the same number of tries: for each size, three learning rates are compared on the validation drawings, using seed 0. Five seeds are reported with their range. The test set is drawn only after all training is finished.

```python
def scratch(x, y, lr, seed):
    torch.manual_seed(seed)
    model = make_net(5)
    return train(model, prepare(x), y, torch.optim.Adam(model.parameters(), lr=lr), 100, seed)


def features(x, y, lr, seed):
    model = load_pretrained(5, seed).eval()
    with torch.no_grad():
        backbone, head = model
        f = backbone(prepare(x))                 # frozen backbone: compute features once
    train(head, f, y, torch.optim.Adam(head.parameters(), lr=lr), 100, seed)
    return model


def fine_tune(x, y, lr, seed):
    model = load_pretrained(5, seed)
    optimizer = torch.optim.Adam([{"params": model[0].parameters(), "lr": lr},
                                  {"params": model[1].parameters(), "lr": 0.01}])
    return train(model, prepare(x), y, optimizer, 100, seed)


methods = {"from scratch": (scratch, [0.003, 0.01, 0.03]),
           "frozen features": (features, [0.01, 0.03, 0.1]),
           "fine-tuning": (fine_tune, [1e-4, 3e-4, 1e-3])}
sizes = (3, 10, 30, 100)
trained, chosen = {}, {name: [] for name in methods}
for n in sizes:
    draws = [make_set(rare, n, seed=100 + seed) for seed in range(5)]   # same for all methods
    for name, (method, rates) in methods.items():
        tries = {lr: method(*draws[0], lr, 0) for lr in rates}
        best = max(rates, key=lambda lr: accuracy(tries[lr], prepare(valid_x), valid_y))
        chosen[name].append(best)
        trained[name, n] = [tries[best]] + [method(*draws[seed], best, seed) for seed in range(1, 5)]

test_x, test_y = make_set(rare, 400, seed=999)           # drawn and used only now
results = {}
print("drawings per letter:  " + "".join(f"{n:>20d}" for n in sizes))
for name in methods:
    results[name] = [[accuracy(m, prepare(test_x), test_y) for m in trained[name, n]] for n in sizes]
    print(f"{name:21s}" + "".join(f"{summary(r):>20s}" for r in results[name]))
print("chosen lr per size:", chosen)
```

```text
drawings per letter:                     3                  10                  30                 100
from scratch          0.50 (0.46 to 0.53) 0.70 (0.63 to 0.75) 0.90 (0.88 to 0.93) 0.92 (0.91 to 0.93)
frozen features       0.80 (0.78 to 0.83) 0.88 (0.83 to 0.90) 0.92 (0.91 to 0.93) 0.92 (0.90 to 0.92)
fine-tuning           0.80 (0.78 to 0.83) 0.89 (0.84 to 0.93) 0.94 (0.94 to 0.95) 0.96 (0.95 to 0.96)
chosen lr per size: {'from scratch': [0.01, 0.03, 0.01, 0.003], 'frozen features': [0.03, 0.01, 0.01, 0.1], 'fine-tuning': [0.001, 0.001, 0.001, 0.001]}
```

![Test accuracy against drawings per letter on a log scale. From scratch rises from about 0.5 to 0.92, frozen features from 0.80 to 0.92, fine-tuning from 0.80 to 0.96, each with a band over five seeds.](assets/transfer-curves.png)

With 3 or 10 drawings per letter, both transfer methods beat training from scratch in every seed, and their own ranges overlap, so this run does not rank them. With 30, training from scratch has closed much of the gap and fine-tuning is ahead of the other two in every seed. With 100, frozen features have not improved while fine-tuning reaches 0.96, which suggests that the fixed features set a ceiling. The chosen rates for the scratch and frozen runs jump around between sizes, since one seed and a short grid choose noisily; fine-tuning picked the largest rate every time, so a wider grid might help it. The validation set has 500 drawings. A real project with 15 training drawings would rarely have that.

## Common mistakes

- **Freezing with `requires_grad` only**, so batch-norm statistics keep moving.
- **Calling `model.train()` after freezing** and forgetting to put the backbone back in eval mode.
- **Using other preprocessing** than the pretrained model was trained with, including channel order and value range.
- **One large learning rate for a pretrained backbone**, which can wipe out what you borrowed.
- **Skipping the from-scratch baseline**, so negative transfer goes unseen.

## Why this matters for AI/ML

Labelled data is often the scarce part, so a pretrained backbone is a common first attempt for medical images, quality inspection or wildlife photographs. The checks on this page (preprocessing, eval mode, baseline, shift) apply to each. [Detection, segmentation and pose](../detection-segmentation-and-pose/README.md) models put other heads on these backbones, and residual connections appear in every [transformer](../transformers/README.md) block.

## Summary

Architectures are stems, stages and heads, and their cost is counted in parameters, multiply-adds and activation memory. Stacked 3 by 3 filters, 1 by 1 bottlenecks and depthwise separable layers buy more depth or less work. A residual block computes $x + F(x)$, which gives signals and gradients a direct path and lets deep stacks train. Transfer learning reuses a backbone: replace the head, freeze both gradients and batch-norm statistics or fine-tune with a small rate, keep the preprocessing, and compare with training from scratch.

## Further reading

Free books, documentation and papers are listed in [resources.md](resources.md). [paper.md](paper.md) summarizes the ResNet paper.

## Practice

- [Notebook](notebook.ipynb): the same ideas on invented quilt patches, including negative transfer.

  | Lesson section | Notebook section |
  |---|---|
  | 1 and 2. Reading and comparing architectures | 1. Stages and costs |
  | 3 and 4. Residual connections | 2. The gradient through a shortcut |
  | 5 and 6. Transfer and freezing | 3. Quilt patches, 4. Reuse the backbone |
  | 6. Negative transfer | 5. When transfer hurts |
  | 7. Domain shift | 6. A new light |

- [Exercises](exercises/problems.md) (with [solutions](exercises/solutions.md)): ten problems, easy to harder.
- [Assignment](assignment.md): read care symbols on garment labels from a handful of examples, and pass a checker.

---

[← Previous: Convolutional Networks](../convolutional-networks/README.md) | [Next: Detection Segmentation and Pose →](../detection-segmentation-and-pose/README.md)
