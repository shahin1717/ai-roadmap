# Convolutional Networks

**Course:** [Deep Learning](../README.md) · **Hands-on:** [notebook.ipynb](notebook.ipynb) · **Practice:** [exercises](exercises/problems.md), [assignment](assignment.md)

A rubber stamp means the same thing whether it lands in the middle of a slip or near a corner. A network made of fully connected layers does not know that: it has to learn the stamp again at every position. A convolutional network slides one small set of weights over the whole image, so a pattern it learns to find in one place can be found in the others. This topic builds that operation by hand, then uses it to classify images that your own code draws.

## Learning goals

By the end of this topic you can:

- compute a 1D and a 2D convolution by hand and with your own NumPy function;
- work out output shapes and parameter counts for convolution, pooling and transposed convolution layers;
- explain weight sharing, translation equivariance and invariance, and say where they break;
- compute the receptive field of a unit and check it with gradients;
- build and train a small CNN in PyTorch and compare it fairly with a fully connected network.

## Prerequisites

- [The dot product](../../math/linear-algebra/vectors-and-matrices/README.md#2-length-and-the-dot-product).
- [Training, validation and test sets](../../machine-learning/knn-and-model-evaluation/README.md#4-training-validation-and-test-sets), [mini-batches](../../math/calculus-and-optimization/gradient-descent-and-its-variants/README.md#5-stochastic-and-mini-batch-gradient-descent) and [Adam](../../math/calculus-and-optimization/gradient-descent-and-its-variants/README.md#9-adam).
- [Neural network basics](../neural-network-basics/README.md) (layers, ReLU, logits, the PyTorch training loop), [backpropagation](../backpropagation/README.md), and NumPy and PyTorch installed.

## Outline

The operation: [images](#1-images-are-arrays), [why not fully connected](#2-why-a-fully-connected-layer-is-a-poor-fit), [convolution by hand](#3-convolution-by-hand), [kernels](#4-what-a-kernel-detects), [output shapes](#5-padding-stride-and-dilation), [channels and code](#6-channels-parameters-and-conv2d-from-scratch). What it gives you: [equivariance](#7-weight-sharing-equivariance-and-invariance), [pooling](#8-pooling), [receptive field](#9-the-receptive-field), [a whole CNN](#10-a-cnn-layer-by-layer), [upsampling](#11-upsampling). Then a [mini-project](#mini-project-which-stamp-is-it).

> [!NOTE]
> **Concept ownership.** This topic teaches convolution, pooling, the receptive field, shape and parameter arithmetic, and upsampling. Layers and losses, backpropagation, and dropout and batch normalization are recapped and linked (see the [ownership map](../../docs/design-notes.md)).

| Left for later | Where |
|---|---|
| Famous architectures, residual networks, transfer learning | [CNN architectures](../cnn-architectures-and-transfer-learning/README.md) |
| Finding and outlining objects | [Detection, segmentation and pose](../detection-segmentation-and-pose/README.md) |
| Data augmentation, dropout, batch normalization | [Regularization](../regularization/README.md) |
| Sequence models beyond 1D convolution | [Recurrent networks](../recurrent-networks/README.md) |

## Key intuition

| Term | Meaning |
|---|---|
| kernel (filter) | a small array of learned weights that slides over the input |
| feature map | the output of one filter: a grid saying where its pattern appears |
| channel | one grid in a stack, such as the red values or one feature map |
| CNN | convolutional neural network: a network built mainly from convolution layers |

All images and measurements on this page are invented. Run the code blocks in order in one Python session.

### 1. Images are arrays

A grayscale image is a grid of numbers with a **height** $H$ and a **width** $W$. A colour image has three such grids for red, green and blue. Image files usually store whole numbers from 0 to 255, and networks are usually given decimals, often scaled to the range 0 to 1. NumPy and Matplotlib put the channel last, $(H, W, C)$. PyTorch convolution layers want $(N, C, H, W)$: the number of images, then channels, height and width.

```python
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

rng = np.random.default_rng(0)
photo = rng.integers(0, 256, size=(4, 5, 3), dtype=np.uint8)   # height, width, channels
pixels = torch.from_numpy(photo)
batch = pixels.permute(2, 0, 1).unsqueeze(0).float() / 255     # N, C, H, W
print(photo.shape, "->", tuple(batch.shape))
print(torch.equal(pixels.reshape(3, 4, 5), pixels.permute(2, 0, 1)))
```

```text
(4, 5, 3) -> (1, 3, 4, 5)
False
```

`permute` reorders the axes and keeps each pixel where it belongs. `reshape` only cuts the same list of numbers into new pieces, which scrambles the image without raising an error.

**Check yourself:** (1) What shape is a batch of 32 grayscale images of 28 by 28 pixels in PyTorch? (2) How many numbers does it hold?

<details><summary>Answers</summary>

(1) $(32, 1, 28, 28)$. The channel axis stays even when there is one channel. (2) $32 \times 28 \times 28 = 25088$.
</details>

### 2. Why a fully connected layer is a poor fit

A [fully connected layer](../neural-network-basics/README.md#4-layers-shapes-and-parameter-counts) gives every output its own weight for every input. Count them for a 200 by 200 colour photo and 1000 hidden units, and compare with 32 filters of size 3 by 3:

```python
def count(module):
    return sum(q.numel() for q in module.parameters())


print(f"{count(nn.Linear(200 * 200 * 3, 1000)):,}")
print(f"{count(nn.Conv2d(3, 32, kernel_size=3)):,}")
```

```text
120,001,000
896
```

The second problem is position. Picture a 5 by 5 image with a vertical line in column 1, and another with the line in column 2. Flattened into lists, they share no bright pixel, so their dot product is 0. A unit whose weights match the first line responds with 5 to it and with 0 to the second. A fully connected network can learn both, but only from examples of both, with separate weights for each.

**Check yourself:** (1) How many parameters does `nn.Linear(784, 100)` have? (2) You shuffle the pixels of every image in the same fixed way, before training and testing. Does a fully connected network care?

<details><summary>Answers</summary>

(1) $784 \times 100 + 100 = 78500$. (2) No. It treats inputs as an unordered list of features, apart from the random starting weights. A convolution would care a lot, since it relies on neighbours.
</details>

### 3. Convolution by hand

Start in one dimension. Take the input $x = (2, 2, 2, 7, 7, 7)$ and the kernel $w = (-1, 0, 1)$. Lay the kernel over the first three inputs, multiply matching entries, add, then move one step right and repeat. The windows $(2,2,2)$, $(2,2,7)$, $(2,7,7)$ and $(7,7,7)$ give $0, 5, 5, 0$. For the second, $-2 + 0 + 7 = 5$. Each output is a dot product between the kernel and a window of the input, plus a learned bias (zero here): $`y_i = b + \sum_{m=0}^{k-1} w_m x_{i+m}`$, where $k$ is the kernel size. The output is large exactly where the input jumps.

In two dimensions the window is a square. It moves along each row, then down:

```math
\begin{bmatrix} 1 & 1 & 4 & 4 \\ 1 & 1 & 4 & 4 \\ 1 & 1 & 4 & 4 \\ 1 & 1 & 1 & 1 \end{bmatrix}
\quad \text{with kernel} \quad
\begin{bmatrix} -1 & 0 & 1 \\ -1 & 0 & 1 \\ -1 & 0 & 1 \end{bmatrix}
\quad \text{gives} \quad
\begin{bmatrix} 9 & 9 \\ 6 & 6 \end{bmatrix}
```

For the top-left output, the right column of the window holds $4 + 4 + 4 = 12$ and the left column $1 + 1 + 1 = 3$, so the result is $12 - 3 = 9$.

**A note on the name.** Mathematics defines convolution with the kernel flipped. What deep learning libraries compute, without the flip, is called **cross-correlation**. This page follows the libraries and says convolution. On the 1D example, `np.correlate(x, w, mode="valid")` and `F.conv1d` give $(0, 5, 5, 0)$, while `np.convolve` flips the kernel and gives $(0, -5, -5, 0)$. For learned kernels the flip makes no difference, since training would learn the mirrored weights. It does matter when you copy a hand-designed kernel from a signal processing book.

The 1D form is also useful by itself. A microphone or a motion sensor gives a series in time, with one channel per signal, so a batch has shape $(N, C, L)$ for length $L$. `nn.Conv1d` slides kernels along time and can find a click or a footstep wherever it happens.

**Check yourself:** (1) Apply $w = (1, -1)$ to $x = (5, 5, 2, 2)$. (2) How long is the output of a kernel of size 5 on an input of length 12?

<details><summary>Answers</summary>

(1) $(5 - 5, 5 - 2, 2 - 2) = (0, 3, 0)$. (2) $12 - 5 + 1 = 8$.
</details>

### 4. What a kernel detects

A dot product is large when the two lists [point the same way](../../math/linear-algebra/vectors-and-matrices/README.md#2-length-and-the-dot-product). So a filter's output is large where the patch of image resembles its pattern of positive and negative weights. It also grows with brightness and contrast, so it is a match score without any normalising.

Three hand-made kernels show the idea. The **edge** kernels have weights that add to zero, so a flat region gives 0. The **blur** kernel is the average of a 3 by 3 window.

```math
\text{vertical edges} \begin{bmatrix} -1 & 0 & 1 \\ -2 & 0 & 2 \\ -1 & 0 & 1 \end{bmatrix}
\quad
\text{horizontal edges} \begin{bmatrix} -1 & -2 & -1 \\ 0 & 0 & 0 \\ 1 & 2 & 1 \end{bmatrix}
\quad
\text{blur} \; \frac{1}{9}\begin{bmatrix} 1 & 1 & 1 \\ 1 & 1 & 1 \\ 1 & 1 & 1 \end{bmatrix}
```

![A noisy drawing of a house; its vertical edge response, marking walls, door sides and roof slopes; its horizontal edge response, marking roof slopes, eaves, door top and floor; and a blurred copy with less noise.](assets/kernels.png)

*Each edge filter lights up for one direction of edge. The sign tells whether the image gets brighter or darker across it.* A CNN is not given these kernels: their weights start random and are learned by gradient descent, like any other weights.

**Check yourself:** (1) What does the vertical edge kernel give on a patch where every pixel is 0.7? (2) What would a kernel with 1 in the centre and 0 elsewhere do?

<details><summary>Answers</summary>

(1) Zero, because the weights add to zero. (2) Copy the input, apart from the border that is lost.
</details>

### 5. Padding, stride and dilation

Without extra steps the output is smaller than the input, and a corner pixel appears in only one 3 by 3 window while a central pixel appears in nine. Three settings control this:

- **Padding** $p$ adds $p$ rows or columns, usually of zeros, on each side.
- **Stride** $s$ moves the kernel $s$ pixels at a time.
- **Dilation** $d$ leaves gaps, so the weights sit $d$ pixels apart. A kernel of size $k$ then spans $d(k-1) + 1$ pixels with the same number of weights.

For input height $h_{\text{in}}$ (width works the same way, and $p$ means padding in this formula), with a floor that drops a last window that would stick out:

```math
h_{\text{out}} = \left\lfloor \frac{h_{\text{in}} + 2p - d\,(k-1) - 1}{s} \right\rfloor + 1
```

| $h_{\text{in}}$ | $k$ | $p$ | $s$ | $d$ | $h_{\text{out}}$ | What it shows |
|---|---|---|---|---|---|---|
| 28 | 3 | 0 | 1 | 1 | 26 | no padding loses $k - 1$ |
| 28 | 3 | 1 | 1 | 1 | 28 | "same" size |
| 28 | 3 | 1 | 2 | 1 | 14 | stride 2 halves |
| 8 | 3 | 0 | 2 | 1 | 3 | floor of 2.5, plus 1: column 7 is never read |
| 28 | 3 | 2 | 1 | 2 | 28 | the dilated kernel spans 5 |

For stride 1 and odd $k$, the size is preserved when $p = d(k-1)/2$. PyTorch accepts `padding="same"` for this, only with stride 1. Check the formula against the library on many settings:

```python
from itertools import product


def out_size(h_in, k, stride=1, padding=0, dilation=1):
    return (h_in + 2 * padding - dilation * (k - 1) - 1) // stride + 1


checked = 0
for h, k, s, p, d in product(range(5, 12), (1, 2, 3, 5), (1, 2, 3), (0, 1, 2), (1, 2)):
    if d * (k - 1) + 1 <= h + 2 * p:                 # the kernel must fit
        y = F.conv2d(torch.zeros(1, 1, h, h), torch.zeros(1, 1, k, k), stride=s, padding=p, dilation=d)
        assert y.shape[-1] == out_size(h, k, s, p, d)
        checked += 1
print(checked, "settings agree")
```

```text
486 settings agree
```

**Check yourself:** (1) Input 32, $k = 5$, $p = 0$, $s = 1$. Output? (2) Input 9, $k = 3$, $p = 1$, $s = 2$. Output?

<details><summary>Answers</summary>

(1) 28. (2) $\lfloor (9 + 2 - 2 - 1)/2 \rfloor + 1 = 5$.
</details>

### 6. Channels, parameters and conv2d from scratch

A layer usually reads several input channels and writes several output channels. Each filter has one $k \times k$ grid of weights **per input channel**. It adds the results across input channels, adds one bias, and produces one feature map. So the weight array has shape $(C_{\text{out}}, C_{\text{in}}, k, k)$, and the layer has $`C_{\text{out}}\,(C_{\text{in}}\,k^2 + 1)`$ parameters.
The count does not depend on the image size. A **1 by 1 convolution** looks at a single pixel position and mixes its channels. It is one small fully connected layer applied at every position, often used to change the number of channels cheaply. For example, `nn.Conv2d(3, 16, kernel_size=3)` stores a weight of shape $(16, 3, 3, 3)$ and 16 biases, 448 parameters, and `nn.Conv2d(16, 4, 1)` has 68.

**Grouped convolution** (`groups=g`) splits the channels into $g$ groups that do not see each other, which divides the weights by $g$. With one group per channel it is **depthwise**. A depthwise layer followed by a 1 by 1 layer is a **depthwise separable** convolution: from 64 to 128 channels with $k = 3$ it has $640 + 8320 = 8960$ parameters against 73856 for a standard layer, but it cannot express everything the standard layer can.

The operation itself fits in two loops over output positions. At each one, take a patch of shape (input channels, $k$, $k$) and take its dot product with every filter:

```python
def conv2d(x, w, b, stride=1, padding=0, dilation=1):
    """x: (C_in, H, W), w: (C_out, C_in, k, k), b: (C_out,). Returns (C_out, H_out, W_out)."""
    k = w.shape[-1]
    height, width = (out_size(n, k, stride, padding, dilation) for n in x.shape[1:])
    x = np.pad(x, ((0, 0), (padding, padding), (padding, padding)))
    span = dilation * (k - 1) + 1
    y = np.zeros((len(w), height, width))
    for i in range(height):
        for j in range(width):
            top, left = i * stride, j * stride
            patch = x[:, top:top + span:dilation, left:left + span:dilation]
            y[:, i, j] = np.tensordot(w, patch, axes=3) + b
    return y


x, w, b = rng.normal(size=(3, 9, 11)), rng.normal(size=(4, 3, 3, 3)), rng.normal(size=4)
mine = conv2d(x, w, b, stride=2, padding=2, dilation=2)
theirs = F.conv2d(torch.from_numpy(x)[None], torch.from_numpy(w), torch.from_numpy(b),
                  stride=2, padding=2, dilation=2)[0].numpy()
print(mine.shape, np.allclose(mine, theirs))
```

```text
(4, 5, 6) True
```

**The backward pass**, in short: each weight was used at every position, so by the [chain rule](../backpropagation/README.md#2-the-computational-graph-multiply-backwards) its gradient is a sum over all positions of the incoming gradient times the input value under that weight. The gradient for the input turns out to be a transposed convolution (section 11). Autograd does both, and the notebook checks them.

**Check yourself:** (1) Parameters of `nn.Conv2d(8, 16, 5)`? (2) A weight was used at 16 positions. How many terms are in its gradient?

<details><summary>Answers</summary>

(1) $16 \times (8 \times 25 + 1) = 3216$. (2) 16.
</details>

### 7. Weight sharing, equivariance and invariance

Using the same filter at every position is **weight sharing**. It cuts the parameter count and builds in an assumption: a pattern worth finding in one place is worth finding in all of them. It also gives **translation equivariance**: shift the input, and the output shifts the same way. **Invariance** is different: the output does not change at all. A feature map should be equivariant (it says where), while the final class should be roughly invariant (a moved stamp is still the same stamp).

To test equivariance exactly, use **circular padding**, where the image wraps around like a globe, together with `torch.roll`, which shifts with the same wrap:

```python
torch.manual_seed(0)
image, kernel3 = torch.rand(1, 1, 8, 8), torch.rand(1, 1, 3, 3) - 0.5


def shift(x, pixels=1):
    return torch.roll(x, shifts=pixels, dims=3)


def circular(x, stride=1):
    return F.conv2d(F.pad(x, (1, 1, 1, 1), mode="circular"), kernel3, stride=stride)


print("circular padding:", torch.allclose(circular(shift(image)), shift(circular(image))))
gap = F.conv2d(shift(image), kernel3, padding=1) - shift(F.conv2d(image, kernel3, padding=1))
differs = (gap.abs() > 1e-6)[0, 0].any(dim=0)
print("zero padding, columns that differ:", differs.nonzero().ravel().tolist())
print("stride 2, shift in 2 gives shift out 1:",
      torch.allclose(circular(shift(image, 2), 2), shift(circular(image, 2), 1)))
print("maximum, before and after:", circular(image).max().item() == circular(shift(image)).max().item(),
      "| stride 2:", circular(image, 2).max().item() == circular(shift(image), 2).max().item())
```

```text
circular padding: True
zero padding, columns that differ: [0, 1, 7]
stride 2, shift in 2 gives shift out 1: True
maximum, before and after: True | stride 2: False
```

With circular padding the equivariance is exact. With zero padding it holds in the middle and fails in columns 0, 1 and 7, near the borders. With stride 2, a shift of 2 comes out as a shift of 1. The last line shows invariance: the maximum of the stride 1 map ignores a one-pixel shift, while the maximum of the stride 2 map changes, because the shifted image is sampled at other places.

So a CNN is equivariant only approximately, and it becomes invariant only if something throws the position away. Real networks can change their answer after a one-pixel shift. Convolution also gives no equivariance to rotation or size.

**Check yourself:** (1) Is "where is the brightest pixel?" invariant or equivariant? (2) Is "how bright is the brightest pixel?" invariant?

<details><summary>Answers</summary>

(1) Equivariant: the answer moves with the image. (2) Yes, as long as that pixel stays inside the image.
</details>

### 8. Pooling

**Pooling** summarizes small windows of each channel separately. It has no parameters. **Max pooling** keeps the largest value, **average pooling** the mean. With 2 by 2 windows and stride 2 (in PyTorch the stride defaults to the window size):

```math
\begin{bmatrix} 1 & 3 & 2 & 0 \\ 4 & 2 & 1 & 1 \\ 0 & 0 & 5 & 6 \\ 1 & 2 & 7 & 8 \end{bmatrix}
\quad \text{max:} \begin{bmatrix} 4 & 2 \\ 2 & 8 \end{bmatrix}
\quad \text{average:} \begin{bmatrix} 2.5 & 1 \\ 0.75 & 6.5 \end{bmatrix}
```

**Global pooling** uses one window as large as the whole map, turning $(N, C, H, W)$ into $(N, C, 1, 1)$: one number per channel. The average version (`nn.AdaptiveAvgPool2d(1)`) is called **global average pooling**, and `nn.AdaptiveMaxPool2d(1)` takes the maximum.

Small windows give a little tolerance to position, since a value can move inside its window without changing the maximum. Across a window boundary it does change. Only global pooling forgets position completely.

**Check yourself:** (1) Output shape of `nn.MaxPool2d(2)` on $(8, 16, 14, 14)$? (2) On $(8, 16, 7, 7)$?

<details><summary>Answers</summary>

(1) $(8, 16, 7, 7)$. (2) $(8, 16, 3, 3)$: the last row and column are dropped by the floor.
</details>

### 9. The receptive field

The **receptive field** of a unit is the region of the input that can influence it. One 3 by 3 convolution sees 3 pixels across. Stacking a second one gives 5, because each of its inputs already saw 3.

Go through the layers keeping two numbers: the field size $r$, and the **jump** $j$, the distance in input pixels between neighbouring units. Start with $r_0 = j_0 = 1$. A layer (convolution or pooling) with kernel $k_l$, stride $s_l$ and dilation $d_l$ gives

```math
r_l = r_{l-1} + d_l\,(k_l - 1)\,j_{l-1}, \qquad j_l = j_{l-1}\,s_l.
```

For 3 by 3 convolution, 2 by 2 pooling, convolution, pooling, convolution, the sizes are 3, 4, 8, 10, 18. To check this, ask autograd which input pixels have a non-zero gradient for one output unit. All weights are set to 1, so nothing cancels:

```python
def receptive_field(layers):                 # layers: (kernel, stride, dilation)
    r, jump = 1, 1
    for k, s, d in layers:
        r, jump = r + d * (k - 1) * jump, jump * s
    return r


def measured_field(layers, size=40):
    x = torch.zeros(1, 1, size, size, requires_grad=True)
    h = x
    for k, s, d in layers:
        h = F.conv2d(h, torch.ones(1, 1, k, k), stride=s, dilation=d)
    h[0, 0, 0, 0].backward()                  # the top-left unit: its field starts at pixel 0
    return int(x.grad[0, 0].any(dim=1).nonzero().max()) + 1


conv3, pool2 = (3, 1, 1), (2, 2, 1)
for layers in ([conv3, conv3], [conv3, pool2, conv3, pool2, conv3], [(3, 1, 1), (3, 1, 2), (3, 1, 4)]):
    print(receptive_field(layers), measured_field(layers))
```

```text
5 5
18 18
15 15
```

The last stack shows why dilation is used: doubling it layer by layer widens the view quickly without any downsampling. Two stacked 3 by 3 layers see the same 5 pixels as one 5 by 5 layer, with 18 weights per channel pair instead of 25 (when the channel count stays the same) and an extra ReLU between them. This is the **theoretical** field. In trained and untrained networks the pixels near its centre usually have far more influence than those at the edge, so the **effective** field is smaller.

**Check yourself:** (1) Field of three 3 by 3 convolutions? (2) Does padding change it?

<details><summary>Answers</summary>

(1) 7. (2) No. Near a border part of the field simply lies on padding.
</details>

### 10. A CNN, layer by layer

A common layout for classification repeats **convolution, ReLU, pooling** a few times, so the maps get smaller while the channels increase. A **head** then turns the maps into one [logit](../neural-network-basics/README.md#7-outputs-and-losses) per class. ReLU is $\max(0, z)$, and the loss is cross-entropy on the logits.

```python
def make_cnn(head="max"):
    layers = [nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
              nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
              nn.Conv2d(16, 32, 3, padding=1), nn.ReLU()]
    if head == "flatten":
        layers += [nn.MaxPool2d(2), nn.Flatten(), nn.Linear(32 * 3 * 3, 4)]
    else:
        pool = nn.AdaptiveMaxPool2d(1) if head == "max" else nn.AdaptiveAvgPool2d(1)
        layers += [pool, nn.Flatten(), nn.Linear(32, 4)]
    return nn.Sequential(*layers)


h = torch.zeros(1, 1, 28, 28)
for layer in make_cnn():
    h = layer(h)
    if not isinstance(layer, nn.ReLU):
        print(f"{type(layer).__name__:18s} {str(tuple(h.shape)):15s} {count(layer):5d}")
print("total", count(make_cnn()))
```

```text
Conv2d             (1, 8, 28, 28)     80
MaxPool2d          (1, 8, 14, 14)      0
Conv2d             (1, 16, 14, 14)  1168
MaxPool2d          (1, 16, 7, 7)       0
Conv2d             (1, 32, 7, 7)    4640
AdaptiveMaxPool2d  (1, 32, 1, 1)       0
Flatten            (1, 32)             0
Linear             (1, 4)            132
total 6020
```

In deeper networks a batch normalization layer (`nn.BatchNorm2d`) usually sits between convolution and ReLU, and dropout, if used, mostly near the head. Both are taught in [regularization](../regularization/README.md).

**Check yourself:** (1) Which layer has most parameters here? (2) What changes in the table for a 56 by 56 input with the "max" head?

<details><summary>Answers</summary>

(1) The third convolution, 4640. (2) The height and width of the maps double. Parameter counts and the final shape $(1, 4)$ stay the same.
</details>

### 11. Upsampling

Some tasks, such as labelling every pixel, need large maps again. Two methods have no parameters, and `F.interpolate` offers both. **Nearest** upsampling repeats values. **Bilinear** upsampling draws straight lines between them: with PyTorch's default `align_corners=False`, doubling $(1, 3)$ samples the old grid at positions $-0.25, 0.25, 0.75, 1.25$, held inside the ends, giving $(1, 1.5, 2.5, 3)$. In 2D it does this along both axes.

A **transposed convolution** learns the upsampling. Each input value stamps a copy of the kernel, multiplied by that value, onto the output. The stamp moves $s$ places per input, and overlaps add. For input $(1, 2)$, kernel $(1, 1, 1)$ and stride 2:

| Output position | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| stamp of 1 | 1 | 1 | 1 | | |
| stamp of 2 | | | 2 | 2 | 2 |
| sum | 1 | 1 | 3 | 2 | 2 |

It reverses the shape change of a convolution, though it does not recover the original values, so the older name "deconvolution" misleads. With `output_padding` $o$ adding length on one side, its size is $`h_{\text{out}} = (h_{\text{in}} - 1)\,s - 2p + d\,(k-1) + o + 1`$.

`F.conv_transpose1d` gives the same five numbers. Now count how many stamps reach each output when the input has four values. Kernel 3 with stride 2 gives $1, 1, 2, 1, 2, 1, 2, 1, 1$, while kernel 4 with stride 2 and $p = 1$ gives $1, 2, 2, 2, 2, 2, 2, 1$. In an image the uneven count can show as a **checkerboard** pattern. A kernel size divisible by the stride evens out the count, though learned weights can still make a pattern. Another common choice is nearest or bilinear upsampling followed by an ordinary convolution.

![Three heat maps. Kernel 3 with stride 2 gives a checkerboard of overlap counts 1, 2 and 4. Kernel 4 with stride 2 gives an even interior. Nearest upsampling then a 3 by 3 convolution is also even inside.](assets/checkerboard.png)

*How many contributions each output pixel receives when all inputs and weights are 1.*

**Check yourself:** (1) Output size for input 7, $k = 4$, $s = 2$, $p = 1$? (2) Which of the two parameter-free methods can create values that were not in the input?

<details><summary>Answers</summary>

(1) $6 \times 2 - 2 + 3 + 1 = 14$. (2) Bilinear, which makes in-between values.
</details>

## Mini-project: which stamp is it?

A library's returns desk marks each slip with a rubber stamp: ring, square, triangle or cross. The code below draws them with random size, line thickness, tilt, ink and noise. In the training data every stamp is near the centre. There are two test sets: one drawn the same way, and one where the stamp has **moved** anywhere within 6 pixels of the centre.

```python
def segment_distance(u, v, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    t = np.clip(((u - a[0]) * dx + (v - a[1]) * dy) / (dx**2 + dy**2), 0, 1)
    return np.hypot(u - a[0] - t * dx, v - a[1] - t * dy)


def draw_stamp(kind, rng, shift):
    y, x = np.mgrid[0:28, 0:28] - 13.5
    x, y = x - rng.uniform(-shift, shift), y - rng.uniform(-shift, shift)
    angle, r = rng.uniform(-0.3, 0.3), rng.uniform(4.0, 5.5)
    u, v = np.cos(angle) * x + np.sin(angle) * y, np.cos(angle) * y - np.sin(angle) * x
    if kind == 0:                                                     # ring
        distance = np.abs(np.hypot(u, v) - 1.1 * r)
    else:
        corners = {1: [(-r, -r), (r, -r), (r, r), (-r, r)],           # square
                   2: [(0, -1.2 * r), (r, 0.6 * r), (-r, 0.6 * r)],   # triangle
                   3: [(-1.2 * r, 0), (1.2 * r, 0), (0, 0), (0, -1.2 * r), (0, 1.2 * r), (0, 0)]}[kind]
        distance = np.min([segment_distance(u, v, a, b)
                           for a, b in zip(corners, corners[1:] + corners[:1])], axis=0)
    ink = np.clip(rng.uniform(0.5, 1.1) + 0.5 - distance, 0, 1) * rng.uniform(0.7, 1.0)
    return np.clip(ink + rng.normal(0, 0.12, ink.shape), 0, 1)


def make_stamps(n, seed, shift=1.5):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 4, n)
    images = np.stack([draw_stamp(k, rng, shift) for k in labels])[:, None]
    return torch.tensor(images, dtype=torch.float32), torch.tensor(labels)


train_x, train_y = make_stamps(2000, seed=1)
same_x, same_y = make_stamps(1000, seed=2)
moved_x, moved_y = make_stamps(1000, seed=3, shift=6)
```

![Two rows of stamps. In the top row the ring, square, triangle and cross sit near the centre; in the bottom row the same shapes sit off centre.](assets/stamps.png)

*Top: how the training stamps look. Bottom: the moved test set.*

The baseline labels an image by the closest **average training image** of a class. The other models are a fully connected network and the CNN with three different heads, all with roughly 6000 to 7000 parameters, trained with the same data, optimizer, batch size and number of epochs, for five seeds. The twenty trainings take about half a minute in all on a laptop CPU.

```python
def train(model, images, labels, seed, epochs=8):
    order = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(epochs):
        for batch in torch.randperm(len(images), generator=order).split(64):
            optimizer.zero_grad()
            F.cross_entropy(model(images[batch]), labels[batch]).backward()
            optimizer.step()
    return model


def accuracy(model, images, labels):
    with torch.no_grad():
        return (model(images).argmax(dim=1) == labels).float().mean().item()


means = torch.stack([train_x[train_y == k].mean(dim=0) for k in range(4)]).flatten(1)
right = [(torch.cdist(x.flatten(1), means).argmin(dim=1) == y).float().mean().item()
         for x, y in [(same_x, same_y), (moved_x, moved_y)]]
print(f"average-image baseline: same {right[0]:.2f}, moved {right[1]:.2f}")

builders = {
    "MLP": lambda: nn.Sequential(nn.Flatten(), nn.Linear(784, 8), nn.ReLU(), nn.Linear(8, 4)),
    "CNN flatten": lambda: make_cnn("flatten"),
    "CNN average": lambda: make_cnn("average"),
    "CNN max": lambda: make_cnn("max"),
}
trained = {}
for name, build in builders.items():
    scores = []
    for seed in range(5):
        torch.manual_seed(seed)
        model = train(build(), train_x, train_y, seed)
        scores.append((accuracy(model, same_x, same_y), accuracy(model, moved_x, moved_y)))
        trained[name, seed] = model
    scores = np.array(scores)
    print(f"{name:12s} {count(model):5d} parameters   same {scores[:, 0].mean():.2f}   "
          f"moved {scores[:, 1].mean():.2f} (seeds {scores[:, 1].min():.2f} to {scores[:, 1].max():.2f})")
```

```text
average-image baseline: same 0.86, moved 0.22
MLP           6316 parameters   same 0.98   moved 0.23 (seeds 0.22 to 0.25)
CNN flatten   7044 parameters   same 1.00   moved 0.48 (seeds 0.45 to 0.52)
CNN average   6020 parameters   same 0.96   moved 0.94 (seeds 0.86 to 0.98)
CNN max       6020 parameters   same 1.00   moved 0.99 (seeds 0.99 to 1.00)
```

Chance is about 0.25, and your decimals may differ a little with another version or machine.

- On stamps drawn like the training data, the MLP does well, and that test gives no hint of a problem.
- On moved stamps the MLP and the baseline are no better than guessing. They learned where the ink is on the training slips.
- The CNN with the flatten head fails on many moved stamps too. Its convolutions are equivariant, but the final linear layer has a separate weight for every position.
- Global pooling removes position, and those networks keep working. With the same training budget, the maximum did better than the average on these images. Another task may rank them differently.

Teaching with moved copies (**data augmentation**, see [regularization](../regularization/README.md)) would help every model. The CNN gets part of that knowledge from its design.

### Looking inside

The first layer's filters and feature maps can be drawn like any image:

![Top row: eight learned 3 by 3 filters as red and blue squares. Bottom row: a triangle stamp and its eight feature maps. Two maps are active on the empty background, and the others on some sides of the triangle or on most of it.](assets/filters.png)

*One trained network (seed 0). Red weights or outputs are positive, blue negative (maps are shown after ReLU, so they have no blue).*

You can say what a particular filter responds to in this image, for example one side of a stroke. You cannot conclude from a picture that the network relies on that filter, that filters have tidy meanings, or what the deeper layers compute. Another seed gives other filters. To test a claim, change something and measure: set one channel to zero and see what happens to validation accuracy, as the [notebook](notebook.ipynb) does.

## Common mistakes

- **Using `reshape` or `view` to move the channel axis.** Use `permute`.
- **Feeding 0 to 255 values** to a network trained on values from 0 to 1.
- **Guessing the size of the first linear layer.** Compute it, or pass a dummy image through the layers.
- **Saying CNNs are translation invariant.** Convolution is equivariant, approximately; invariance needs pooling or training.
- **Testing only on data laid out like the training data,** which hid the MLP's failure above.
- **Applying softmax before `F.cross_entropy`,** which expects logits.

## Why this matters for AI/ML

Locality and weight sharing are assumptions about images, sometimes called an **inductive bias**. When they fit the data, a model needs fewer parameters and examples. When position itself carries meaning, such as a form where the same mark means different things in different boxes, throwing position away would hurt.

The same layers without the classification head produce the feature maps used by [detection and segmentation](../detection-segmentation-and-pose/README.md), and upsampling turns small maps back into full-size outputs. Convolutions also appear on audio and sensor series and in [generative models](../generative-models/README.md).

## Summary

A convolution layer takes dot products between small learned filters and every patch of its input. Padding, stride and dilation set the output size by one floor formula, and the parameter count $C_{\text{out}}(C_{\text{in}}k^2 + 1)$ ignores the image size. Sharing weights makes feature maps move with the input; pooling and, above all, global pooling turn that into tolerance to position. Stacking layers widens the receptive field, and transposed convolution or interpolation makes maps large again.

## Further reading

Free books, documentation and papers are listed in [resources.md](resources.md). [paper.md](paper.md) summarizes the 1998 paper on LeNet-5, an early and influential CNN.

## Practice

- [Notebook](notebook.ipynb): repeat the ideas on invented warehouse floor markings and sensor data.

  | Lesson section | Notebook section |
  |---|---|
  | 1 to 6. Images, convolution, shapes, backward pass | 1. Floor markings, 2. Kernels, 3. Shapes and parameters |
  | 7 to 9. Equivariance, pooling, receptive field | 4. Shifts and pooling, 5. Receptive field |
  | 10 and mini-project | 6. Train a CNN, 7. Inside the network |
  | 11 and 3 (1D) | 8. Upsampling, 9. A sensor series |

- [Exercises](exercises/problems.md) (with [solutions](exercises/solutions.md)): ten problems, easy to harder.
- [Assignment](assignment.md): read stencilled marks on crates wherever they are, and pass a checker.

---

[← Previous: Regularization](../regularization/README.md) | [Next: CNN Architectures and Transfer Learning →](../cnn-architectures-and-transfer-learning/README.md)
