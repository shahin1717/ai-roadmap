# Solutions: Convolutional Networks

Back to the [problems](problems.md) or the [topic](../README.md). Run the code blocks of one problem in order; problems 6, 7, 9 and 10 start from these imports:

```python
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
```

## 1. One dimension by hand

The windows are $(4,4,4)$, $(4,4,9)$, $(4,9,4)$, $(9,4,4)$ and $(4,4,4)$. Each output is minus the left entry, plus twice the middle, minus the right:

1. $(0, -5, 10, -5, 0)$, of length $7 - 3 + 1 = 5$.
2. It responds to a value that differs from its two neighbours, here the spike. On a steady rise every window is $(t-1, t, t+1)$, and $-(t-1) + 2t - (t+1) = 0$. It ignores both the level and the slope.
3. The same output. The kernel reads the same in both directions, so flipping it changes nothing.

## 2. Two dimensions and stride

With this kernel each output is the top-left entry of the window minus the bottom-right one.

```math
\text{stride 1:} \begin{bmatrix} 2-4 & 0-0 & 1-1 \\ 1-2 & 4-5 & 0-0 \\ 0-1 & 2-0 & 5-2 \end{bmatrix}
= \begin{bmatrix} -2 & 0 & 0 \\ -1 & -1 & 0 \\ -1 & 2 & 3 \end{bmatrix}
\qquad
\text{stride 2:} \begin{bmatrix} -2 & 0 \\ -1 & 3 \end{bmatrix}
```

The stride 2 result keeps rows 0 and 2 and columns 0 and 2 of the stride 1 result.

## 3. Follow the shapes

| Layer | Calculation of the height | Output shape | Parameters |
|---|---|---|---|
| conv 5 by 5 | $64 - 4 = 60$ | (16, 12, 60, 60) | $12 \times (3 \times 25 + 1) = 912$ |
| max pool 2 | $60 / 2 = 30$ | (16, 12, 30, 30) | 0 |
| conv, stride 2, padding 1 | $\lfloor (30 + 2 - 3)/2 \rfloor + 1 = 15$ | (16, 24, 15, 15) | $24 \times (12 \times 9 + 1) = 2616$ |
| conv, dilation 2, padding 2 | $15 + 4 - 4 - 1 + 1 = 15$ | (16, 24, 15, 15) | $24 \times (24 \times 9 + 1) = 5208$ |
| max pool 2 | $\lfloor 15 / 2 \rfloor = 7$ | (16, 24, 7, 7) | 0 |
| flatten | $24 \times 7 \times 7$ | (16, 1176) | 0 |
| linear | | (16, 5) | $1176 \times 5 + 5 = 5885$ |

The missing number is 1176. With 96 by 96 images the heights are 92, 46, 23, 23 and 11, so it becomes $24 \times 121 = 2904$ and the old linear layer fails. Replace the last pooling and flatten by global pooling followed by flatten, and use `nn.Linear(24, 5)`. That accepts both sizes, at the price of forgetting where things were.

## 4. Count the parameters

1. The last column above adds to $912 + 2616 + 5208 + 5885 = 14621$. The dense layer at the end holds 40% of it.
2. The standard layer has $`9\,C_{\text{in}}C_{\text{out}}`$ weights. The depthwise layer has $`9\,C_{\text{in}}`$ and the 1 by 1 layer $C_{\text{in}}C_{\text{out}}$. So

```math
\frac{9\,C_{\text{in}} + C_{\text{in}}C_{\text{out}}}{9\,C_{\text{in}}C_{\text{out}}} = \frac{1}{C_{\text{out}}} + \frac{1}{9}.
```

With many output channels the pair needs roughly a ninth of the weights.

## 5. Receptive field

| Layer | Field | Jump |
|---|---|---|
| start | 1 | 1 |
| conv 5 | $1 + 4 \times 1 = 5$ | 1 |
| pool 2 | $5 + 1 \times 1 = 6$ | 2 |
| conv 3 | $6 + 2 \times 2 = 10$ | 2 |
| conv 3 | $10 + 2 \times 2 = 14$ | 2 |
| pool 2 | $14 + 1 \times 2 = 16$ | 4 |

Without pooling, $k$ layers of 3 by 3 give a field of $2k + 1$. Reaching at least 16 needs $k = 8$, with a field of 17. Downsampling gets there with three convolutions.

## 6. Design a kernel

Put a positive weight in the centre and negative weights around it that add up to minus the centre.

```python
speck = torch.full((1, 1, 7, 7), 0.3)
speck[0, 0, 3, 3] = 1.0
kernel = torch.full((1, 1, 3, 3), -1.0)
kernel[0, 0, 1, 1] = 8.0
response = F.conv2d(speck, kernel)[0, 0]
print(response.round(decimals=1) + 0.0)     # adding 0.0 turns -0.0 into 0.0
```

```text
tensor([[ 0.0000,  0.0000,  0.0000,  0.0000,  0.0000],
        [ 0.0000, -0.7000, -0.7000, -0.7000,  0.0000],
        [ 0.0000, -0.7000,  5.6000, -0.7000,  0.0000],
        [ 0.0000, -0.7000, -0.7000, -0.7000,  0.0000],
        [ 0.0000,  0.0000,  0.0000,  0.0000,  0.0000]])
```

The centre is $8 \times 0.7 = 5.6$ and its eight neighbours are $-0.7$, because each has the speck under one of the negative weights. Flat windows give 0 up to rounding.

On a vertical edge between $0$ on the left and $1$ on the right, a window whose centre is on the bright side has three dark pixels under weights of $-1$, so it gives $+3$. On the dark side it gives $-3$. The kernel is a speck finder, but it also reacts to edges, only less strongly.

## 7. Pooling from scratch

```python
def pool2d(x, size, stride, how):
    channels, height, width = x.shape
    out_h, out_w = (height - size) // stride + 1, (width - size) // stride + 1
    y = np.zeros((channels, out_h, out_w))
    for i in range(out_h):
        for j in range(out_w):
            window = x[:, i * stride:i * stride + size, j * stride:j * stride + size]
            y[:, i, j] = how(window, axis=(1, 2))
    return y


x = np.random.default_rng(0).normal(size=(3, 8, 9))
for how, library in [(np.max, F.max_pool2d), (np.mean, F.avg_pool2d)]:
    theirs = library(torch.from_numpy(x)[None], 3, stride=2)[0].numpy()
    print(how.__name__, pool2d(x, 3, 2, how).shape, np.allclose(pool2d(x, 3, 2, how), theirs))
```

```text
max (3, 3, 4) True
mean (3, 3, 4) True
```

Average pooling is a fixed linear operation: it is a depthwise convolution whose weights are all $1/\text{size}^2$. Taking a maximum is not linear (the maximum of a sum is usually not the sum of the maxima), so no choice of kernel weights can reproduce it.

## 8. Three bugs

1. `reshape(8, 3, 32, 32)` does not move the channel axis. It cuts the same list of numbers into scrambled images, silently. Use `permute(0, 3, 1, 2)`.
2. The second convolution has no padding, so the maps go from 16 to 14 and pooling leaves 7. The linear layer expects $16 \times 8 \times 8$, which raises the error. Use `16 * 7 * 7`, or add `padding=1`.
3. `nn.Softmax` before `F.cross_entropy` applies softmax twice. There is no error, but the loss can never get close to 0 and the gradients are weak. Delete the softmax layer.

```python
torch.manual_seed(0)
rng = np.random.default_rng(0)
photos = rng.integers(0, 256, size=(8, 32, 32, 3), dtype=np.uint8)
labels = torch.tensor(rng.integers(0, 4, 8))

batch = torch.from_numpy(photos).permute(0, 3, 1, 2).float() / 255
model = nn.Sequential(
    nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Flatten(), nn.Linear(16 * 8 * 8, 4),
)
print(tuple(model(batch).shape), round(F.cross_entropy(model(batch), labels).item(), 2))
```

```text
(8, 4) 1.4
```

A loss near $\ln 4 \approx 1.39$ is what an untrained classifier with 4 classes should show.

## 9. A transposed convolution is a transpose

The first window covers inputs 1 to 3 and the second inputs 3 to 5:

```math
M = \begin{bmatrix} a & b & c & 0 & 0 \\ 0 & 0 & a & b & c \end{bmatrix},
\qquad
M^\top \begin{bmatrix} y_1 \\ y_2 \end{bmatrix} = (a y_1,\; b y_1,\; c y_1 + a y_2,\; b y_2,\; c y_2).
```

That is the stamping rule: $y_1$ times the kernel at positions 1 to 3, plus $y_2$ times the kernel two places further on, with overlaps added.

```python
kernel = torch.tensor([[[1.0, 2.0, 3.0]]])
x = torch.tensor([[[1.0, 0.0, 2.0, 1.0, 1.0]]])
y = torch.tensor([[[1.0, 10.0]]])
M = torch.tensor([[1.0, 2, 3, 0, 0], [0, 0, 1, 2, 3]])
print(F.conv1d(x, kernel, stride=2)[0, 0].tolist(), (M @ x[0, 0]).tolist())
print(F.conv_transpose1d(y, kernel, stride=2)[0, 0].tolist(), (M.T @ y[0, 0]).tolist())
print((M.T @ M @ x[0, 0]).tolist())
```

```text
[7.0, 7.0] [7.0, 7.0]
[1.0, 2.0, 13.0, 20.0, 30.0] [1.0, 2.0, 13.0, 20.0, 30.0]
[7.0, 14.0, 28.0, 14.0, 21.0]
```

$M^\top M x$ is nothing like $x$. The transposed convolution restores the **shape** of the input and the pattern of which positions connect to which. It does not undo the convolution: a map from 5 numbers to 2 loses information that no later step can recover.

## 10. How much shift does pooling forgive?

Circular convolution is exactly equivariant, so only the two poolings matter. A shift of $t$ pixels comes through the first pooling as an exact shift only if $t$ is even, giving $t/2$. That comes through the second only if $t/2$ is even. So the output is a shifted copy exactly for multiples of 4, shifted by $t/4$.

For the global maximum, the last pooling never matters, since the maximum of the maxima of 2 by 2 windows is the maximum of everything inside them. What counts is whether the maps that enter it are a shifted copy of the original ones. For every even $t$ they are. For odd $t$ the first pooling groups different pixels together, so the second convolution receives a different input.

```python
torch.manual_seed(0)
net = nn.Sequential(
    nn.Conv2d(1, 4, 3, padding=1, padding_mode="circular"), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(4, 4, 3, padding=1, padding_mode="circular"), nn.ReLU(), nn.MaxPool2d(2),
)
image = torch.rand(1, 1, 16, 16)
with torch.no_grad():
    base = net(image)
    for t in range(1, 9):
        out = net(torch.roll(image, t, dims=3))
        copy = t % 4 == 0 and torch.allclose(out, torch.roll(base, t // 4, dims=3))
        same_max = torch.allclose(out.amax(dim=(2, 3)), base.amax(dim=(2, 3)))
        print(f"shift {t}: shifted copy {copy!s:5}  same global maxima {same_max}")
```

```text
shift 1: shifted copy False  same global maxima False
shift 2: shifted copy False  same global maxima True
shift 3: shifted copy False  same global maxima False
shift 4: shifted copy True   same global maxima True
shift 5: shifted copy False  same global maxima False
shift 6: shifted copy False  same global maxima True
shift 7: shifted copy False  same global maxima False
shift 8: shifted copy True   same global maxima True
```

Only shifts of 4 and 8 give an exact copy. The global maxima also survive shifts of 2 and 6, which is the surprise if you expected the two answers to match. They changed for every odd shift, so pooling followed by global pooling is not invariant to a one-pixel shift. Training can make the dependence small, but the layers do not guarantee it.
