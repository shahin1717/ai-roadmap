# Exercises: Convolutional Networks

Ten problems, easy to harder. Do the first five on paper. For the rest you need NumPy and PyTorch. All the data is invented. Worked answers are in [solutions.md](solutions.md); give each problem a real attempt before you open them. Back to the [topic](../README.md).

As in the lesson, "convolution" here means cross-correlation: the kernel is not flipped.

## Warm up

**1. One dimension by hand.** A sensor gives $x = (4, 4, 4, 9, 4, 4, 4)$. Apply the kernel $w = (-1, 2, -1)$ with no padding and stride 1.

1. Write the output and its length.
2. What does this kernel pick out, and what does it give on a steadily rising series such as $(1, 2, 3, 4, 5)$?
3. What would mathematical convolution, with the flip, give for this particular kernel? Why?

**2. Two dimensions and stride.** Take

```math
X = \begin{bmatrix} 2 & 0 & 1 & 3 \\ 1 & 4 & 0 & 1 \\ 0 & 2 & 5 & 0 \\ 3 & 1 & 0 & 2 \end{bmatrix}, \qquad
K = \begin{bmatrix} 1 & 0 \\ 0 & -1 \end{bmatrix}.
```

1. Compute the output with stride 1 and no padding.
2. Compute it with stride 2. Which entries of your first answer are these?

**3. Follow the shapes.** A batch of colour images of shape $(16, 3, 64, 64)$ goes through these layers in order:

1. `nn.Conv2d(3, 12, kernel_size=5)`
2. `nn.MaxPool2d(2)`
3. `nn.Conv2d(12, 24, kernel_size=3, stride=2, padding=1)`
4. `nn.Conv2d(24, 24, kernel_size=3, padding=2, dilation=2)`
5. `nn.MaxPool2d(2)`
6. `nn.Flatten()`
7. `nn.Linear(?, 5)`

Give the shape after each layer and the missing number. What happens to that number if the images are 96 by 96, and how could you change the network so that it accepts both sizes?

**4. Count the parameters.**

1. Count the parameters of each layer in problem 3 with 64 by 64 images, and the total.
2. A depthwise 3 by 3 convolution on $C_{\text{in}}$ channels followed by a 1 by 1 convolution to $C_{\text{out}}$ channels replaces a standard 3 by 3 convolution. Ignoring biases, show that the ratio of their weight counts is $1/C_{\text{out}} + 1/9$.

**5. Receptive field.** A network has: 5 by 5 convolution, 2 by 2 pooling with stride 2, 3 by 3 convolution, 3 by 3 convolution, 2 by 2 pooling with stride 2.

1. Compute the receptive field and the jump after each layer.
2. How many 3 by 3 convolutions with stride 1 and no pooling would reach a field of at least the same size?

## Core

**6. Design a kernel.** You want to find single bright specks on a flat background, in an image where all other pixels are equal.

1. Design a 3 by 3 kernel that gives 0 on any flat region and a large value centred on a speck.
2. Check it with `F.conv2d` on a 7 by 7 image of value 0.3 with one pixel set to 1.0.
3. What does your kernel give next to the speck, and on the edge between a dark half and a bright half?

**7. Pooling from scratch.** Write `pool2d(x, size, stride, how)` for an array of shape `(C, H, W)`, where `how` is `np.max` or `np.mean`. Check it against `F.max_pool2d` and `F.avg_pool2d` for `size=3, stride=2` on random data. Why does average pooling with stride 1 look like a convolution, and why does max pooling not?

**8. Three bugs.** This code is meant to classify RGB images of 32 by 32 pixels into 4 classes. It has three mistakes. One raises an error; the other two do not.

```python
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

torch.manual_seed(0)
rng = np.random.default_rng(0)
photos = rng.integers(0, 256, size=(8, 32, 32, 3), dtype=np.uint8)
labels = torch.tensor(rng.integers(0, 4, 8))

batch = torch.from_numpy(photos).reshape(8, 3, 32, 32).float() / 255
model = nn.Sequential(
    nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(8, 16, 3), nn.ReLU(), nn.MaxPool2d(2),
    nn.Flatten(), nn.Linear(16 * 8 * 8, 4), nn.Softmax(dim=1),
)
try:
    loss = F.cross_entropy(model(batch), labels)
    print(loss.item())
except RuntimeError as error:
    print("RuntimeError:", error)
```

Find all three, explain what each does, and fix the code.

## Harder

**9. A transposed convolution is a transpose.** Take a 1D convolution with kernel $(a, b, c)$, stride 2 and no padding, applied to an input of length 5.

1. It is a linear map from $\mathbb{R}^5$ to $\mathbb{R}^2$. Write its 2 by 5 matrix $M$.
2. Compute $M^\top (y_1, y_2)$ by hand and compare it with the stamping rule for a transposed convolution.
3. Check both with `F.conv1d` and `F.conv_transpose1d` using $(a, b, c) = (1, 2, 3)$, the input $(1, 0, 2, 1, 1)$ and $y = (1, 10)$.
4. Is $M^\top M x$ equal to $x$? What does that say about the name "deconvolution"?

**10. How much shift does pooling forgive?** Build a feature extractor of two blocks, each a 3 by 3 convolution with circular padding (`padding_mode="circular"`), ReLU and 2 by 2 max pooling, with random weights. Feed it a random 1 by 16 by 16 image and shifted copies made with `torch.roll`.

1. Predict for which shifts from 1 to 8 the output is an exact shifted copy of the original output, and by how much.
2. Predict for which shifts the **global** maximum of each output channel stays the same.
3. Write code that tests both, and explain any surprise.
