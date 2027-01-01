# Exercises: CNN Architectures and Transfer Learning

Go through them in order. Try each one on paper before running code. Answers are in [solutions.md](solutions.md), and the ideas are in the [lesson](../README.md).

## 1. Count a network by hand

A grayscale image is 64 by 64. It goes through a convolution with 16 filters of 5 by 5, stride 2 and padding 2, then ReLU, then 2 by 2 max pooling, then a convolution with 32 filters of 3 by 3 and padding 1, then global average pooling and a linear layer with 10 outputs. All layers have biases. Find the output shape of each convolution, the number of parameters and the number of multiply-adds. Then check with code.

## 2. Small filters against one large filter

Five layers of 3 by 3 convolutions, stride 1, 64 channels in and out, no biases.

1. How large is the region of the input that one output value sees?
2. How many weights do the five layers have, and how many would one layer with that receptive field have?
3. Name two other differences between the two designs.

## 3. The cost of an Inception branch

Maps of 14 by 14 with 256 channels enter a 5 by 5 branch with 64 filters. Count the multiply-adds of the branch done directly, and with a 1 by 1 convolution that first reduces to 32 channels. Ignore biases. How many times cheaper is the second version?

## 4. Depthwise separable ratios

Use $`1/N + 1/k^2`$ to find the cost ratio for $k = 3$ and $k = 7$ with $N = 128$. Then check the $k = 7$ case by building both versions in PyTorch with 64 input channels and counting weights (no biases). Why is the weight ratio the same as the multiply-add ratio?

## 5. A gradient through three blocks

Each block computes $`y = x + 0.5\tanh(x)`$ on a single number. Three blocks are stacked and the input is $x = 0$.

1. What is the derivative of the output with respect to the input?
2. What is it without the shortcuts?
3. Check both with autograd.
4. What goes wrong for $`y = x - \tanh(x)`$ at $x = 0$?

## 6. Build a bottleneck block

Write a bottleneck block with `c_in` input channels, `c_mid` middle channels and `4 * c_mid` output channels, a stride, and a projection shortcut when the shape changes. Put the stride on the 3 by 3 convolution, as torchvision does. Use the attribute names of `torchvision.models.resnet.Bottleneck` (`conv1`, `bn1`, ..., `downsample`), copy torchvision's weights into your block and check that the outputs agree.

## 7. Give the plain network more chances

In the lesson the 33-layer plain network did badly after 200 steps at one learning rate. Perhaps it only needed another rate or more time. Train the 33-layer plain and residual networks with learning rates 0.003, 0.01 and 0.03, two seeds each, and record the training accuracy after 200 and after 400 steps. Does your conclusion change?

## 8. Find the freezing bug

This code is meant to train only the head. Run it, see what changes in the backbone, and fix it.

```python
import torch
from torch import nn

torch.manual_seed(0)
backbone = nn.Sequential(nn.Linear(8, 16), nn.BatchNorm1d(16), nn.ReLU())
head = nn.Linear(16, 3)
model = nn.Sequential(backbone, head)

for p in backbone.parameters():
    p.requires_grad_(False)
backbone.eval()
x, y = torch.randn(64, 8) + 2, torch.randint(3, (64,))
optimizer = torch.optim.SGD(head.parameters(), lr=0.1)
for step in range(5):
    model.train()
    optimizer.zero_grad()
    nn.functional.cross_entropy(model(x), y).backward()
    optimizer.step()
```

## 9. Let the preprocessing travel with the model

Write a module `Normalise(mean, std)` that standardises its input, and stores `mean` and `std` so that they are saved in the `state_dict`. Put it in front of a small convolutional network. Save the whole thing, load it into a second copy that was built with different placeholder numbers, and check that both give the same output on raw images in the range 0 to 1.

## 10. Which images to adapt on

Make four classes of points in two dimensions, centred at (2, 2), (-2, 2), (-2, -2) and (2, -2), with noise of standard deviation 0.6. Train a small network with a batch-norm layer after its first linear layer. Shift the test inputs with $`0.5x + 3`$. Then recompute the batch-norm statistics in two ways: from unlabelled shifted points of all four classes, and from unlabelled shifted points of one class only. Compare the accuracies and explain them.
