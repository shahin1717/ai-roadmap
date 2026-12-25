# Exercises: Neural Network Basics

Ten problems, easy to harder. Do the first five on paper. For the rest you need NumPy and PyTorch. All the data is invented. Worked answers are in [solutions.md](solutions.md); give each problem a real attempt before you open them. Back to the [topic](../README.md).

## Warm up

**1. One neuron.** A neuron has weights $w = (2, -1)$ and bias $b = 0.5$. For the input $x = (1, 3)$, compute $z$, then the output with a sigmoid, ReLU, tanh and leaky ReLU with slope 0.1. Give one input for which $z = 0$.

**2. Shapes and counting.** An MLP has 12 inputs, hidden layers of 32 and 16 neurons with ReLU, and 4 outputs.

1. Write the shape of each weight matrix and bias vector, as PyTorch stores them.
2. How many parameters are there?
3. For a batch of 50 examples, what is the shape of each layer's output?
4. You double both hidden widths. Does the parameter count double?

**3. Collapse it.** Two layers have no activation between them:

```math
W^{(1)} = \begin{pmatrix} 1 & 2 \\ 0 & 1 \end{pmatrix}, \quad b^{(1)} = \begin{pmatrix} 1 \\ -1 \end{pmatrix}, \quad W^{(2)} = \begin{pmatrix} 3 & -1 \end{pmatrix}, \quad b^{(2)} = 2.
```

Find the single layer that computes the same function, and check it on the input $(1, 1)$.

**4. Slopes.** The slope of tanh is $1 - \tanh^2(z)$, and the slope of the sigmoid is $\sigma(z)(1 - \sigma(z))$.

1. Evaluate the tanh slope at $z = 0$ and $z = 2$.
2. A signal passes back through 10 sigmoid layers. Ignoring the weights, what is the largest possible product of the 10 slopes?

**5. Choose the output.** For each task give the number of outputs, the loss in PyTorch, and the shape and dtype of the target for a batch of 8.

1. Predict the resale price of a used tent.
2. Predict whether a parcel arrives late.
3. Name which one of 6 bird species is in a recording.
4. Flag which of 5 allergens a dish contains. A dish may contain several.

## Core

**6. Losses by hand.** (a) The logits are $(1, 3, 1)$ and the true class is the second one. Compute the softmax probabilities and the cross-entropy. (b) A binary model gives the logit $-2$ and the true label is 1. Compute the loss. (c) Check both with PyTorch. Which loss is larger, and why?

**7. Design a network.** Using one hidden layer of ReLU neurons and a linear output, choose weights by hand so that the network returns $\max(x_1, x_2)$ for **every** pair of numbers, negative ones included. Then check it in NumPy on 1000 random pairs. Hint: $\max(x_1, x_2) = x_1 + \max(0, x_2 - x_1)$, and you still have to pass $x_1$ through ReLU neurons.

**8. A safe cross-entropy.** Write `cross_entropy(logits, labels)` in NumPy for an array of shape `(n, K)` and integer labels, returning the mean loss. It must not produce `inf` or `nan` for logits as large as 10000. Compare it with `torch.nn.functional.cross_entropy` on random logits multiplied by 1, 100 and 10000.

## Harder

**9. Four bugs.** A candle maker records the wick width and the candle diameter, and whether the candle burned well. A colleague wrote this script, and it runs without any error. Save this as `candles.py`, run it, then find and fix four mistakes. One of them only affects the evaluation and another makes the loss stall well above zero.

```python
import numpy as np
import torch
from torch import nn

rng = np.random.default_rng(21)
wick = rng.uniform(1, 6, 800)                       # wick width in mm
width = rng.uniform(4, 10, 800)                     # candle diameter in cm
miss = wick - 0.55 * width + 0.5 + rng.normal(0, 0.1, 800)    # distance from the ideal wick
X = np.column_stack([wick, width])
y = (np.abs(miss) < 0.9).astype(np.int64)            # 1 burns well, 0 tunnels or smokes
X_train, X_val, y_train, y_val = X[:600], X[600:], y[:600], y[600:]


def scale(A):
    return torch.tensor((A - A.mean(axis=0)) / A.std(axis=0), dtype=torch.float32)


torch.manual_seed(0)
model = nn.Sequential(nn.Linear(2, 32), nn.Linear(32, 32), nn.Linear(32, 2), nn.Softmax(dim=1))
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
for step in range(300):
    loss = loss_fn(model(scale(X_train)), torch.from_numpy(y_train))
    loss.backward()
    optimizer.step()

with torch.no_grad():
    accuracy = (model(scale(X_val)).argmax(dim=1).numpy() == y_val).mean()
print(f"final training loss {loss.item():.3f}, validation accuracy {accuracy:.3f}")
```

```text
final training loss 0.682, validation accuracy 0.695
```

After each fix, run it again and note what changed. What is the accuracy of always answering "not well"?

**10. How wide?** Points are spread evenly over a square, and the label says whether a point lies inside a disk of radius 1.2 around the middle. You use one hidden layer of ReLU neurons.

1. **Before running anything**, guess the smallest width whose decision region can be closed (bounded on all sides). Hint: what is the smallest number of straight sides a closed shape can have?
2. Train widths 1, 2, 3, 4, 8 and 32, with 10 seeds each, and report the median, worst and best accuracy on held-out points.
3. Explain why the best width 3 run and the worst width 3 run differ so much. What does this say about the universal approximation theorem?
