# Exercises: Backpropagation

Ten problems, easy to harder. Do the first five on paper. The rest need NumPy, and problem 6 needs PyTorch. All numbers and data are invented. Worked answers are in [solutions.md](solutions.md). Give each problem a real attempt before you open them. Back to the [topic](../README.md).

## Warm up

**1. A graph by hand.** Let $`L = \max(a, b) \cdot (a + c)`$ with $a = 4$, $b = 1$, $c = -2$.

1. Draw the graph, run the forward pass and find the gradients of $L$ with respect to $a$, $b$ and $c$.
2. One input gets no gradient. Why?
3. Repeat with $b = 5$.

**2. Count the passes.** A network has layers of 20, 50, 50 and 1 units. How many parameters does it have? How many forward passes does a gradient cost with central differences? With one-sided differences? At 2 milliseconds per pass, how long is one central-difference gradient?

**3. One neuron, two losses.** A sigmoid neuron has weights $w = (2, 1)$ and bias 0. The input is $x = (1, -2)$ and the target is $y = 1$.

1. Find $z$, $\hat y$ and the gradients of $w$ and $b$ for the squared error $(\hat y - y)^2$.
2. Do the same for cross-entropy.
3. Change the weights to $(-1, 2)$, so that the neuron is confidently wrong. Find $`\partial L/\partial z`$ for both losses. Which one would you rather train with, and why?

**4. Softmax by hand.** The logits are $`z = (0, \ln 2, \ln 5)`$ and the true class is 0.

1. Find the probabilities, the loss and the gradient with respect to $z$.
2. Add a second example with logits $(0, 0, 0)$ and true class 2. The cost is the mean loss of the two. Write down the 2 by 3 matrix $G$.

**5. Shapes.** A linear layer has 20 inputs and 8 outputs, and the batch has 64 examples. $G$ is the gradient of the mean cost with respect to $Z$. For each line, say whether it is right. If not, say what happens when you run it.

```text
(a)  dW = A.T @ G
(b)  dW = G.T @ A
(c)  dW = G.T @ A / 64
(d)  db = G.sum(axis=1)
(e)  dA = G @ W
```

## Core

**6. Predict, then run.** Write down what each `print` shows before you run it.

```python
import torch

w = torch.tensor(3.0, requires_grad=True)
y = w * w
(y + y.detach() * w).backward()
print(w.grad.item())
(2 * w).backward()
print(w.grad.item())
with torch.no_grad():
    v = 5 * w
print(v.requires_grad)
```

**7. Two new nodes.** Give the engine of [section 7](../README.md#7-a-tiny-autograd-engine) division and $\tanh$. Test $`f = \tanh(a/b)`$ at $a = 1$, $b = 2$: print the value and both gradients, and compare them with central differences.

**8. Centering a row.** An operation subtracts from each entry the mean of its row: $`Y_{ij} = A_{ij} - \frac{1}{p}\sum_{k} A_{ik}`$, where $p$ is the number of columns. Derive the backward pass, write both functions in NumPy, and check your gradient with central differences.

**9. Three bugs.** This code computes the cost and gradients of a two-layer ReLU network with squared error. It runs without any error and has three mistakes. Find them with a gradient check, and fix one at a time.

```python
import numpy as np

rng = np.random.default_rng(0)
X, y = rng.normal(size=(5, 5)), rng.normal(size=(5, 5))
W1, b1, W2, b2 = rng.normal(size=(5, 5)), np.zeros(5), rng.normal(size=(5, 5)), np.zeros(5)


def loss_and_grads():
    Z1 = X @ W1.T + b1
    A1 = np.maximum(Z1, 0)
    P = A1 @ W2.T + b2
    J = np.mean(np.sum((P - y) ** 2, axis=1))     # mean over examples of the summed squared error
    G = (P - y) / len(X)
    dW2, db2 = G.T @ A1, G.sum(axis=0)
    G1 = (G @ W2) * Z1
    dW1, db1 = G1.T @ X, G1.mean(axis=0)
    return J, [dW1, db1, dW2, db2]
```

## Harder

**10. The same weights twice.** A network computes $`Z = X W^\top`$, then $`A = \mathrm{ReLU}(Z)`$, then $`P = A W^\top`$ with the **same** square matrix $W$, and the cost is $`J = \frac{1}{2n}\sum (P - Y)^2`$.

1. Derive $`\partial J/\partial W`$. Which rule from the lesson do you need?
2. Implement it and check it with central differences.
3. What does your check report if you keep only the gradient from the second use?
