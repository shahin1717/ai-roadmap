# Backpropagation

**Course:** [Deep Learning](../README.md) · **Hands-on:** [notebook.ipynb](notebook.ipynb) · **Practice:** [exercises](exercises/problems.md), [assignment](assignment.md)

A small network already has hundreds of weights and a large one has billions, and training needs the slope of the cost with respect to each of them, at every step. Backpropagation gets all those slopes for about the price of a few forward passes. It is the chain rule applied in a careful order, and you can carry it out by hand.

## Learning goals

By the end of this topic you can:

- get every gradient on a computational graph by multiplying local slopes backwards, adding where a value is used twice;
- run the backward pass of a two-layer network by hand, and write it in NumPy for a batch with the right shape for every gradient;
- show why sigmoid or softmax with cross-entropy sends back prediction minus target;
- test a hand-written gradient with central differences and read the relative error;
- explain why reverse mode suits training, what it costs in memory, and why gradients vanish or explode;
- use PyTorch autograd without the usual mistakes with accumulation, `detach`, `no_grad` and in-place changes.

## Prerequisites

- [Neural Network Basics](../neural-network-basics/README.md): layers, activation functions, the forward pass and the losses. In short, a layer computes $`z = Wa + b`$ and then $`a = g(z)`$, and the loss scores the last layer's output.
- The chain rule in [one variable](../../math/calculus-and-optimization/derivatives-and-taylor-series/README.md#4-the-chain-rule) and in [several variables](../../math/calculus-and-optimization/multivariable-calculus/README.md#2-the-chain-rule), and [matrix multiplication](../../math/linear-algebra/vectors-and-matrices/README.md#4-multiplying-two-matrices).
- [Gradient descent](../../math/calculus-and-optimization/gradient-descent-and-its-variants/README.md#1-gradient-descent-walk-downhill), and [log loss](../../machine-learning/logistic-regression-and-naive-bayes/README.md#3-log-loss-and-gradient-descent) with [softmax](../../machine-learning/logistic-regression-and-naive-bayes/README.md#6-more-than-two-classes-softmax) from logistic regression.
- Python 3.10 or newer with NumPy and PyTorch.

## Outline

The idea: [why nudging is too slow](#1-why-nudging-every-weight-is-too-slow), [graphs and rules](#2-the-computational-graph-multiply-backwards). By hand and in code: [two layers](#3-a-two-layer-network-by-hand), [batches and output layers](#4-a-whole-batch-at-once), [NumPy](#5-the-backward-pass-in-numpy), [gradient checking](#6-gradient-checking), [a tiny autograd engine](#7-a-tiny-autograd-engine). Behaviour: [cost](#8-reverse-mode-forward-mode-and-memory), [vanishing and exploding gradients](#9-vanishing-and-exploding-gradients), [PyTorch autograd](#10-pytorch-autograd-in-practice). Then a [mini-project](#mini-project-is-the-dough-ready).

> [!NOTE]
> **Concept ownership.** This topic teaches backpropagation, gradient checking and autograd. Derivatives, Jacobians, gradient descent, log loss and softmax are recapped and linked (see the [ownership map](../../docs/design-notes.md)).

| Left for later | Where |
|---|---|
| Initialization, optimisers, learning rates, gradient clipping | [Optimization](../optimization/README.md) |
| Dropout, batch and layer normalization | [Regularization](../regularization/README.md) |
| Backward passes for image layers | [Convolutional Networks](../convolutional-networks/README.md) |
| Residual connections | [CNN Architectures](../cnn-architectures-and-transfer-learning/README.md) |

## Key intuition

| Word | Meaning |
|---|---|
| computational graph | a calculation drawn as small steps (**nodes**) joined by the values that flow between them |
| forward pass | computing the values from the inputs to the cost $J$ |
| local slope | how fast one node's output changes with one of its inputs |
| gradient of a value $v$ | $`\partial J / \partial v`$: how fast the cost changes with $v$. Same shape as $v$ |
| backward pass | computing those gradients from the cost back to the inputs |

All data on this page is invented. Run the code blocks in order in one Python session.

### 1. Why nudging every weight is too slow

You can estimate the slope of the cost in one weight $w$ with no calculus: nudge it up by a small $h$, run the network, nudge it down, run again, and compute $`(J(w+h) - J(w-h)) / 2h`$. That is **two forward passes per parameter**, because a single number $J$ cannot tell you which of several nudges did what.

The small network in this lesson has layers of 2, 16, 16 and 3 units: 371 parameters, so 742 forward passes for one gradient. With layers of 100, 1000, 1000 and 10 units there are 1,112,010 parameters and 2,224,020 passes per training step. At one millisecond per pass that is 37 minutes for a single step. Backpropagation needs one forward pass and one backward pass, and the backward pass costs no more than a small multiple of the forward pass.

**Check yourself:** (1) How many forward passes does a central-difference gradient need for 50,000 parameters? (2) Why not nudge all weights at once and run the network twice?

<details><summary>Answers</summary>

(1) 100,000. (2) You get one number, the change in $J$ along that one combined direction. It cannot be split into 50,000 separate slopes.

</details>

### 2. The computational graph: multiply backwards

Take $`L = (ab + c)\,a`$ with $a = 2$, $b = -3$, $c = 10$. Break it into one operation per node: $q = ab = -6$, then $r = q + c = 4$, then $L = ra = 8$.

```mermaid
graph LR
  a["a = 2"] --> q["q = a b = -6"]
  b["b = -3"] --> q
  q --> r["r = q + c = 4"]
  c["c = 10"] --> r
  r --> L["L = r a = 8"]
  a --> L
```

Now walk from $L$ back to the inputs. Each arrow has a local slope, and the chain rule multiplies them: **gradient of an input = gradient of the output times the local slope**.

| Step | Calculation | Gradient |
|---|---|---|
| start | $L$ changes one for one with itself | 1 |
| $r$ | $1 \times a$ | 2 |
| $a$, direct arrow to $L$ | $1 \times r$ | 4 |
| $q$ and $c$ | the sum has local slope 1 to each: $2 \times 1$ | 2 each |
| $a$, through $q$ | $2 \times b$ | -6 |
| $b$ | $2 \times a$ | 4 |

The value $a$ is used twice, so two gradients arrive at it and they **add**: $4 + (-6) = -2$. This is the sum over paths of the [tree diagram](../../math/calculus-and-optimization/multivariable-calculus/README.md#2-the-chain-rule), and a nudge agrees: at $a = 2.001$, $L = 7.997997$. The gradient of $r$ was computed once and reused for $q$, $c$, $a$ and $b$, which is where the speed comes from.

Each node only has to turn the gradient arriving at its output, $G$ below, into gradients for its inputs. A network is built from very few kinds of node.

| Node | Forward | What goes back |
|---|---|---|
| add | $z = a + b$ | $a$ gets $G$, $b$ gets $G$ |
| sum | $`s = \sum_i a_i`$ | every $a_i$ gets $G$ |
| multiply | $z = ab$ | $a$ gets $Gb$, $b$ gets $Ga$ |
| activation | $a = g(z)$, element by element | $z$ gets $`G \odot g'(z)`$ |
| max | $`z = \max(a, b)`$ | the larger input gets $G$, the other gets 0 |
| copy | one value used several times | the gradients from all uses are added |
| matrix product | $Z = AW^\top + b$ | $A$, $W$ and $b$ each get one: [section 4](#4-a-whole-batch-at-once) |

The sign $`\odot`$ means element-by-element multiplication. For ReLU, $g'(z)$ is 1 where $z > 0$ and 0 where $z < 0$. At exactly 0 there is no slope, and PyTorch uses 0.

**Check yourself:** (1) For $y = x \cdot x$ treat the two inputs as separate arrows. What arrives at $x = 5$? (2) $a = \mathrm{ReLU}(z)$ with $z = (-1, 4)$ and $G = (10, 10)$. What does $z$ get?

<details><summary>Answers</summary>

(1) Each arrow brings the other input, 5, and they add to 10, which is $2x$. (2) $(0, 10)$.

</details>

### 3. A two-layer network by hand

Two inputs, three ReLU units, one sigmoid output, and cross-entropy loss. A superscript in brackets is the layer number. For one example as a column vector, $`z^{(1)} = W^{(1)} x + b^{(1)}`$, $`a^{(1)} = \mathrm{ReLU}(z^{(1)})`$, $`z^{(2)} = W^{(2)} a^{(1)} + b^{(2)}`$ and $`\hat y = \sigma(z^{(2)})`$.

```math
x = \begin{pmatrix} 2 \\ 1 \end{pmatrix}, \quad W^{(1)} = \begin{pmatrix} 1 & -1 \\ 0.5 & 1 \\ -1 & 0 \end{pmatrix}, \quad b^{(1)} = \begin{pmatrix} 0 \\ 0 \\ 1 \end{pmatrix}, \quad W^{(2)} = \begin{pmatrix} 2 & -1 & 3 \end{pmatrix}, \quad b^{(2)} = 0, \quad y = 1.
```

**Forward.** $`z^{(1)} = (1, 2, -1)`$, so $`a^{(1)} = (1, 2, 0)`$. Then $`z^{(2)} = 2 \cdot 1 - 1 \cdot 2 + 3 \cdot 0 = 0`$, $`\hat y = \sigma(0) = 0.5`$ and $`L = -\ln 0.5 = 0.6931`$.

**Backward**, from the loss to the inputs:

| Gradient | Rule | Value | Shape |
|---|---|---|---|
| $`\partial L/\partial z^{(2)}`$ | $`\hat y - y`$ ([section 4](#4-a-whole-batch-at-once)) | $-0.5$ | 1 |
| $`\partial L/\partial W^{(2)}`$ | that times $`(a^{(1)})^\top`$ | $(-0.5, -1, 0)$ | 1 by 3 |
| $`\partial L/\partial b^{(2)}`$ | times 1 | $-0.5$ | 1 |
| $`\partial L/\partial a^{(1)}`$ | $`(W^{(2)})^\top`$ times $-0.5$ | $(-1, 0.5, -1.5)$ | 3 |
| $`\partial L/\partial z^{(1)}`$ | keep where $`z^{(1)} > 0`$ | $(-1, 0.5, 0)$ | 3 |
| $`\partial L/\partial b^{(1)}`$ | times 1 | $(-1, 0.5, 0)$ | 3 |

The last one, $`\partial L/\partial W^{(1)}`$, is the column $`\partial L/\partial z^{(1)}`$ times the row $`x^\top`$. Its three rows are $(-2, -1)$, $(1, 0.5)$ and $(0, 0)$.

The third unit was off ($`z^{(1)} < 0`$), so nothing flows to its weights for this example. One gradient step with learning rate $`\eta = 0.1`$ subtracts a tenth of every gradient. Running the forward pass again gives $`z^{(2)} = 1.8`$, $`\hat y = 0.858`$ and a loss of 0.153, down from 0.693.

**Check yourself:** (1) With $y = 0$ instead, what is $`\partial L/\partial z^{(2)}`$? (2) The third entry of $`\partial L/\partial W^{(2)}`$ is 0. Why?

<details><summary>Answers</summary>

(1) $+0.5$, so every gradient above flips its sign. (2) It is multiplied by the third activation, which is 0.

</details>

### 4. A whole batch at once

Put $n$ examples in the rows of $A$, so that $Z = AW^\top + b$. With $m$ inputs and $k$ outputs, $A$ is $n$ by $m$, $W$ is $k$ by $m$, $b$ has $k$ entries and $Z$ is $n$ by $k$. (Books that store $W$ the other way round write $Z = AW + b$, and the transposes move. This page follows `nn.Linear`.) Let $`G = \partial J/\partial Z`$, also $n$ by $k$. The three gradients are

```math
\frac{\partial J}{\partial W} = G^\top A, \qquad \frac{\partial J}{\partial b_k} = \sum_{i=1}^{n} G_{ik}, \qquad \frac{\partial J}{\partial A} = G\,W.
```

The derivation starts from one entry, $`Z_{ik} = \sum_j A_{ij} W_{kj} + b_k`$. The weight $`W_{kj}`$ appears in $`Z_{ik}`$ for **every** example $i$, with local slope $`A_{ij}`$. Adding over all those uses gives $`\partial J / \partial W_{kj} = \sum_i G_{ik} A_{ij}`$, which is entry $(k, j)$ of $`G^\top A`$. The bias is the same with slope 1, hence the column sums. For $`A_{ij}`$ the uses are the $k$ outputs of example $i$: $`\sum_k G_{ik} W_{kj} = (GW)_{ij}`$. An activation $`A = g(Z)`$ stays element by element, $`\partial J/\partial Z = \partial J/\partial A \odot g'(Z)`$.

Then check every shape. $`G^\top A`$ is $k$ by $m$ like $W$, the sums give $k$ numbers like $b$, and $GW$ is $n$ by $m$ like $A$. A wrong formula often fails to fit, but not always: with equal sizes a missing transpose runs silently, which is why we also [check numerically](#6-gradient-checking). Since $J$ is the mean loss over the batch, the factor $1/n$ enters once, in the first $G$ at the output. Do not divide again further back.

That leaves the first $G$. At the output of both kinds of classifier it is prediction minus target. For a **sigmoid** with cross-entropy, [logistic regression](../../machine-learning/logistic-regression-and-naive-bayes/README.md#3-log-loss-and-gradient-descent) derived it: the factor $`\hat y (1 - \hat y)`$ cancels and $`\partial L / \partial z = \hat y - y`$.

The same topic states the [softmax](../../machine-learning/logistic-regression-and-naive-bayes/README.md#6-more-than-two-classes-softmax) result without deriving it. With $K$ logits, $`p_k = e^{z_k} / \sum_j e^{z_j}`$, and the loss for true class $y$ is $`L = -\ln p_y = -z_y + \ln \sum_{j} e^{z_j}`$. Differentiate in one logit $`z_k`$. The first term gives $-1$ if $k = y$ and 0 otherwise. The second gives $`e^{z_k} / \sum_j e^{z_j}`$, which is $`p_k`$. So with $t$ the one-hot target (1 at the true class, 0 elsewhere),

```math
\frac{\partial L}{\partial z} = p - t.
```

For $z = (1, 3, 0)$ and true class 0, $p = (0.114, 0.844, 0.042)$ and the gradient is $(-0.886, 0.844, 0.042)$: push the true logit up and the others down. It sums to zero. For a batch mean, $G = (P - T)/n$.

**Check yourself:** (1) With $n = 32$, $m = 100$, $k = 10$, what are the shapes of $G$, $`\partial J/\partial W`$ and $`\partial J/\partial A`$? (2) The network is certain and right, $p = t$. What gradient flows back?

<details><summary>Answers</summary>

(1) 32 by 10, 10 by 100, 32 by 100. (2) Zero.

</details>

### 5. The backward pass in NumPy

This is the full backward pass for any number of ReLU layers with a softmax output. The data is a second invented set about proofing bread, with a different rule from the one in [Neural Network Basics](../neural-network-basics/README.md#8-the-first-training-loop): a bakery notes proofing time in hours and kitchen temperature, and labels each dough underproofed (0), ready (1) or overproofed (2). The two inputs are standardized with the training mean and standard deviation.

```python
import numpy as np

def make_loaves(n, seed):
    rng = np.random.default_rng(seed)
    hours = rng.uniform(1, 12, n)                  # proofing time
    temp = rng.uniform(18, 30, n)                  # kitchen temperature, degrees C
    rise = hours * 2 ** ((temp - 24) / 8) * np.exp(rng.normal(0, 0.1, n))
    return np.column_stack([hours, temp]), np.digitize(rise, [4.0, 8.0])

X, y = make_loaves(600, seed=0)
mu, sd = X[:450].mean(axis=0), X[:450].std(axis=0)             # training statistics
X_train, y_train = (X[:450] - mu) / sd, y[:450]
X_val, y_val = (X[450:] - mu) / sd, y[450:]

def init_params(sizes, seed):
    rng = np.random.default_rng(seed)
    return [(rng.normal(0, np.sqrt(2 / m), (k, m)), np.zeros(k)) for m, k in zip(sizes, sizes[1:])]

def forward(params, A):
    cache = []
    for layer, (W, b) in enumerate(params):
        Z = A @ W.T + b
        cache.append((A, Z))                       # kept for the backward pass
        A = np.maximum(Z, 0) if layer < len(params) - 1 else Z
    return A, cache                                # the final A holds the logits

def loss_and_grads(params, X, y):
    logits, cache = forward(params, X)
    n, rows = len(y), np.arange(len(y))
    shifted = logits - logits.max(axis=1, keepdims=True)               # avoids overflow
    log_p = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    J = -log_p[rows, y].mean()
    G = np.exp(log_p)                              # probabilities ...
    G[rows, y] -= 1                                # ... minus one-hot targets
    G /= n                                         # because J is a mean
    grads = []
    for layer in reversed(range(len(params))):
        A, _ = cache[layer]
        grads.append((G.T @ A, G.sum(axis=0)))     # gradients of W and b
        if layer > 0:
            G_A = G @ params[layer][0]             # gradient of this layer's input
            G = G_A * (cache[layer - 1][1] > 0)    # through the ReLU before it
    return J, grads[::-1]
```

Does it agree with PyTorch? `nn.Linear` stores $W$ with shape (outputs, inputs), as we do, so the same arrays can go straight in. We use 64-bit floats on both sides.

```python
import torch
import torch.nn.functional as F

params = init_params([2, 16, 16, 3], seed=0)
J, grads = loss_and_grads(params, X_train, y_train)

tensors = [torch.tensor(p, requires_grad=True) for pair in params for p in pair]
A = torch.tensor(X_train)
for i in range(0, len(tensors), 2):
    A = F.linear(A, tensors[i], tensors[i + 1])
    if i < len(tensors) - 2:
        A = torch.relu(A)
loss = F.cross_entropy(A, torch.tensor(y_train))       # takes logits
loss.backward()

ours = [g for pair in grads for g in pair]
gap = max(np.abs(g - t.grad.numpy()).max() for g, t in zip(ours, tensors))
print(f"cost {J:.6f} {loss.item():.6f}   largest gradient difference below 1e-12: {gap < 1e-12}")
```

```text
cost 1.461033 1.461033   largest gradient difference below 1e-12: True
```

**Check yourself:** (1) Why does `forward` store `A` and `Z` for every layer? (2) Which line would change if the hidden activation were $\tanh$?

<details><summary>Answers</summary>

(1) $`G^\top A`$ needs the layer's input, and the activation's slope needs $Z$. (2) Two: the activation in `forward`, and `G = G_A * (...)`, which becomes `G_A * (1 - np.tanh(Z_previous) ** 2)`.

</details>

### 6. Gradient checking

A wrong backward pass rarely crashes. The network just trains badly, and the cause is easy to miss. **Gradient checking** compares your gradient $g$ with central differences $\tilde g$, using the relative error $`\lVert g - \tilde g \rVert / (\lVert g \rVert + \lVert \tilde g \rVert)`$ (recall the [first version](../../math/calculus-and-optimization/gradient-descent-and-its-variants/README.md#gradient-checking)). The step size $h$ matters.

```python
def numerical_grad(f, array, h=1e-5):
    g = np.zeros_like(array)
    for idx in np.ndindex(array.shape):
        old = array[idx]
        array[idx] = old + h
        up = f()
        array[idx] = old - h
        down = f()
        array[idx] = old                           # put the weight back
        g[idx] = (up - down) / (2 * h)
    return g

def rel_error(a, b):
    return np.linalg.norm(a - b) / (np.linalg.norm(a) + np.linalg.norm(b))

cost = lambda: loss_and_grads(params, X_train, y_train)[0]
W_first = params[0][0]
for h in [1e-2, 1e-5, 1e-7, 1e-11]:
    print(f"h = {h:.0e}   relative error {rel_error(grads[0][0], numerical_grad(cost, W_first, h)):.0e}")
print(f"a gradient that is n times too big: {rel_error(len(y_train) * grads[0][0], grads[0][0]):.3f}")
```

```text
h = 1e-02   relative error 2e-03
h = 1e-05   relative error 8e-11
h = 1e-07   relative error 6e-09
h = 1e-11   relative error 7e-05
a gradient that is n times too big: 0.996
```

![Log-log plot of relative error against step size. Each of three curves falls to a lowest point and rises again. In 64-bit, the smooth network bottoms out near 1e-5 and the ReLU network drops steeply between 1e-4 and 1e-5. In 32-bit the best step is near 1e-2, with an error of only about 4e-5.](assets/gradcheck-step-size.png)

*A step that is too large misreads the curve, and a step that is too small drowns in rounding.*

Use $h$ between $`10^{-6}`$ and $`10^{-5}`$ with 64-bit floats. Below about $`10^{-7}`$ the gradient is almost certainly right, and above $`10^{-3}`$ suspect a bug. Do not check in 32-bit floats.

A ReLU has a corner at 0, often called a **kink**. If some $z$ lies within reach of the nudge, the two evaluations sit on different sides of the corner and a correct gradient looks wrong. At $`z = 10^{-7}`$ with $`h = 10^{-5}`$ the central difference of ReLU is 0.505, while the true slope is 1. With many examples and units, a large $h$ crosses many corners, which is why the ReLU curve improves so sharply at small $h$. If a check fails slightly, try a smaller $h$ or a different random point.

**Check yourself:** (1) Your relative error is $`10^{-3}`$ with ReLU and $h = 10^{-3}$. Bug? (2) Why use central rather than one-sided differences?

<details><summary>Answers</summary>

(1) Not necessarily. Repeat with $h = 10^{-5}$: a kink or curvature error shrinks, a bug stays. (2) Their error shrinks like $h^2$ instead of $h$ for smooth functions.

</details>

### 7. A tiny autograd engine

The rules are mechanical enough to automate. In this engine every result remembers its inputs and the local slope to each. `backward` sorts the graph so that every node comes after its inputs (a **topological order**), then walks it in reverse, so a node's gradient is complete before it is passed on. Real libraries do the same with an array at each node.

```python
import math

class Num:
    def __init__(self, value, links=()):
        self.value, self.links = value, links          # links: (input node, local slope)
        self.grad = 0.0

    def __add__(self, other):
        other = wrap(other)
        return Num(self.value + other.value, ((self, 1.0), (other, 1.0)))

    def __mul__(self, other):
        other = wrap(other)
        return Num(self.value * other.value, ((self, other.value), (other, self.value)))

    __radd__, __rmul__ = __add__, __mul__

def wrap(x):
    return x if isinstance(x, Num) else Num(x)         # plain numbers become leaf nodes

def relu(x):
    return Num(max(x.value, 0.0), ((x, float(x.value > 0)),))

def exp(x):
    e = math.exp(x.value)
    return Num(e, ((x, e),))

def log(x):
    return Num(math.log(x.value), ((x, 1 / x.value),))

def topological_order(result):
    order, seen, stack = [], set(), [(result, False)]
    while stack:                                       # a loop, so deep graphs are fine
        node, inputs_done = stack.pop()
        if inputs_done:
            order.append(node)
        elif node not in seen:
            seen.add(node)
            stack.append((node, True))                 # come back after the inputs
            stack.extend((source, False) for source, _ in node.links)
    return order

def backward(result):
    order = topological_order(result)
    for node in order:
        node.grad = 0.0
    result.grad = 1.0
    for node in reversed(order):
        for source, slope in node.links:
            source.grad += node.grad * slope           # "+=" handles reused values
```

There is no sigmoid node, but $-\ln \sigma(z) = \ln(1 + e^{-z})$ can be built from the pieces. Run on the graph of section 2 and the network of section 3, the engine reproduces every number worked out by hand:

```python
a, b, c = Num(2.0), Num(-3.0), Num(10.0)
backward((a * b + c) * a)
print(a.grad, b.grad, c.grad)

W1 = [[Num(1.0), Num(-1.0)], [Num(0.5), Num(1.0)], [Num(-1.0), Num(0.0)]]
b1, W2, b2 = [Num(0.0), Num(0.0), Num(1.0)], [Num(2.0), Num(-1.0), Num(3.0)], Num(0.0)
hidden = [relu(2 * w[0] + 1 * w[1] + bias) for w, bias in zip(W1, b1)]
z2 = sum((w * h for w, h in zip(W2, hidden)), b2)
loss = log(1 + exp(z2 * -1))                               # cross-entropy for y = 1
backward(loss)
print(round(loss.value, 4), [w.grad for w in W2], [[w.grad for w in row] for row in W1])
```

```text
-2.0 4.0 2.0
0.6931 [-0.5, -1.0, 0.0] [[-2.0, -1.0], [1.0, 0.5], [0.0, 0.0]]
```

**Check yourself:** (1) What goes wrong with `source.grad = ...` in place of `+=`? (2) Why must a node wait for all its users before passing its gradient back?

<details><summary>Answers</summary>

(1) A value used twice keeps only the last contribution. In section 2, $a$ would get one of 4 and $-6$. (2) Otherwise it sends back a partial sum.

</details>

### 8. Reverse mode, forward mode and memory

The chain rule is a [product of Jacobians](../../math/calculus-and-optimization/multivariable-calculus/README.md#4-the-jacobian), and you choose which end to start from. **Forward mode** follows one input's effect toward the output, as the [dual numbers](../../math/calculus-and-optimization/derivatives-and-taylor-series/README.md#three-ways-to-get-a-derivative) do: one pass per input. **Reverse mode** starts at one output and works back: one pass per output. Training has one output, $J$, and a huge number of inputs, so reverse mode wins. Picture a 1 by 1000 row times two 1000 by 1000 matrices. From the left, each step is a row times a matrix, 2 million multiplications in all. Multiplying the two big matrices first takes a billion. Backpropagation takes the cheap order.

The price is **memory**. The backward pass needs the layer inputs and activation slopes from the forward pass, so they stay in memory until then. Their size grows with the batch size and with depth: a batch of 256 through 10 layers of 500 units keeps about 5.6 MB of activations in 32-bit floats (11 arrays of 256 by 500), and 20 layers keep about 10.8 MB. Evaluating a model needs none of this, so switch the recording off with `torch.no_grad()`. To save memory during training, **gradient checkpointing** stores only some activations and recomputes the others.

**Check yourself:** (1) A function maps 3 inputs to 10,000 outputs. Which mode gets the full Jacobian cheaper? (2) You double the batch size. What happens to the stored activations?

<details><summary>Answers</summary>

(1) Forward mode: 3 passes instead of 10,000. (2) They double. The parameters stay the same size.

</details>

### 9. Vanishing and exploding gradients

Going back through a layer multiplies the gradient by the weights and the activation slopes. Over many layers these factors compound. If they are mostly below 1 the gradient **vanishes** before it reaches the early layers, and if mostly above 1 it **explodes**. To measure this, take 20 hidden layers of 64 units and compute the root mean square (RMS) of each layer's weight gradient before any training.

```python
from torch import nn

def layer_gradients(activation, scale=1.0, sizes=(2, *[64] * 20, 3)):
    torch.manual_seed(0)                               # same random draws every time
    layers = [nn.Linear(m, k, dtype=torch.float64) for m, k in zip(sizes, sizes[1:])]
    A = torch.tensor(X_train)
    for layer in layers:
        nn.init.normal_(layer.weight, std=scale * (2 / layer.in_features) ** 0.5)
        nn.init.zeros_(layer.bias)
        A = layer(A) if layer is layers[-1] else activation(layer(A))
    F.cross_entropy(A, torch.tensor(y_train)).backward()
    return [layer.weight.grad.pow(2).mean().sqrt().item() for layer in layers]

for name, activation, scale in [("sigmoid", torch.sigmoid, 1.0), ("ReLU", torch.relu, 1.0),
                                ("ReLU, weights x1.5", torch.relu, 1.5)]:
    g = layer_gradients(activation, scale)
    print(f"{name:<19} layer 1 {g[0]:.0e}   layer 10 {g[9]:.0e}   layer 20 {g[19]:.0e}")
```

```text
sigmoid             layer 1 4e-12   layer 10 1e-07   layer 20 7e-03
ReLU                layer 1 2e-02   layer 10 2e-02   layer 20 4e-02
ReLU, weights x1.5  layer 1 9e+01   layer 10 1e+02   layer 20 3e+02
```

![Gradient size per layer on a log scale. The sigmoid curve climbs steadily from below 1e-11 at the first layer to about 1e-1 at the last. The three ReLU curves are roughly flat: near 1e-2, near 1e2 with larger starting weights, and near 1e-8 with smaller ones.](assets/gradient-sizes-by-layer.png)

*With sigmoid the early layers learn far more slowly than the late ones. With ReLU the starting scale moves all layers together.*

The sigmoid's slope is at most $`\frac14`$, and here layer 20 gets a gradient hundreds of millions of times larger than layer 2. ReLU has slope 1 where a unit is on, so layers stay comparable, but badly scaled weights still make every gradient enormous or tiny. The exact values change with the seed, while the pattern stays. Remedies, covered in later topics, include ReLU-like activations, careful [initialization](../optimization/README.md#2-initialization-keep-the-signal-alive), [gradient clipping](../optimization/README.md#6-clipping-accumulation-and-mixed-precision) against explosions, [normalization layers](../regularization/README.md), and [residual connections](../cnn-architectures-and-transfer-learning/README.md).

**Check yourself:** (1) If each of 10 layers multiplies the gradient by 0.25, what is left? (2) Does a larger learning rate cure vanishing gradients?

<details><summary>Answers</summary>

(1) $`0.25^{10}`$, about $`10^{-6}`$. (2) No. One rate that moves the early layers is far too large for the late ones.

</details>

### 10. PyTorch autograd in practice

Set `requires_grad=True` on the tensors you want gradients for (`nn.Module` parameters have it already). Each operation on them records a `grad_fn`, so the graph is **built anew on every forward pass**, and an `if` or a loop in your Python code simply changes it. After `backward()`, the gradients sit in `.grad` of the **leaf** tensors, the ones you created yourself. Intermediate gradients are dropped unless you ask with `retain_grad()` or a hook.

```python
x = torch.tensor([1.0, 2.0])
w = torch.tensor([0.5, -1.0], requires_grad=True)
h = w * x
h.retain_grad()                                      # keep this intermediate gradient
loss = (h ** 2).sum()
loss.backward()
print(w.grad.tolist(), h.grad.tolist())

(w * x).sum().backward()                             # .grad ADDS UP across calls
print(w.grad.tolist())
w.grad = None                                        # reset

print((w * 3).detach().requires_grad)                # detach: same numbers, cut from the graph
with torch.no_grad():                                # record nothing inside
    print((w * 3).requires_grad)

out = w.exp()
out += 1                                             # in place: overwrites what exp saved
try:
    out.sum().backward()
except RuntimeError as err:
    print(str(err).split(":")[0])

total = (w * w).sum()
total.backward()                                     # this frees the saved values
try:
    total.backward()
except RuntimeError as err:
    print(str(err).split(" (")[0])

for reset in (True, False):                          # training, with and without zero_grad
    torch.manual_seed(0)
    model = nn.Linear(2, 3, dtype=torch.float64)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    for step in range(301):
        if reset:
            optimizer.zero_grad()
        loss = F.cross_entropy(model(torch.tensor(X_train)), torch.tensor(y_train))
        loss.backward()
        optimizer.step()
        if step in (10, 300):
            print(f"zero_grad={reset!s:<5}  step {step:>3}  loss {loss.item():.3f}")
```

```text
[1.0, -8.0] [1.0, -4.0]
[2.0, -6.0]
False
False
one of the variables needed for gradient computation has been modified by an inplace operation
Trying to backward through the graph a second time
zero_grad=True   step  10  loss 0.627
zero_grad=True   step 300  loss 0.249
zero_grad=False  step  10  loss 0.340
zero_grad=False  step 300  loss 0.854
```

The last error usually means that a tensor from an earlier step, such as a running total of losses, is still attached to its old graph. Use `.item()` or `.detach()` there. Pass `retain_graph=True` only when you really need two backward passes through one graph. Accumulation is why every training loop calls `zero_grad()`. The end of the block trains a linear classifier twice. Without the reset each step uses the sum of all gradients so far, which can look faster at first and then overshoots.

**Check yourself:** (1) Why do optimiser updates happen under `no_grad`? (2) When is accumulating gradients useful?

<details><summary>Answers</summary>

(1) The update is not part of the model's computation, and changing a leaf in place while recording raises an error. (2) To build a large batch from several small ones that fit in memory: call `backward()` on each, with the losses scaled to give the right mean, then step once.

</details>

## Mini-project: is the dough ready?

Train the 2, 16, 16, 3 network with nothing but your own backward pass and plain gradient descent on the whole training set. The baseline always predicts the most common training class.

```python
params = init_params([2, 16, 16, 3], seed=0)
for step in range(501):
    J, grads = loss_and_grads(params, X_train, y_train)
    if step in (0, 100, 500):
        accuracy = (forward(params, X_val)[0].argmax(axis=1) == y_val).mean()
        print(f"step {step:>3}   training cost {J:.3f}   validation accuracy {accuracy:.3f}")
    params = [(W - 0.5 * dW, b - 0.5 * db) for (W, b), (dW, db) in zip(params, grads)]
print("baseline accuracy", round(float((y_val == np.bincount(y_train).argmax()).mean()), 3))
```

```text
step   0   training cost 1.461   validation accuracy 0.400
step 100   training cost 0.184   validation accuracy 0.927
step 500   training cost 0.176   validation accuracy 0.920
baseline accuracy 0.327
```

![Three shaded decision regions over proofing hours and temperature, separated by two bent boundaries that run from upper left to lower right, with the validation points of the three classes on top.](assets/proofing-regions.png)

*Warm kitchens need fewer hours, and both learned boundaries tilt to match.*

Accuracy cannot reach 1 here, because the labels were generated with noise: the noise-free rule behind the data gets 0.94 on these validation rows.

## Common mistakes

- **Overwriting instead of adding** where a value is used more than once.
- **A missing transpose** that happens to fit because two sizes are equal.
- **Dividing by $n$ twice**, or never.
- **Passing probabilities to `F.cross_entropy`.** It takes logits and applies the softmax itself.
- **Gradient checking in 32-bit floats**, or with a huge or tiny $h$.
- **Forgetting `zero_grad()`**, or keeping the loss tensor around when you only wanted its number.

## Why this matters for AI/ML

Every network in this course is trained this way. Convolution and attention are more nodes in the same graph, each with a forward rule and a backward rule. Knowing the backward pass also lets you debug: a loss that will not fall, layers that do not move and memory that runs out during training all have causes you can name and measure.

## Summary

Backpropagation computes all gradients in one backward sweep: each node multiplies the arriving gradient by its local slope, and gradients from several uses add. A linear layer sends back $`G^\top A`$, the column sums of $G$, and $GW$. Softmax or sigmoid with cross-entropy starts the sweep with prediction minus target. Central differences test the result. Reverse mode is cheap in time for one cost and many parameters, pays for it in memory, and multiplies many factors, so gradients can vanish or explode.

## Further reading

Books, the original paper and documentation pages are in [resources.md](resources.md). A one-page reading of the 1986 paper is in [paper.md](paper.md).

## Practice

- [Notebook](notebook.ipynb): the same ideas on a new, invented regression problem about sagging shelves.

  | Lesson section | Notebook section |
  |---|---|
  | 1 to 3. Graphs and backward by hand | 1. Cost of nudging, 2. A graph by hand |
  | 4 and 5. Batches and NumPy | 3. A network with squared error, 4. Compare with PyTorch |
  | 6 and 7. Checking and autograd | 5. Gradient check, 6. A tiny engine |
  | 8 to 10. Cost, depth and PyTorch | 7. Memory, 8. Gradients by layer, 9. Autograd habits |

- [Exercises](exercises/problems.md) (with [solutions](exercises/solutions.md)): ten problems, easy to harder.
- [Assignment](assignment.md): write new operations with their backward passes and get them past a checker.

---

[← Previous: Neural Network Basics](../neural-network-basics/README.md) | [Next: Optimization →](../optimization/README.md)
