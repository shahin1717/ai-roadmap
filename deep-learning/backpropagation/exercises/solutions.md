# Solutions: Backpropagation

Worked answers to the [problems](problems.md). Back to the [topic](../README.md). Other correct solutions exist.

## 1. A graph by hand

Name the nodes $m = \max(a, b) = 4$ and $s = a + c = 2$, so $L = ms = 8$. The product node sends $`\partial L/\partial m = s = 2`$ and $`\partial L/\partial s = m = 4`$. The max passes 2 to its winner, $a$, and 0 to $b$. The sum passes 4 to both $a$ and $c$. So

```math
\frac{\partial L}{\partial a} = 2 + 4 = 6, \qquad \frac{\partial L}{\partial b} = 0, \qquad \frac{\partial L}{\partial c} = 4.
```

$b$ gets nothing because a small change in $b$ does not change the maximum. With $b = 5$ the max picks $b$: $m = 5$ and $L = 10$. The product sends 2 to $m$ and 5 to $s$, so $a$ gets 5, $b$ gets 2 and $c$ gets 5.

## 2. Count the passes

The parameters are $(20 \cdot 50 + 50) + (50 \cdot 50 + 50) + (50 \cdot 1 + 1) = 1050 + 2550 + 51 = 3651$. Central differences need $2 \cdot 3651 = 7302$ forward passes. One-sided differences need one base pass plus one per parameter, 3652, and are less accurate. At 2 ms each, 7302 passes take about 14.6 seconds for a single gradient.

## 3. One neuron, two losses

Here $z = 2 \cdot 1 + 1 \cdot (-2) = 0$, so $`\hat y = 0.5`$ and $`\sigma'(0) = 0.25`$.

| Loss | $`\partial L/\partial z`$ | $`\partial L/\partial w = `$ that times $x$ | $`\partial L/\partial b`$ |
|---|---|---|---|
| squared error | $`2(\hat y - y)\,\sigma'(z) = -0.25`$ | $(-0.25, 0.5)$ | $-0.25$ |
| cross-entropy | $`\hat y - y = -0.5`$ | $(-0.5, 1)$ | $-0.5$ |

With weights $(-1, 2)$, $z = -5$ and $`\hat y = 0.0067`$. The squared error gives $`\partial L/\partial z = -0.013`$, and cross-entropy gives $-0.993$. Cross-entropy is the one to use: its gradient is large exactly when the neuron is badly wrong. The squared error carries the factor $`\sigma'(z) = \hat y(1-\hat y)`$, which is nearly zero there, so learning almost stops.

## 4. Softmax by hand

The exponentials are $1, 2, 5$ with sum 8, so $p = (1/8, 1/4, 5/8)$. The loss is $`-\ln(1/8) = \ln 8 = 2.079`$ and the gradient is $p - t = (-7/8, 1/4, 5/8)$.

The second example has $p = (1/3, 1/3, 1/3)$ and $p - t = (1/3, 1/3, -2/3)$. The mean over two examples halves both rows:

```math
G = \begin{pmatrix} -7/16 & 1/8 & 5/16 \\ 1/6 & 1/6 & -1/3 \end{pmatrix}.
```

Each row adds to zero.

## 5. Shapes

$A$ is 64 by 20, $G$ is 64 by 8 and $W$ is 8 by 20.

| Line | Verdict |
|---|---|
| (a) `A.T @ G` | Wrong: it is 20 by 8, the transpose of what you want. NumPy returns it without complaint, and the update `W - eta * dW` then fails on the shapes. |
| (b) `G.T @ A` | Right, 8 by 20. |
| (c) `G.T @ A / 64` | Wrong. $G$ already holds the $1/n$ of the mean, so the gradient is 64 times too small. Nothing fails; training is only slow. |
| (d) `G.sum(axis=1)` | Wrong: it adds over the outputs and gives 64 numbers. You need `axis=0`, 8 numbers. The update of `b` then fails on the shapes. |
| (e) `G @ W` | Right, 64 by 20. |

## 6. Predict, then run

The output is

```text
15.0
17.0
False
```

In the first line $y = w^2$ contributes $2w = 6$. In `y.detach() * w` the value 9 is treated as a constant, so it contributes 9, and the total is 15. Without `detach` the function would be $w^2 + w^3$, with slope 33. The second `backward` adds 2 to the 15 already stored in `.grad`. Inside `no_grad` nothing is recorded.

## 7. Two new nodes

Each node only needs its value and one local slope per input. Run this after the engine code of section 7.

```python
def divide(a, b):
    a, b = wrap(a), wrap(b)
    return Num(a.value / b.value, ((a, 1 / b.value), (b, -a.value / b.value ** 2)))

def tanh(x):
    t = math.tanh(x.value)
    return Num(t, ((x, 1 - t ** 2),))

a, b = Num(1.0), Num(2.0)
f = tanh(divide(a, b))
backward(f)
print(f"f {f.value:.5f}   df/da {a.grad:.5f}   df/db {b.grad:.5f}")

h = 1e-5
num_a = (math.tanh((1 + h) / 2) - math.tanh((1 - h) / 2)) / (2 * h)
num_b = (math.tanh(1 / (2 + h)) - math.tanh(1 / (2 - h))) / (2 * h)
print(f"central differences    {num_a:.5f}           {num_b:.5f}")
```

```text
f 0.46212   df/da 0.39322   df/db -0.19661
central differences    0.39322           -0.19661
```

## 8. Centering a row

Within one row, $`Y_{ik}`$ depends on $`A_{ij}`$ with local slope $1 - 1/p$ if $k = j$ and $-1/p$ otherwise. Add over all the uses of $`A_{ij}`$:

```math
\frac{\partial J}{\partial A_{ij}} = \sum_{k} G_{ik} \left( \delta_{jk} - \frac{1}{p} \right) = G_{ij} - \frac{1}{p} \sum_{k} G_{ik}.
```

Here $`\delta_{jk}`$ is 1 when $j = k$ and 0 otherwise. So the backward pass centers the arriving gradient, row by row.

```python
import numpy as np

def center(A):
    return A - A.mean(axis=1, keepdims=True)

def center_backward(G):
    return G - G.mean(axis=1, keepdims=True)

rng = np.random.default_rng(1)
A, G = rng.normal(size=(3, 4)), rng.normal(size=(3, 4))
numeric, h = np.zeros_like(A), 1e-5
for idx in np.ndindex(A.shape):
    step = np.zeros_like(A)
    step[idx] = h
    numeric[idx] = np.sum(G * (center(A + step) - center(A - step))) / (2 * h)
print("largest difference below 1e-9:", np.abs(numeric - center_backward(G)).max() < 1e-9)
```

```text
largest difference below 1e-9: True
```

The sum `np.sum(G * center(...))` is a stand-in cost whose gradient with respect to the output is exactly $G$. It lets you test any node on its own.

## 9. Three bugs

Run the code from the problem first, then this.

```python
def check(names=("dW1", "db1", "dW2", "db2"), h=1e-6):
    _, grads = loss_and_grads()
    for name, p, g in zip(names, [W1, b1, W2, b2], grads):
        numeric = np.zeros_like(p)
        for idx in np.ndindex(p.shape):
            old = p[idx]
            p[idx] = old + h
            up = loss_and_grads()[0]
            p[idx] = old - h
            down = loss_and_grads()[0]
            p[idx] = old
            numeric[idx] = (up - down) / (2 * h)
        err = np.linalg.norm(g - numeric) / (np.linalg.norm(g) + np.linalg.norm(numeric))
        print(f"{name} {err:.0e}", end="   ")
    print()

check()
```

```text
dW1 5e-01   db1 6e-01   dW2 3e-01   db2 3e-01   
```

Everything is wrong, so start at the output, where the backward pass begins.

1. `dW2` and `db2` depend only on `G`, `A1` and a sum. The error of one third says they are half the true value: $`\lVert g - 2g \rVert / (\lVert g \rVert + \lVert 2g \rVert) = 1/3`$. The derivative of the square was forgotten: `G = 2 * (P - y) / len(X)`.
2. `dW1` is still wrong. The line for `G1` multiplies by `Z1`, the value, where the ReLU **slope** belongs: `G1 = (G @ W2) * (Z1 > 0)`.
3. `db1` is still wrong. It takes a mean although $G$ already contains $1/n$: `db1 = G1.sum(axis=0)`.

After each fix, one more part passes. Redefine the function with all three and run the check again:

```python
def loss_and_grads():
    Z1 = X @ W1.T + b1
    A1 = np.maximum(Z1, 0)
    P = A1 @ W2.T + b2
    J = np.mean(np.sum((P - y) ** 2, axis=1))
    G = 2 * (P - y) / len(X)
    dW2, db2 = G.T @ A1, G.sum(axis=0)
    G1 = (G @ W2) * (Z1 > 0)
    dW1, db1 = G1.T @ X, G1.sum(axis=0)
    return J, [dW1, db1, dW2, db2]

check()
```

```text
dW1 2e-10   db1 1e-10   dW2 2e-10   db2 2e-10   
```

The sizes here are all 5, so none of these mistakes could raise a shape error.

## 10. The same weights twice

This is the **copy** rule: $W$ is used in two places, so its two gradients add. Let $`G = (P - Y)/n`$. The second use gives $`G^\top A`$. Going further back, $`G_A = GW`$ and $`G_Z = G_A \odot [Z > 0]`$, and the first use gives $`G_Z^\top X`$. So

```math
\frac{\partial J}{\partial W} = G^\top A + G_Z^\top X.
```

```python
import numpy as np

rng = np.random.default_rng(2)
X, Y, W = rng.normal(size=(8, 4)), rng.normal(size=(8, 4)), rng.normal(size=(4, 4))

def cost(W):
    P = np.maximum(X @ W.T, 0) @ W.T
    return np.sum((P - Y) ** 2) / (2 * len(X))

Z = X @ W.T
A = np.maximum(Z, 0)
G = (A @ W.T - Y) / len(X)
second_use = G.T @ A
first_use = ((G @ W) * (Z > 0)).T @ X

numeric, h = np.zeros_like(W), 1e-6
for idx in np.ndindex(W.shape):
    step = np.zeros_like(W)
    step[idx] = h
    numeric[idx] = (cost(W + step) - cost(W - step)) / (2 * h)

rel = lambda g: np.linalg.norm(g - numeric) / (np.linalg.norm(g) + np.linalg.norm(numeric))
print(f"both uses: {rel(first_use + second_use):.0e}   second use only: {rel(second_use):.2f}")
```

```text
both uses: 2e-10   second use only: 0.45
```

With only one use the relative error is 0.45, a clear bug. Recurrent networks reuse the same weights at every time step, so their gradients are long sums of this kind.
