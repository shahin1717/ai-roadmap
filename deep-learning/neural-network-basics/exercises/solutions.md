# Solutions: Neural Network Basics

Worked answers to the [problems](problems.md). Back to the [topic](../README.md). Code under one heading runs on its own, and other correct solutions exist. Outputs of trained networks can differ slightly between PyTorch versions and machines.

## 1. One neuron

$z = 2 \times 1 + (-1) \times 3 + 0.5 = -0.5$.

| Activation | Output |
|---|---|
| sigmoid | $1/(1 + e^{0.5}) = 0.378$ |
| ReLU | 0 |
| tanh | -0.462 |
| leaky ReLU, slope 0.1 | -0.05 |

$z = 0$ needs $2x_1 - x_2 + 0.5 = 0$, for example $x = (0, 0.5)$. Every point on that line works.

## 2. Shapes and counting

1. PyTorch stores a weight matrix as (outputs, inputs): $W^{(1)}$ is $(32, 12)$ with $b^{(1)}$ of length 32, $W^{(2)}$ is $(16, 32)$ with length 16, and $W^{(3)}$ is $(4, 16)$ with length 4.
2. $(12 \times 32 + 32) + (32 \times 16 + 16) + (16 \times 4 + 4) = 416 + 528 + 68 = 1012$.
3. $(50, 32)$, then $(50, 16)$, then $(50, 4)$.
4. No. With widths 64 and 32 the count is $832 + 2080 + 132 = 3044$, about three times as many. The weights between the two hidden layers become four times as many, because both of their sides double.

## 3. Collapse it

```math
W = W^{(2)}W^{(1)} = \begin{pmatrix} 3 & 5 \end{pmatrix}, \qquad b = W^{(2)}b^{(1)} + b^{(2)} = 3 + 1 + 2 = 6.
```

On $(1, 1)$ the two layers give $a^{(1)} = (4, 0)$ and then $3 \times 4 - 0 + 2 = 14$. The single layer gives $3 + 5 + 6 = 14$.

## 4. Slopes

1. At $z = 0$, $\tanh z = 0$ and the slope is 1. At $z = 2$, $\tanh 2 = 0.964$ and the slope is $0.0707$.
2. The sigmoid's slope is largest at $z = 0$, where it is $0.25$. The product of 10 of them is at most $0.25^{10} \approx 9.5 \times 10^{-7}$. Weights also enter the real product, and [backpropagation](../../backpropagation/README.md) takes that up.

## 5. Choose the output

| Task | Outputs | Loss | Target shape and dtype |
|---|---|---|---|
| tent price | 1 | `nn.MSELoss` | (8, 1), float32 |
| late parcel | 1 | `nn.BCEWithLogitsLoss` | (8, 1), float32 |
| bird species | 6 | `nn.CrossEntropyLoss` | (8,), int64 |
| allergens | 5 | `nn.BCEWithLogitsLoss` | (8, 5), float32 |

The bird task picks exactly one class, so the 6 probabilities share a softmax. A dish can contain several allergens or none, so each has its own sigmoid.

## 6. Losses by hand

(a) The powers are $e^1, e^3, e^1$, which add to $25.52$. The probabilities are $(0.107, 0.787, 0.107)$ and the loss is $-\ln 0.787 = 0.240$.

(b) The loss is $`-\ln \sigma(-2) = \ln(1 + e^{2}) = 2.127`$. It is larger because the model leans the wrong way, while in (a) it leans the right way.

```python
import torch
from torch import nn

logits = torch.tensor([[1.0, 3.0, 1.0]])
a = nn.CrossEntropyLoss()(logits, torch.tensor([1]))
b = nn.BCEWithLogitsLoss()(torch.tensor([-2.0]), torch.tensor([1.0]))
print(torch.softmax(logits, dim=1))
print(f"{a.item():.4f} {b.item():.4f}")
```

```text
tensor([[0.1065, 0.7870, 0.1065]])
0.2395 2.1269
```

## 7. Design a network

A ReLU neuron throws away negative numbers, so pass $x_1$ through as two neurons: $\max(0, x_1) - \max(0, -x_1) = x_1$. A third neuron computes $\max(0, x_2 - x_1)$.

```math
\max(x_1, x_2) = \max(0, x_1) - \max(0, -x_1) + \max(0, x_2 - x_1).
```

```python
import numpy as np

W1 = np.array([[1.0, 0.0], [-1.0, 0.0], [-1.0, 1.0]])   # 3 hidden units
W2 = np.array([[1.0, -1.0, 1.0]])                        # 1 output

X = np.random.default_rng(0).uniform(-10, 10, (1000, 2))
out = (np.maximum(X @ W1.T, 0) @ W2.T).ravel()           # all biases are zero
print(np.allclose(out, X.max(axis=1)))
```

```text
True
```

## 8. A safe cross-entropy

Use $`-\ln p_k = \ln \sum_j e^{z_j} - z_k`$ and compute the log of the sum with log-sum-exp. No probability is ever formed, so there is no $\ln 0$.

```python
import numpy as np
import torch


def cross_entropy(logits, labels):
    m = logits.max(axis=1, keepdims=True)
    log_sum = m[:, 0] + np.log(np.exp(logits - m).sum(axis=1))
    return np.mean(log_sum - logits[np.arange(len(labels)), labels])


rng = np.random.default_rng(1)
logits, labels = rng.normal(size=(6, 4)), rng.integers(0, 4, 6)
for scale in [1, 100, 10000]:
    ours = cross_entropy(scale * logits, labels)
    theirs = torch.nn.functional.cross_entropy(torch.from_numpy(scale * logits), torch.from_numpy(labels))
    print(f"scale {scale:5d}: ours {ours:.4f}, PyTorch {theirs.item():.4f}")
```

```text
scale     1: ours 1.3299, PyTorch 1.3299
scale   100: ours 40.1784, PyTorch 40.1784
scale 10000: ours 4017.8397, PyTorch 4017.8397
```

The loss grows with the scale because these random logits are often confidently wrong.

## 9. Four bugs

The four mistakes are:

1. `optimizer.zero_grad()` is missing, so every step uses the sum of all gradients so far.
2. There is no activation between the linear layers, so the network is linear and cannot describe a band.
3. The model ends in `nn.Softmax`, and `nn.CrossEntropyLoss` applies softmax again.
4. `scale` uses the mean and standard deviation of whatever it is given, so the validation rows are scaled with their own statistics. Use the training statistics.

The corrected lines, in the whole script:

```python
import numpy as np
import torch
from torch import nn

rng = np.random.default_rng(21)
wick = rng.uniform(1, 6, 800)                       # wick width in mm
width = rng.uniform(4, 10, 800)                     # candle diameter in cm
miss = wick - 0.55 * width + 0.5 + rng.normal(0, 0.1, 800)    # distance from the ideal wick
y = (np.abs(miss) < 0.9).astype(np.int64)            # 1 burns well, 0 tunnels or smokes
X = np.column_stack([wick, width])
X_train, X_val, y_train, y_val = X[:600], X[600:], y[:600], y[600:]
mean, std = X_train.mean(axis=0), X_train.std(axis=0)      # training rows only


def scale(A):
    return torch.tensor((A - mean) / std, dtype=torch.float32)


torch.manual_seed(0)
model = nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 2))
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
for step in range(300):
    optimizer.zero_grad()
    loss = loss_fn(model(scale(X_train)), torch.from_numpy(y_train))
    loss.backward()
    optimizer.step()

with torch.no_grad():
    accuracy = (model(scale(X_val)).argmax(dim=1).numpy() == y_val).mean()
print(f"final training loss {loss.item():.3f}, validation accuracy {accuracy:.3f}")
print(f"always 'not well': {np.mean(y_val == 0):.3f}")
```

```text
final training loss 0.043, validation accuracy 0.950
always 'not well': 0.695
```

The broken script was no better than always answering "not well", and nothing raised an error. Fixing the mistakes one after another in the order of the list gave:

| Fixed so far | Training loss | Validation accuracy |
|---|---|---|
| nothing | 0.682 | 0.695 |
| 1 | 0.640 | 0.740 |
| 1 and 2 | 0.331 | 0.920 |
| 1 to 3 | 0.043 | 0.935 |
| all four | 0.043 | 0.950 |

With two classes and the double softmax, the loss cannot go below $\ln(1 + e^{-1}) = 0.313$, which explains the third row. The last fix changes only the evaluation.

## 10. How wide?

**1.** Three: a triangle is the closed shape with the fewest straight sides. Each ReLU unit contributes one straight fold line. Two fold lines that cross leave a quarter of the plane where both units are off and the output is constant, and two parallel fold lines only make strips, so two units cannot close a region. Three can.

**2.**

```python
import numpy as np
import torch
from torch import nn

rng = np.random.default_rng(8)
points = rng.uniform(-2, 2, (3000, 2))
inside = (np.hypot(points[:, 0], points[:, 1]) < 1.2).astype(np.float32)

A = torch.tensor(points, dtype=torch.float32)
t = torch.tensor(inside).unsqueeze(1)
loss_fn = nn.BCEWithLogitsLoss()
print(f"share inside: {inside[2000:].mean():.3f}")

for width in [1, 2, 3, 4, 8, 32]:
    accs = []
    for seed in range(10):
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Linear(2, width), nn.ReLU(), nn.Linear(width, 1))
        optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
        for step in range(500):
            optimizer.zero_grad()
            loss_fn(model(A[:2000]), t[:2000]).backward()
            optimizer.step()
        with torch.no_grad():
            accs.append(((model(A[2000:]) > 0).float() == t[2000:]).float().mean().item())
    print(f"width {width:2d}: median {np.median(accs):.3f}, worst {min(accs):.3f}, best {max(accs):.3f}")
```

```text
share inside: 0.286
width  1: median 0.714, worst 0.714, best 0.714
width  2: median 0.714, worst 0.680, best 0.726
width  3: median 0.932, worst 0.673, best 0.961
width  4: median 0.968, worst 0.942, best 0.981
width  8: median 0.986, worst 0.983, best 0.989
width 32: median 0.990, worst 0.987, best 0.992
```

Widths 1 and 2 stay near 0.714, the score of always answering "outside".

**3.** Width 3 is the bare minimum, so every unit has to end up in the right place. In the poor runs on our machine, one of the three units gave 0 for every training point, a [dead unit](../README.md#5-activation-functions), and two units cannot close the region. To check yours, set `first = model[0]` and print `(torch.relu(first(A[:2000])) > 0).float().mean(dim=0)`, the share of points on which each unit is active. The universal approximation theorem says that good weights exist at a large enough width. It does not say that training finds them, and a few spare units make finding them much more likely here.
