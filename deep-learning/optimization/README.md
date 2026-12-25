# Optimization

**Course:** [Deep Learning](../README.md) · **Hands-on:** [notebook.ipynb](notebook.ipynb) · **Practice:** [exercises](exercises/problems.md), [assignment](assignment.md)

A training script can run from start to finish without a single error and still learn nothing. The starting weights may shrink the signal to zero, the learning rate may be a hundred times off, or one missing line may pile old gradients on top of new ones. This topic is about making a neural network train: how to start it, how to feed it, how far to step, and how to find out what is wrong when it does not work.

## Learning goals

By the end of this topic you can:

- derive the variance of a layer's output and use it to pick Xavier or He initialization;
- feed data with `Dataset` and `DataLoader`, and say how batch size changes gradient noise and the learning rate you need;
- choose a learning rate with a range test and drive it with a schedule from `torch.optim.lr_scheduler`;
- say what one step of SGD, Adam and AdamW does in PyTorch, and compare optimizers fairly;
- recognise exploding gradients and use clipping and gradient accumulation;
- debug a training run with a fixed routine of checks, and save a checkpoint you can resume from.

## Prerequisites

- [Gradient descent and its variants](../../math/calculus-and-optimization/gradient-descent-and-its-variants/README.md): learning rate, condition number, mini-batches, momentum, RMSProp and Adam. This page does not derive them again.
- [Neural network basics](../neural-network-basics/README.md) (layers, activations, cross-entropy, a PyTorch training loop) and [backpropagation](../backpropagation/README.md) (how `backward()` gets the gradients).
- [Variance](../../math/probability-and-statistics/expectation-variance-and-covariance/README.md#3-variance-and-standard-deviation), [the Hessian](../../math/calculus-and-optimization/multivariable-calculus/README.md#5-the-hessian-approximations-and-critical-points) and [searching on a log scale](../../machine-learning/regularization-and-hyperparameter-tuning/README.md#7-hyperparameters-and-the-validation-curve).

## Outline

Start: [the loss surface](#1-what-is-different-when-training-a-network), [initialization](#2-initialization-keep-the-signal-alive). Train: [mini-batches](#3-mini-batches-noise-and-batch-size), [learning rate and schedules](#4-learning-rate-and-schedules), [optimizers](#5-optimizers-in-pytorch), [clipping and large batches](#6-clipping-accumulation-and-mixed-precision). Check: [debugging](#7-a-routine-for-debugging-training), then a [mini-project](#mini-project-a-training-run-you-can-trust).

> [!NOTE]
> **Concept ownership.** [Gradient descent and its variants](../../math/calculus-and-optimization/gradient-descent-and-its-variants/README.md) teaches the optimizers. This topic owns what is new for networks: initialization, batching in practice, schedules in PyTorch, clipping and debugging (see the [ownership map](../../docs/design-notes.md)).

| Left for later | Where |
|---|---|
| How gradients are computed, and why they vanish or explode | [Backpropagation](../backpropagation/README.md) |
| Dropout, normalization layers, early stopping, augmentation | [Regularization](../regularization/README.md) |
| Residual connections and very deep networks | [CNN architectures](../cnn-architectures-and-transfer-learning/README.md) |

## Key intuition

| Word | Meaning |
|---|---|
| initialization | the values the weights have before the first update |
| fan-in, fan-out | the number of inputs and of outputs of a layer |
| step, epoch | one update from one batch; one pass over the training set |
| schedule, warm-up | a rule that changes the learning rate during training; a slow start |
| gradient clipping | shrinking a gradient that is too long before using it |

The loss of one example is $L$, the cost $J$ is its average over a batch, $\eta$ is the learning rate and $B$ the batch size. Run the code blocks in order in one Python session. All the data on this page is invented. Your trained numbers may differ a little with another PyTorch version or machine.

### 1. What is different when training a network

The running example is a sorting line at a recycling centre. Twelve sensors measure each item, and the model must send it to one of four bins. Each channel has its own units, so we [standardize](../../machine-learning/feature-engineering-and-scaling/README.md) with the mean and standard deviation of the training rows.

```python
import math
import numpy as np
import torch
from torch import nn


def make_items(n=6000, seed=5):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, 12))                               # what the items are really like
    score = np.tanh(z @ rng.normal(0, 0.7, (12, 16))) @ rng.normal(0, 1, (16, 4))
    score = (score - score.mean(0)) / score.std(0)
    y = (score + rng.gumbel(0, 0.15, score.shape)).argmax(1)       # hidden rule plus noise
    X = z * rng.uniform(0.5, 40, 12) + rng.uniform(-20, 100, 12)   # each channel in its own units
    return X.astype(np.float32), y.astype(np.int64)


X, y = make_items()
mean, std = X[:4000].mean(0), X[:4000].std(0)                      # training rows only
X, y = torch.from_numpy((X - mean) / std), torch.from_numpy(y)
Xtr, Xva, Xte = X[:4000], X[4000:5000], X[5000:]
ytr, yva, yte = y[:4000], y[4000:5000], y[5000:]                  # 4000 rows, 4 balanced bins
```

For linear and logistic regression the cost is **convex**: every minimum is a global one. With hidden layers it is **non-convex**, and several things change.

- Gradient descent has no guarantee to offer. It follows the slope where it stands. It can end in a local minimum, and nothing tells you whether a lower one exists.
- The surface has saddle points and flat regions. At a [saddle point](../../math/calculus-and-optimization/gradient-descent-and-its-variants/README.md#4-when-to-stop-and-what-can-go-wrong) the gradient is zero although the cost still falls in some direction. A common argument is that with many parameters, saddles far outnumber poor local minima, because a minimum must curve upward in every direction at once. Near a saddle or on a plateau the loss curve looks stuck.
- Many minima are equivalent. Swap two hidden units, together with all their incoming and outgoing weights, and the network computes exactly the same function. A layer of 64 units has $64!$ such orderings, about $10^{89}$. Two good runs can end with very different weights.

The goal is also different from pure optimization. We minimise the training cost, but we care about examples the model has never seen. A lower training cost can come with a worse validation cost ([overfitting](../../machine-learning/knn-and-model-evaluation/README.md)), so every comparison on this page is made on validation data.

**Check yourself:** (1) A layer has 3 hidden units. How many orderings give the same function? (2) Two training runs reach the same validation loss with completely different weights. Is one of them broken?

<details><summary>Answers</summary>

(1) $3! = 6$. (2) No. Reordering hidden units already gives different weights for the same function, and there are many other good solutions.
</details>

### 2. Initialization: keep the signal alive

All zeros fails because identical units receive identical updates ([neural network basics](../neural-network-basics/README.md#9-why-the-weights-must-start-different)). So weights start random, and the question is how large. Look at one unit that sums its inputs, $`z = \sum_{i=1}^{n_{in}} w_i a_i`$, where $`n_{in}`$ is the fan-in. Assume the weights are independent, have mean 0 and variance $s^2$, and are independent of the inputs, and that every input has the same average square $E[a^2]$. Then:

1. One term has mean $`E[w_i]\,E[a_i] = 0`$.
2. So its variance is $E[w_i^2 a_i^2] = s^2 E[a^2]$.
3. Different terms are [uncorrelated](../../math/probability-and-statistics/expectation-variance-and-covariance/README.md#6-covariance-and-correlation) (the weights are independent with mean 0), so their variances add:

```math
\mathrm{Var}(z) = n_{in}\, s^2\, E[a^2].
```

The next layer takes $a = g(z)$ as input, so this factor is applied again and again. With 100 inputs and $s = 0.01$, the factor $`n_{in}s^2`$ is $0.01$: the variance drops a hundredfold per layer. With $s = 1$ it grows a hundredfold.

To keep the size steady, look at the activation:

- tanh is close to $g(z) = z$ near zero, so $E[a^2] \approx \mathrm{Var}(z)$ and we need $`n_{in}s^2 = 1`$. The same argument for the gradients going backward asks for $`n_{out}s^2 = 1`$. **Xavier** (or Glorot) initialization takes the compromise $`s^2 = 2/(n_{in}+n_{out})`$.
- ReLU sets the negative half to zero, so for a $z$ spread evenly around zero $E[a^2] = \mathrm{Var}(z)/2$. The missing half is repaid with $`s^2 = 2/n_{in}`$. This is **He** (or Kaiming) initialization. PyTorch can use the fan-out instead (`mode="fan_out"`), which keeps the backward signal steady.

A uniform distribution on $(-c, c)$ has variance $c^2/3$, which turns each variance into a range:

| Rule | Variance of a weight | Uniform range $c$ | Made for |
|---|---|---|---|
| Xavier | $`2/(n_{in}+n_{out})`$ | $`\sqrt{6/(n_{in}+n_{out})}`$ | tanh |
| He | $`2/n_{in}`$ | $`\sqrt{6/n_{in}}`$ | ReLU |
| `nn.Linear` default | $`1/(3n_{in})`$ | $`1/\sqrt{n_{in}}`$ | general fallback |

Now measure it. Send 1000 random inputs through ten layers of width 256 and record the standard deviation of the activations.

```python
def spread_by_layer(init, act, depth=10, width=256):
    torch.manual_seed(0)
    a = torch.randn(1000, width)
    spreads = []
    for _ in range(depth):
        a = act(a @ init(torch.empty(width, width)).T)
        spreads.append(a.std().item())
    return spreads


he = lambda W: nn.init.kaiming_normal_(W, nonlinearity="relu")
default = lambda W: nn.init.kaiming_uniform_(W, a=math.sqrt(5))        # what nn.Linear does
trials = [("ReLU, std 0.01", lambda W: W.normal_(0, 0.01), torch.relu),
          ("ReLU, std 1", lambda W: W.normal_(0, 1.0), torch.relu),
          ("ReLU, He", he, torch.relu), ("ReLU, default", default, torch.relu),
          ("tanh, std 1", lambda W: W.normal_(0, 1.0), torch.tanh),
          ("tanh, Xavier", nn.init.xavier_normal_, torch.tanh)]
for name, init, act in trials:
    s = spread_by_layer(init, act)
    print(f"{name:15s} layer 1: {s[0]:.1e}   layer 5: {s[4]:.1e}   layer 10: {s[9]:.1e}")
```

```text
ReLU, std 0.01  layer 1: 9.4e-02   layer 5: 1.5e-05   layer 10: 2.4e-10
ReLU, std 1     layer 1: 9.4e+00   layer 5: 1.5e+05   layer 10: 2.4e+10
ReLU, He        layer 1: 8.3e-01   layer 5: 8.3e-01   layer 10: 6.9e-01
ReLU, default   layer 1: 3.4e-01   layer 5: 1.1e-02   layer 10: 1.2e-04
tanh, std 1     layer 1: 9.7e-01   layer 5: 9.7e-01   layer 10: 9.7e-01
tanh, Xavier    layer 1: 6.3e-01   layer 5: 3.2e-01   layer 10: 2.3e-01
```

![Two panels of activation standard deviation against layer on a log scale. With ReLU, He stays near 1, std 1 climbs past ten billion, std 0.01 sinks below a billionth and the PyTorch default falls to about one ten-thousandth. With tanh, Xavier and std 1 stay between 0.1 and 1 while std 0.01 sinks.](assets/activation-spread.png)

*Flat is what you want, with one trap: tanh with std 1 is flat because its units are stuck near their limits.*

With std 1, tanh looks steady, but that is the other failure: most units sit near $-1$ or $1$, where the slope of tanh is close to zero and [gradients vanish](../backpropagation/README.md#9-vanishing-and-exploding-gradients). Xavier with tanh shrinks slowly because tanh is flatter than a straight line away from zero.

The PyTorch default for `nn.Linear` is `kaiming_uniform_` with `a=math.sqrt(5)`, which works out to a uniform range of $`1/\sqrt{n_{in}}`$ (the notebook checks it). That is small for a deep ReLU network, as the chart shows. In shallow networks, or with [normalization layers](../regularization/README.md), it often works well enough. Biases can start at zero, since the random weights already make the units differ. To choose He yourself:

```python
def make_net(seed=0, width=64, depth=2):
    torch.manual_seed(seed)
    layers, size = [], 12
    for _ in range(depth):
        linear = nn.Linear(size, width)
        nn.init.kaiming_normal_(linear.weight, nonlinearity="relu")
        nn.init.zeros_(linear.bias)
        layers += [linear, nn.ReLU()]
        size = width
    return nn.Sequential(*layers, nn.Linear(width, 4))    # the output layer keeps the default
```

**Check yourself:** (1) What variance does He give a layer with 50 inputs? (2) With ReLU and the Xavier rule in layers of equal width, what happens to the variance per layer?

<details><summary>Answers</summary>

(1) $2/50 = 0.04$, a standard deviation of $0.2$. (2) $`s^2 = 1/n_{in}`$, so $`n_{in}s^2/2 = 1/2`$: it halves every layer, and the standard deviation falls by $1/\sqrt2$.
</details>

### 3. Mini-batches: noise and batch size

PyTorch splits the work in two. A **`Dataset`** says how many examples there are (`__len__`) and returns example $i$ (`__getitem__`). `TensorDataset` is a ready-made one for tensors. A **`DataLoader`** picks indices, fetches those examples and stacks them into batches.

```python
from torch.utils.data import DataLoader, TensorDataset

data = TensorDataset(Xtr, ytr)
loader = DataLoader(data, batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(0))
print(len(loader), "steps in one epoch, the last batch has", [len(labels) for _, labels in loader][-1])
```

```text
63 steps in one epoch, the last batch has 32
```

$4000/64 = 62.5$, so one epoch is 63 steps and the last batch holds only 32 examples. `drop_last=True` would skip it, which matters only when a tiny batch causes trouble (batch normalization fails on a batch of one). `shuffle=True` draws a new order every epoch. Without it, data sorted by class gives batches with a single label. Validation data needs no shuffling.

A batch gradient is an estimate of the full gradient. By the [variance of a mean](../../math/probability-and-statistics/expectation-variance-and-covariance/README.md#9-the-sample-mean-lln-and-clt), its noise should fall like $1/\sqrt{B}$. We measure the typical distance from the full gradient, sampling with replacement to match the theory.

```python
loss_fn = nn.CrossEntropyLoss()
model = make_net()


def gradient(rows):
    model.zero_grad()
    loss_fn(model(Xtr[rows]), ytr[rows]).backward()
    return torch.cat([p.grad.flatten() for p in model.parameters()])


full = gradient(torch.arange(4000))
draw = torch.Generator().manual_seed(1)
for B in [4, 16, 64, 256]:
    grads = torch.stack([gradient(torch.randint(4000, (B,), generator=draw)) for _ in range(500)])
    noise = (grads - full).pow(2).sum(1).mean().sqrt().item()
    print(f"B = {B:3d}   noise {noise:.3f}   noise * sqrt(B) = {noise * math.sqrt(B):.2f}")
```

```text
B =   4   noise 3.557   noise * sqrt(B) = 7.11
B =  16   noise 1.779   noise * sqrt(B) = 7.11
B =  64   noise 0.897   noise * sqrt(B) = 7.18
B = 256   noise 0.451   noise * sqrt(B) = 7.22
```

Four times the batch halves the noise. A larger batch also means fewer steps per epoch, so the learning rate usually has to change with it. The **linear scaling rule** says: multiply $B$ by $k$, multiply $\eta$ by $k$. One step with a large batch then moves about as far as $k$ small steps did. Here is a test, with a training helper used for the rest of the page.

```python
def fit(model, opt, epochs=10, batch=64, seed=0, sched=None, clip=None):
    loader = DataLoader(data, batch_size=batch, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    losses = []
    for _ in range(epochs):
        for xb, yb in loader:
            loss = loss_fn(model(xb), yb)
            opt.zero_grad()                       # gradients add up unless cleared
            loss.backward()
            if clip is not None:
                nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            if sched is not None:
                sched.step()                      # once per batch, after opt.step()
            losses.append(loss.item())
    return losses


@torch.no_grad()
def evaluate(model, X, y):
    logits = model(X)
    return loss_fn(logits, y).item(), (logits.argmax(1) == y).float().mean().item()


for B, lr in [(32, 0.05), (256, 0.05), (256, 0.4), (2000, 0.05), (2000, 3.125)]:
    results = []
    for seed in range(5):
        model = make_net(seed)
        fit(model, torch.optim.SGD(model.parameters(), lr=lr), batch=B, seed=seed)
        results.append(evaluate(model, Xva, yva))
    loss, accuracy = np.mean(results, axis=0)
    print(f"B = {B:4d}  lr = {lr:<5}  validation loss {loss:.3f}  accuracy {accuracy:.3f}")
```

```text
B =   32  lr = 0.05   validation loss 0.624  accuracy 0.753
B =  256  lr = 0.05   validation loss 0.721  accuracy 0.712
B =  256  lr = 0.4    validation loss 0.648  accuracy 0.745
B = 2000  lr = 0.05   validation loss 1.085  accuracy 0.581
B = 2000  lr = 3.125  validation loss 1.269  accuracy 0.446
```

At $B = 256$ the scaled rate recovers most of what the small batch achieved. At $B = 2000$ it does worse than leaving the rate alone: the rule asks for a step longer than the [curvature allows](../../math/calculus-and-optimization/gradient-descent-and-its-variants/README.md#2-the-learning-rate-and-its-limit). Treat it as a starting guess for moderate factors, usually combined with warm-up, and tune again. It was studied mainly with SGD, and how far it carries depends on the model, data and optimizer.

**Check yourself:** (1) With 10,000 examples and $B = 128$, how many steps is one epoch, and how large is the last batch? (2) How much more computation does it take to cut gradient noise to a third?

<details><summary>Answers</summary>

(1) $10000/128 = 78.1$, so 79 steps, the last with $10000 - 78 \cdot 128 = 16$ examples. (2) Nine times per step, since noise falls like $1/\sqrt{B}$.
</details>

### 4. Learning rate and schedules

The learning rate is usually the most important setting. Here is the same network with three values, for three epochs. The last column is the length of one update divided by the length of the first weight matrix, which [section 7](#7-a-routine-for-debugging-training) uses.

```python
for lr in [0.001, 0.1, 3.0]:
    model = make_net()
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    losses = fit(model, opt, epochs=3)
    before = model[0].weight.detach().clone()
    fit(model, opt, epochs=1, batch=4000)            # exactly one more step
    ratio = (model[0].weight.detach() - before).norm() / before.norm()
    print(f"lr = {lr:<5}  last 20 steps {np.mean(losses[-20:]):.3f}  highest {max(losses):5.2f}  update/weight {ratio:.0e}")
```

```text
lr = 0.001  last 20 steps 1.305  highest  1.56  update/weight 8e-06
lr = 0.1    last 20 steps 0.643  highest  1.45  update/weight 7e-04
lr = 3.0    last 20 steps 1.176  highest 15.43  update/weight 2e-02
```

Too low: the loss barely leaves its starting value. Good: it falls quickly. Too high: it jumps far above where it began and stays high, or becomes `nan`.

A **learning-rate range test** finds the region in one short run. Start very small, multiply $\eta$ by a constant after every step (`ExponentialLR` does it), and record the loss. The right panel below goes from $10^{-4}$ to $10$ in 150 steps.

![Two panels. Left: training loss over three epochs for learning rates 0.001, 0.1 and 3; the first is nearly flat, the second falls, the third is high and jagged. Right: the range test, with loss flat at small rates, falling between about 0.01 and 0.3, turning noisy and shooting up above 1; the band from 0.03 to 0.1 is shaded.](assets/learning-rate.png)

*Right panel: pick a rate where the curve still falls steeply, well before it turns up (here, roughly 0.03 to 0.1).*

The curve lags behind the rate and depends on the batch size and optimizer, so read it as a range, then confirm with a few full runs on a [log scale](../../machine-learning/regularization-and-hyperparameter-tuning/README.md#9-grid-search-and-random-search).

Large steps travel fast and small steps settle, so we also shrink $\eta$ as training goes on ([why](../../math/calculus-and-optimization/gradient-descent-and-its-variants/README.md#6-epochs-and-learning-rate-schedules)). `torch.optim.lr_scheduler` changes the rate stored in the optimizer.

| Scheduler | What the rate does | Call `step()` |
|---|---|---|
| `StepLR` | multiplies by `gamma` every `step_size` calls | usually per epoch |
| `CosineAnnealingLR` | follows half a cosine down over `T_max` calls | per batch or per epoch |
| `LambdaLR` | base rate times your own function of the call count | either, you decide |
| `ReduceLROnPlateau` | cuts after more than `patience` calls without improvement | after validation, as `step(val_loss)` |

**Linear warm-up** raises the rate from near zero over the first steps, when gradients can be large and Adam's averages rest on very few samples. It is often followed by cosine decay, and the [mini-project](#mini-project-a-training-run-you-can-trust) writes both as one `LambdaLR` function.

![Four small charts of learning rate against epoch: StepLR as a staircase, cosine as a smooth fall to zero, warm-up then cosine as a quick ramp followed by the fall, and ReduceLROnPlateau holding steady then dropping in halves.](assets/schedules.png)

*The first three are fixed in advance. The fourth reacts to the validation loss, made up for this picture.*

Most schedule bugs are about order or units. Call `optimizer.step()` before `scheduler.step()`. The other order skips the first value of the schedule, and PyTorch warns you.

A scheduler counts its own `step()` calls and knows nothing about epochs. Take `CosineAnnealingLR(opt, T_max=10)`, meant as ten epochs, in a loop that steps it after every batch: the rate falls from $0.1$ to $0$ in 10 batches, climbs back to $0.1$ in the next 10, and keeps swinging.

**Check yourself:** (1) You train 20 epochs of 63 steps and step a cosine scheduler after every batch. What is `T_max`? (2) Why restart from fresh weights after a range test?

<details><summary>Answers</summary>

(1) $20 \cdot 63 = 1260$. (2) The last steps used far too large a rate and may have wrecked the weights.
</details>

### 5. Optimizers in PyTorch

A recap, with $g$ the current gradient and $w$ a weight:

| Optimizer | Update, in short | Taught in |
|---|---|---|
| SGD | $`w \leftarrow w - \eta g`$ | [section 5](../../math/calculus-and-optimization/gradient-descent-and-its-variants/README.md#5-stochastic-and-mini-batch-gradient-descent) |
| momentum | step along a velocity that accumulates gradients | [section 7](../../math/calculus-and-optimization/gradient-descent-and-its-variants/README.md#7-momentum) |
| RMSProp | divide $g$ by the root of its running mean square | [section 8](../../math/calculus-and-optimization/gradient-descent-and-its-variants/README.md#8-per-parameter-step-sizes-adagrad-and-rmsprop) |
| Adam | momentum and RMSProp together, with bias correction | [section 9](../../math/calculus-and-optimization/gradient-descent-and-its-variants/README.md#9-adam) |

`torch.optim.SGD` with momentum computes $v \leftarrow \mu v + g$, then $w \leftarrow w - \eta v$. Some books write $v \leftarrow \mu v + \eta g$, then $w \leftarrow w - v$. The two agree while $\eta$ is constant and differ once a schedule changes it. (PyTorch also has `torch.optim.RMSprop`; its `alpha` is the decay rate $\rho$, with default $0.99$.)

Now by hand, with $w = (1, -2)$, $g = (0.5, -4)$ and $\eta = 0.1$. One SGD step gives $w - 0.1g = (0.95, -1.6)$. Two momentum steps with $\mu = 0.9$ use $v_1 = g$ and $v_2 = 1.9g$, giving $(0.855, -0.84)$. Adam's first step moves each weight by $\eta$ against the sign of its gradient: $(0.9, -1.9)$.

```python
def take_steps(optimizer, steps=1, **settings):
    w = torch.tensor([1.0, -2.0], dtype=torch.float64, requires_grad=True)
    opt = optimizer([w], lr=0.1, **settings)
    for _ in range(steps):
        w.grad = torch.tensor([0.5, -4.0], dtype=torch.float64)
        opt.step()
    return [round(v, 4) for v in w.tolist()]


print("SGD     ", take_steps(torch.optim.SGD))
print("momentum", take_steps(torch.optim.SGD, steps=2, momentum=0.9))
print("Adam    ", take_steps(torch.optim.Adam))
print("Adam,  weight_decay=0.1", take_steps(torch.optim.Adam, weight_decay=0.1))
print("AdamW, weight_decay=0.1", take_steps(torch.optim.AdamW, weight_decay=0.1))
```

```text
SGD      [0.95, -1.6]
momentum [0.855, -0.84]
Adam     [0.9, -1.9]
Adam,  weight_decay=0.1 [0.9, -1.9]
AdamW, weight_decay=0.1 [0.89, -1.88]
```

**Why Adam with `weight_decay` is not AdamW.** `Adam(weight_decay=lam)` adds $\lambda w$ to the gradient, the [L2 penalty](../../machine-learning/regularization-and-hyperparameter-tuning/README.md#6-three-other-views-of-a-penalty), and then divides by the gradient's typical size. The penalty is rescaled along with everything else: in the output above it changed nothing, because only the sign mattered in that first step. `AdamW` first shrinks every weight by the factor $1 - \eta\lambda$ (here $0.99$) and then takes the ordinary Adam step: $(0.99 - 0.1, -1.98 + 0.1) = (0.89, -1.88)$. For plain SGD without momentum the two ideas give the same update. Note that the default `weight_decay` is 0 in `Adam` and $0.01$ in `AdamW`.

**Parameter groups** let parts of a model have their own settings, such as no decay on biases. The [mini-project](#mini-project-a-training-run-you-can-trust) does that. Methods that use the [Hessian](../../math/calculus-and-optimization/newton-and-quasi-newton-methods/README.md) need a matrix with one row and column per parameter, or an approximation of it, and are rarely used to train large networks.

Comparing optimizers takes care. One learning rate for all optimizers is not a fair test, because $\eta$ means something different in each. Give every optimizer the same data, network, number of epochs and number of tries. Tune on one seed, then score the chosen rate on five others.

```python
def run(optimizer, lr, seed, **settings):
    model = make_net(seed)
    fit(model, optimizer(model.parameters(), lr=lr, **settings), seed=seed)
    return evaluate(model, Xva, yva)


contenders = [("SGD", torch.optim.SGD, {}, [0.03, 0.1, 0.3, 1.0]),
              ("SGD + momentum", torch.optim.SGD, {"momentum": 0.9}, [0.003, 0.01, 0.03, 0.1]),
              ("Adam", torch.optim.Adam, {}, [0.001, 0.003, 0.01, 0.03])]
for name, optimizer, settings, grid in contenders:
    best = min(grid, key=lambda lr: run(optimizer, lr, 100, **settings)[0])
    scores = np.array([run(optimizer, best, seed, **settings) for seed in range(5)])
    (loss, accuracy), (loss_sd, _) = scores.mean(0), scores.std(0)
    print(f"{name:15s} lr {best:<6} validation loss {loss:.3f} +- {loss_sd:.3f}   accuracy {accuracy:.3f}")
```

```text
SGD             lr 0.1    validation loss 0.637 +- 0.026   accuracy 0.747
SGD + momentum  lr 0.01   validation loss 0.626 +- 0.012   accuracy 0.750
Adam            lr 0.01   validation loss 0.600 +- 0.029   accuracy 0.775
```

The number after `+-` is the standard deviation over seeds. Adam has the lowest mean loss here, by a margin about the size of that spread. The ranking belongs to this data, network and budget, and on another problem SGD with momentum and a good schedule may come out ahead.

**Check yourself:** (1) With $g = 0$, $w = 2$, $\eta = 0.1$ and $\lambda = 0.1$, where do the first steps of AdamW and of Adam with `weight_decay` put $w$? (2) A friend compares Adam and SGD, both at $\eta = 0.001$. What is wrong?

<details><summary>Answers</summary>

(1) AdamW only decays: $2 \cdot 0.99 = 1.98$. Adam's gradient becomes $0.2$, and its first step is $\eta$ whatever the size: $1.9$, five times as far. (2) $0.001$ is Adam's default and far too small for plain SGD here, so the test measures the setting.
</details>

### 6. Clipping, accumulation and mixed precision

Sometimes one steep spot produces a huge gradient, the step throws the weights far away, and the run never recovers. **Clipping by norm** treats all gradients as one long vector $g$ and, if its length exceeds a limit $c$, rescales it: $`g \leftarrow g \cdot \min(1, c / \lVert g \rVert)`$. The direction is kept: $g = (3, 4)$ with $c = 1$ becomes $(0.6, 0.8)$. `torch.nn.utils.clip_grad_norm_` does this (it adds $10^{-6}$ to the length) and returns the length before clipping. Call it after `backward()` and before `step()`. Here is a deeper network with a learning rate that is too bold:

```python
for clip in [None, 1.0]:
    accuracies = []
    for seed in range(5):
        model = make_net(seed, depth=8)
        fit(model, torch.optim.SGD(model.parameters(), lr=1.0), epochs=5, seed=seed, clip=clip)
        accuracies.append(evaluate(model, Xva, yva)[1])
    print(f"clip = {clip}: accuracy per seed", [round(a, 2) for a in accuracies])
```

```text
clip = None: accuracy per seed [0.26, 0.27, 0.26, 0.27, 0.27]
clip = 1.0: accuracy per seed [0.74, 0.74, 0.7, 0.71, 0.7]
```

Guessing gives about $0.25$. Clipping rescues all five runs. It is a safety net for spikes, common in [recurrent networks](../recurrent-networks/README.md) and Transformers, and no substitute for a sensible learning rate and initialization.

**Gradient accumulation** handles a batch that does not fit in memory: run it in pieces, call `backward()` on each so PyTorch [adds the gradients](../backpropagation/README.md#10-pytorch-autograd-in-practice), and step once. `CrossEntropyLoss` averages over the piece it sees, so weight each loss by its share of the batch.

```python
model = make_net().double()
xb, yb = Xtr[:64].double(), ytr[:64]


def grads(piece, weighted):
    model.zero_grad()
    for xp, yp in zip(xb.split(piece), yb.split(piece)):
        loss = loss_fn(model(xp), yp)
        (loss * len(yp) / len(yb) if weighted else loss).backward()
    return torch.cat([p.grad.flatten() for p in model.parameters()])


whole = grads(64, weighted=True)
print("weighted matches the big batch:", torch.allclose(grads(16, True), whole))
print("unweighted, ratio of lengths:  ", round((grads(16, False).norm() / whole.norm()).item(), 3))
```

```text
weighted matches the big batch: True
unweighted, ratio of lengths:   4.0
```

**Mixed precision** runs suitable operations in 16-bit numbers, which saves memory and, on GPUs with hardware for it, time. Wrap the forward pass and the loss in `torch.autocast(device_type=..., dtype=...)`. With `float16`, tiny gradients can round to zero, so a `torch.amp.GradScaler` multiplies the loss up before `backward()` and divides the gradients down before the step. Call `scaler.unscale_(opt)` before clipping. The notebook has the full loop.

**Check yourself:** (1) The gradient has length 0.4 and $c = 1$. What does clipping do? (2) Batch 100, pieces of 32: what weight does the last piece get?

<details><summary>Answers</summary>

(1) Nothing, since it is already short enough. (2) The pieces are 32, 32, 32 and 4, so $4/100 = 0.04$.
</details>

### 7. A routine for debugging training

A broken training run often raises no error. Run these checks in order before trying anything clever.

**1. The loss at the start.** An untrained classifier should be unsure. With $K$ balanced classes, equal probabilities give a cross-entropy of $\ln K$. A value far above it points to weights or inputs that are too large.

**2. Overfit one small batch.** A healthy network can memorise 32 examples. If it cannot, the bug is in the model, the loss, the labels or the update, and more data will not help.

```python
model = make_net()
print(f"loss at the start {evaluate(model, Xtr, ytr)[0]:.3f}, ln 4 = {math.log(4):.3f}")
opt = torch.optim.Adam(model.parameters(), lr=0.01)
xb, yb = Xtr[:32], ytr[:32]
for step in range(200):
    loss = loss_fn(model(xb), yb)
    opt.zero_grad()
    loss.backward()
    opt.step()
print(f"loss on one batch after 200 steps {loss.item():.4f}")
```

```text
loss at the start 1.438, ln 4 = 1.386
loss on one batch after 200 steps 0.0000
```

**3. Update size against weight size.** The last column in [section 4](#4-learning-rate-and-schedules) divides the length of one update by the length of the weights. A common rule of thumb puts a healthy value around $0.001$. There, the run with $\eta = 0.1$ came close, the run with $0.001$ was about a hundred times lower and the run with $3$ far higher. It is a rough guide, naturally larger at the very start.

**4. Read the curves.** Plot training and validation loss.

| What you see | Likely causes |
|---|---|
| `nan` or a sudden huge jump | rate too high, no clipping, bad input values |
| flat near $\ln K$ | rate far too low or too high, dead or saturated units, labels shuffled away from inputs |
| falls, then climbs again | rate too high late in training (decay it), or accumulated gradients |
| very jagged | batch too small, rate too high, or unshuffled data |
| training falls, validation rises | overfitting: see [regularization](../regularization/README.md) |

**5. Make runs repeatable, and save them.** `torch.manual_seed` fixes the starting weights and the shuffling that uses the global generator (give a `DataLoader` its own generator, as above, to fix it separately). Some GPU operations still vary between runs. A checkpoint needs the model **and** the optimizer state, because Adam's averages and momentum's velocity live in the optimizer. With a scheduler or `GradScaler`, save their `state_dict()` too: `torch.save({"model": model.state_dict(), "optimizer": opt.state_dict()}, path)`, then `torch.load(path)` and `load_state_dict` on each. The notebook shows that a run resumed this way matches an uninterrupted one, and that without the optimizer state it does not.

**Check yourself:** (1) A 10-class model starts with a loss of 23. What do you check? (2) The one-batch test stalls at $\ln K$. Is more data the answer?

<details><summary>Answers</summary>

(1) $\ln 10 = 2.3$, so the model is very sure of wrong answers: check input scaling, the initialization, and that the loss gets logits. (2) No. A network that cannot memorise 32 examples has a bug or a badly wrong setting.
</details>

## Mini-project: a training run you can trust

Put the pieces together: He initialization, shuffled batches, AdamW without decay on biases, warm-up and cosine per step, clipping, the best validation checkpoint kept, and one look at the test set at the end.

```python
def warmup_cosine(warmup, total):
    def factor(step):
        if step < warmup:
            return (step + 1) / warmup                    # linear warm-up
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / (total - warmup)))
    return factor


EPOCHS, BATCH = 20, 64
model = make_net(seed=0)
groups = [{"params": [p for p in model.parameters() if p.ndim >= 2], "weight_decay": 0.01},
          {"params": [p for p in model.parameters() if p.ndim < 2], "weight_decay": 0.0}]
opt = torch.optim.AdamW(groups, lr=0.01)
steps = EPOCHS * math.ceil(len(ytr) / BATCH)
sched = torch.optim.lr_scheduler.LambdaLR(opt, warmup_cosine(warmup=steps // 10, total=steps))

best = float("inf")
for epoch in range(EPOCHS):
    fit(model, opt, epochs=1, batch=BATCH, seed=epoch, sched=sched, clip=1.0)
    train_loss, val_loss = evaluate(model, Xtr, ytr)[0], evaluate(model, Xva, yva)[0]
    if val_loss < best:
        best, best_epoch = val_loss, epoch
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
    if epoch % 10 == 9:
        print(f"epoch {epoch + 1:2d}  train {train_loss:.3f}  validation {val_loss:.3f}")

model.load_state_dict(best_state)
test_loss, test_accuracy = evaluate(model, Xte, yte)
print(f"best epoch {best_epoch + 1}: test loss {test_loss:.3f}, accuracy {test_accuracy:.3f}")
```

```text
epoch 10  train 0.315  validation 0.588
epoch 20  train 0.190  validation 0.557
best epoch 14: test loss 0.530, accuracy 0.803
```

The gap between training and validation loss at the end is overfitting. Keeping the best validation checkpoint is a simple form of early stopping, covered with the other remedies in [regularization](../regularization/README.md).

## Common mistakes

- **Forgetting `opt.zero_grad()`.** Each step then uses the sum of all gradients so far.
- **Stepping the scheduler in the wrong unit or order.** Set `T_max` to match what you count, and step it after `opt.step()`.
- **Raw inputs.** Unscaled features make the start huge and the cost badly conditioned.
- **Averaging averages.** When the last batch is smaller, weight each batch loss by its size.

## Why this matters for AI/ML

Image classifiers, speech recognisers and language models are all trained with mini-batches, a gradient optimizer and a learning-rate schedule, and the checks of section 7 still apply to them. [Transformers](../transformers/README.md) are commonly trained with AdamW, warm-up, decay and clipping, many image models with SGD with momentum, and [fine-tuning](../cnn-architectures-and-transfer-learning/README.md) uses parameter groups to give new layers a larger rate. A badly chosen rate can waste a long run, while a range test, a one-batch overfit and a look at the first loss take seconds.

## Summary

- Network costs are non-convex, with saddles, flat regions and many equivalent minima. Judge runs on validation data.
- A layer multiplies the variance by about $`n_{in}s^2`$ (half of that for ReLU). Xavier and He keep the factor near 1.
- Batch noise falls like $1/\sqrt{B}$. Scaling $\eta$ with $B$ is a starting guess that fails for very large factors.
- Find $\eta$ with a range test and change it with a schedule.
- Adam's `weight_decay` is an L2 penalty that gets rescaled; AdamW shrinks the weights directly.
- When training fails: first loss, one batch, update ratio, curves. Save model and optimizer together.

## Further reading

Chapter pointers and free links are in [resources.md](resources.md). The paper behind Xavier initialization is summarised in [paper.md](paper.md).

## Practice

- [Notebook](notebook.ipynb): the same ideas on a second invented problem, grading wool fleeces. It follows the lesson:

  | Lesson section | Notebook section |
  |---|---|
  | 1 to 3 | 1. The data, 2. Initialization, 3. DataLoader, 4. Gradient noise |
  | 4 to 7 | 5. Range test, 6. Schedules, 7. Optimizer steps, 8. Comparing over seeds, 9. Clipping, 10. Accumulation and mixed precision, 11. Debugging, 12. Checkpoints |

- [Exercises](exercises/problems.md) (with [solutions](exercises/solutions.md)): ten problems, easy to harder.
- [Assignment](assignment.md): a training script with planted faults. Find them, repair them, and pass the checker.

---

[← Previous: Backpropagation](../backpropagation/README.md) | [Next: Regularization →](../regularization/README.md)
