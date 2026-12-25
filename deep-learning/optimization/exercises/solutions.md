# Solutions: Optimization

Worked answers to the [problems](problems.md). Back to the [topic](../README.md). Code under one heading runs on its own, and other correct solutions exist.

## 1. Count the steps

1. $2500/96 = 26.04$, so an epoch is 27 steps: 26 full batches ($26 \cdot 96 = 2496$) and a last batch of 4.
2. $27 \cdot 8 = 216$. With `drop_last=True` it is $26 \cdot 8 = 208$.
3. `T_max` counts calls to `scheduler.step()`, so it is 216 (or 208 with `drop_last=True`).

## 2. Three rules for one layer

| Rule | Variance | Standard deviation | Range $c$ |
|---|---|---|---|
| Xavier | $2/400 = 0.005$ | $0.0707$ | $\sqrt{6/400} = 0.122$ |
| He | $2/300 = 0.00667$ | $0.0816$ | $\sqrt{6/300} = 0.141$ |
| default | $1/900 = 0.00111$ | $0.0333$ | $1/\sqrt{300} = 0.0577$ |

In each row $c$ is $\sqrt3$ times the standard deviation.

## 3. Signal through six layers

1. The factor is $n_{in}s^2/2 = 200 \cdot 0.0025/2 = 0.25$.
2. The standard deviation is multiplied by $\sqrt{0.25} = 0.5$ per layer, so by $0.5^6 = 1/64$ after six.
3. We need $200 s^2/2 = 1$, so $s^2 = 0.01$ and $s = 0.1$. This is He: $\sqrt{2/200}$.

## 4. One step, five optimizers

1. SGD: $w - 0.05 g = (2.99, -0.1)$.
2. The gradient becomes $g + 0.2w = (0.8, -8.1)$, giving $(2.96, -0.095)$.
3. Adam's first step is $\eta$ against the sign of each gradient: $(2.95, -0.45)$.
4. $g + 0.2w = (0.8, -8.1)$ has the same signs, so again $(2.95, -0.45)$.
5. First shrink by $1 - 0.05 \cdot 0.2 = 0.99$: $(2.97, -0.495)$. Then the Adam step from $g$: $(2.92, -0.445)$.

Results 3 and 4 are identical. Adam divides each gradient by its own size, and on the first step only the sign survives, so the penalty added to the gradient disappears. Code to confirm it:

```python
import torch


def one_step(optimizer, **settings):
    w = torch.tensor([3.0, -0.5], dtype=torch.float64, requires_grad=True)
    opt = optimizer([w], lr=0.05, **settings)
    w.grad = torch.tensor([0.2, -8.0], dtype=torch.float64)
    opt.step()
    return [round(v, 4) for v in w.tolist()]


print(one_step(torch.optim.SGD), one_step(torch.optim.SGD, weight_decay=0.2))
print(one_step(torch.optim.Adam), one_step(torch.optim.Adam, weight_decay=0.2))
print(one_step(torch.optim.AdamW, weight_decay=0.2))
```

```text
[2.99, -0.1] [2.96, -0.095]
[2.95, -0.45] [2.95, -0.45]
[2.92, -0.445]
```

## 5. A schedule by hand

During warm-up the factor is $(step + 1)/4$. Afterwards it is $\frac12(1 + \cos(\pi p))$ with progress $p = (step - 4)/8$.

| step | factor | rate |
|---|---|---|
| 0 | $1/4$ | 0.05 |
| 1 | $2/4$ | 0.10 |
| 3 | $4/4$ | 0.20 |
| 4 | $p = 0$, factor 1 | 0.20 |
| 6 | $p = 1/4$, factor 0.854 | 0.171 |
| 8 | $p = 1/2$, factor 0.5 | 0.10 |

At step 12, $p = 1$ and the rate is 0. A run of 12 steps uses steps 0 to 11, so it stops just short of zero.

`StepLR` multiplies by $0.1$ after every 3 calls: steps 0 to 2 use $0.2$, steps 3 to 5 use $0.02$, and steps 6 and 7 use $0.002$.

## 6. Four sick runs

$\ln 7 = 1.946$, so 1.95 means "no idea which class".

1. Nothing is being learned. Check that `opt.step()` runs and that the gradients of the first layer are not zero or missing, then try to overfit one batch. A rate that is far too small or far too large, dead units, or labels shuffled apart from their inputs give the same picture.
2. The model starts very sure and wrong. Look at the input scale and the initialization before touching the optimizer.
3. Divergence. Lower the learning rate, and add gradient clipping if the jumps are rare spikes. Also check the data for a broken value.
4. Overfitting, which is not an optimization bug. Keep the checkpoint with the lowest validation loss and see [regularization](../../regularization/README.md).

## 7. Clip by the global norm

```python
import numpy as np
import torch


def clip_by_global_norm(grads, limit):
    length = np.sqrt(sum((g ** 2).sum() for g in grads))
    scale = min(1.0, limit / (length + 1e-6))
    return [g * scale for g in grads], length


rng = np.random.default_rng(0)
grads = [rng.normal(0, 3, (4, 3)), rng.normal(0, 0.1, 3)]
ours, length = clip_by_global_norm(grads, 1.0)

params = [torch.zeros(g.shape, dtype=torch.float64, requires_grad=True) for g in grads]
for p, g in zip(params, grads):
    p.grad = torch.tensor(g)
returned = torch.nn.utils.clip_grad_norm_(params, 1.0)
print("length", round(float(length), 4), round(returned.item(), 4))
print("same result:", all(np.allclose(a, p.grad.numpy()) for a, p in zip(ours, params)))


def cosine(a, b):
    a, b = np.concatenate([v.ravel() for v in a]), np.concatenate([v.ravel() for v in b])
    return a @ b / np.linalg.norm(a) / np.linalg.norm(b)


separately = [clip_by_global_norm([g], 1.0)[0][0] for g in grads]
print(f"cosine with the true gradient: global {cosine(ours, grads):.4f}, separate {cosine(separately, grads):.4f}")
```

```text
length 7.3264 7.3264
same result: True
cosine with the true gradient: global 1.0000, separate 0.9753
```

A cosine of 1 means the same direction. Clipping each array on its own shrinks the large one and leaves the small one alone, so relative to the large one the small one gets about seven times as much say as before.

## 8. Accumulate without cheating

1. `CrossEntropyLoss` gives each example in a piece of size $m$ the weight $1/m$, and the colleague multiplies by $1/3$. Examples in the pieces of 4 get $1/12$, a bit under $1/10$. Examples in the piece of 2 get $1/6$, twice as much as the others.

```python
import torch
from torch import nn

torch.manual_seed(0)
X = torch.randn(10, 3, dtype=torch.float64)
y = torch.randint(0, 2, (10,))
model = nn.Linear(3, 2).double()


def gradient(loss_of_piece, sizes):
    model.zero_grad()
    for xp, yp in zip(X.split(sizes), y.split(sizes)):
        loss_of_piece(model(xp), yp).backward()
    return torch.cat([p.grad.flatten() for p in model.parameters()])


mean, total = nn.CrossEntropyLoss(), nn.CrossEntropyLoss(reduction="sum")
whole = gradient(mean, [10])
versions = {"divided by 3": lambda out, t: mean(out, t) / 3,
            "weighted by share": lambda out, t: mean(out, t) * len(t) / 10,
            "sum divided by 10": lambda out, t: total(out, t) / 10}
for name, loss in versions.items():
    g = gradient(loss, [4, 4, 2])
    print(f"{name:18s} matches: {torch.allclose(g, whole)}   largest difference {(g - whole).abs().max():.4f}")
```

```text
divided by 3       matches: False   largest difference 0.0361
weighted by share  matches: True   largest difference 0.0000
sum divided by 10  matches: True   largest difference 0.0000
```

## 9. Noise without replacement

1. For $B = 100$ the factor is $\sqrt{100/199} = 0.709$. For $B = 200$ it is 0: the batch is the whole set, so there is no noise.
2. Measurement:

```python
import numpy as np

rng = np.random.default_rng(0)
n = 200
x = rng.normal(0, 1, n)
y = 2 * x + rng.normal(0, 1, n)
per_example = (0 * x - y) * x                          # gradient of each squared-error loss at w = 0
full = per_example.mean()


def noise(B, replace):
    means = [per_example[rng.choice(n, B, replace=replace)].mean() for _ in range(4000)]
    return np.sqrt(np.mean((np.array(means) - full) ** 2))


for B in [10, 100, 200]:
    ratio = noise(B, replace=False) / noise(B, replace=True)
    print(f"B = {B:3d}: measured ratio {ratio:.3f}, formula {np.sqrt((n - B) / (n - 1)):.3f}")
```

```text
B =  10: measured ratio 0.978, formula 0.977
B = 100: measured ratio 0.709, formula 0.709
B = 200: measured ratio 0.000, formula 0.000
```

3. There $n = 4000$ and $B \le 256$, so the factor is at least $\sqrt{(4000 - 256)/3999} = 0.968$.

## 10. Resume exactly

Four things carry state: the model, the optimizer (momentum velocities), the scheduler (its call count) and the generator that shuffles. The epoch number is needed too.

```python
import tempfile
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def train(epochs=6, stop_after=None, resume_from=None, path=None, skip=()):
    torch.manual_seed(0 if resume_from is None else 123)      # a new process would differ
    data_rng = torch.Generator().manual_seed(0)
    X = torch.randn(200, 5, generator=data_rng)
    y = (X[:, 0] * X[:, 1] > 0).long()
    model = nn.Sequential(nn.Linear(5, 16), nn.ReLU(), nn.Linear(16, 2))
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: min(1.0, (step + 1) / 30))
    shuffler = torch.Generator().manual_seed(1)
    loader = DataLoader(TensorDataset(X, y), batch_size=32, shuffle=True, generator=shuffler)
    first = 0
    if resume_from is not None:
        saved = torch.load(resume_from)
        first = saved["epoch"]
        model.load_state_dict(saved["model"])
        if "optimizer" not in skip:
            opt.load_state_dict(saved["optimizer"])
        if "scheduler" not in skip:
            sched.load_state_dict(saved["scheduler"])
        if "shuffler" not in skip:
            shuffler.set_state(saved["shuffler"])
    for epoch in range(first, epochs):
        for xb, yb in loader:
            opt.zero_grad()
            nn.functional.cross_entropy(model(xb), yb).backward()
            opt.step()
            sched.step()
        if epoch + 1 == stop_after:
            torch.save({"epoch": epoch + 1, "model": model.state_dict(), "optimizer": opt.state_dict(),
                        "scheduler": sched.state_dict(), "shuffler": shuffler.get_state()}, path)
            break
    return torch.cat([p.detach().flatten() for p in model.parameters()])


torch.manual_seed(0)
path = Path(tempfile.mkdtemp()) / "resume.pt"
uninterrupted = train()
train(stop_after=3, path=path)
for skip in [(), ("optimizer",), ("scheduler",), ("shuffler",)]:
    final = train(resume_from=path, skip=skip)
    print(f"left out {str(skip):15s} identical: {torch.equal(final, uninterrupted)}")
```

```text
left out ()              identical: True
left out ('optimizer',)  identical: False
left out ('scheduler',)  identical: False
left out ('shuffler',)   identical: False
```

The starting weights in the problem came from the seed, and a resumed run overwrites them with the saved ones, so the seed no longer matters for the model. The data must be the same data, which here needs its own seeded generator. Leaving out any of the other three states breaks the match.
