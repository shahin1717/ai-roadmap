# Exercises: Regularization

Eleven problems, easy to harder. Do 1 to 8 on paper. For 9 to 11 you need PyTorch. All the data is invented. Worked answers are in [solutions.md](solutions.md); give each problem a real attempt before you open them. Back to the [topic](../README.md).

## Warm up

**1. Patience.** The validation losses of the first eight epochs are

| Epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Loss | 1.20 | 0.95 | 0.97 | 0.80 | 0.82 | 0.85 | 0.79 | 0.81 |

With patience 2, after which epoch does training stop, and which weights do you keep? What changes with patience 3?

**2. Dropout by hand.** A unit reads activations $a = (5, 2, -3)$ with weights $w = (1, -2, 1)$ and no bias. Inverted dropout uses $p = 0.25$.

1. Compute the unit's input $z$ without dropout.
2. Compute it for the mask (keep, drop, keep).
3. What are the expected value and the variance of $z$ over all masks?

**3. Two conventions.** A unit reads activations $(4, 8)$ with weights $(1, 1)$. The dropout paper uses a probability of **keeping** of 0.8.

1. Which `p` do you give `nn.Dropout` for the same amount of dropout?
2. In the paper's version, what is the expected input of the unit during training, and what does the unit receive at test time?
3. Answer the same for PyTorch's version.

**4. Batch norm by hand.** A layer has `momentum=0.2`, $\gamma = 2$, $\beta = 1$, running mean 0 and running variance 1. It receives one training batch with the values $1, 3, 5, 7$. Find the outputs, the new running mean and variance, and then the output in eval mode for the input 4.

**5. Two directions.** Two examples with three features form the matrix

```math
Z = \begin{pmatrix} 2 & 4 & 6 \\ 4 & 4 & 4 \end{pmatrix}.
```

Normalize it with batch norm and with layer norm (use $\gamma = 1$, $\beta = 0$ and ignore $\epsilon$ unless you would divide by zero). Then a third example is added to the batch. For which of the two layers can the output of the first example change?

**6. Label smoothing.** There are four classes, $\varepsilon = 0.2$ and the true class is the third one. The network predicts the probabilities $(0.1, 0.1, 0.7, 0.1)$.

1. Write the smoothed target and compute the loss.
2. Which probabilities would give the lowest possible loss, and what is that loss?
3. How large is the gap between the logit of the true class and another logit at that point?

**7. One step, three optimizers.** A weight is $w = -2$, the data give it a gradient of 0, $\eta = 0.01$ and $\lambda = 0.1$. Find the weight after the first step of SGD with `weight_decay`, of AdamW and of Adam with `weight_decay`.

## Core

**8. Which changes keep the label?** Decide for each case, and say what goes wrong when the answer is no.

1. Mirroring left to right, task: cat or dog from a photo.
2. Mirroring left to right, task: the letter `b` or `d`.
3. Playing a recording 20% faster, task: estimate the heart rate in beats per minute.
4. Reversing time, task: tell from a sensor trace whether a door opened or closed.
5. Adding background noise, task: recognise the spoken word "left" or "right".
6. Shifting a picture, task: predict the horizontal position of a ball in it.

**9. Decay by module type.** For the network below, write `decay_groups(model, weight_decay)` so that only the weights of `nn.Linear` layers are decayed, choosing by module type rather than by the number of dimensions. Print the number of parameters in each group and check that they add up.

```python
model = nn.Sequential(nn.Linear(10, 20), nn.LayerNorm(20), nn.ReLU(), nn.Linear(20, 3))
```

**10. Find the mistakes.** Problems 10 and 11 use the data and training loop of the lesson. Save this as `lift.py`.

```python
import copy
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

def make_doors(n, seed):
    """Invented data: 64 motor-current readings per door closing. 1 = worn roller."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    centre = rng.uniform(4, 60, (n, 1))                  # the event can be anywhere
    pulse = rng.uniform(0.8, 1.4, (n, 1)) * np.exp(-0.5 * ((np.arange(64) - centre) / 1.5) ** 2)
    X = np.where(y == 1, 1, -1)[:, None] * pulse         # worn: surge, healthy: dip
    X += 0.25 * rng.standard_normal((n, 64)) + rng.normal(0, 0.15, (n, 1))
    return torch.tensor(X, dtype=torch.float32), torch.tensor(y)

def make_net(width=256, drop=0.0, seed=0):
    torch.manual_seed(seed)                              # same starting weights every time
    return nn.Sequential(nn.Linear(64, width), nn.ReLU(), nn.Dropout(drop),
                         nn.Linear(width, width), nn.ReLU(), nn.Dropout(drop),
                         nn.Linear(width, 2))

def evaluate(model, X, y):
    model.eval()                                         # returns mean loss and accuracy
    with torch.no_grad():
        logits = model(X)
    return F.cross_entropy(logits, y).item(), (logits.argmax(1) == y).float().mean().item()

def fit(model, data, val=None, epochs=100, weight_decay=0.0, augment=None, patience=None, seed=0):
    X, y = data
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=weight_decay)
    g = torch.Generator().manual_seed(seed)              # batch order and augmentation
    history, best_loss, best_epoch = [], float("inf"), 0
    for epoch in range(1, epochs + 1):
        model.train()
        for rows in torch.randperm(len(X), generator=g).split(50):
            xb = X[rows] if augment is None else augment(X[rows], g)
            loss = F.cross_entropy(model(xb), y[rows])
            opt.zero_grad()
            loss.backward()
            opt.step()
        if val is not None:                              # keep score, remember the best
            history.append((evaluate(model, X, y)[0], evaluate(model, *val)[0]))
            if history[-1][1] < best_loss:
                best_loss, best_epoch = history[-1][1], epoch
                best_state = copy.deepcopy(model.state_dict())
            if patience is not None and epoch - best_epoch >= patience:
                break
    if patience is not None:
        model.load_state_dict(best_state)                # restore the best weights
    return history, best_epoch

def shift(x, g):                      # roll each recording by its own number of steps
    n, length = x.shape
    steps = torch.randint(0, length, (n, 1), generator=g)
    return x.gather(1, (torch.arange(length) - steps) % length)

def jitter(x, g):                     # also move the zero level and add a little noise
    offset = 0.1 * torch.randn(len(x), 1, generator=g)
    return shift(x, g) + offset + 0.1 * torch.randn(x.shape, generator=g)

train_set, val_set, test_set = make_doors(200, 1), make_doors(200, 2), make_doors(4000, 3)
X, y = train_set
```

A colleague reports an excellent score from the script below. Save this as `buggy.py` next to `lift.py`, run it, and compare its number with the accuracy on `test_set`. List every mistake, then repair the script.

```python
import torch
from lift import fit, make_net, train_set

X, y = train_set
g = torch.Generator().manual_seed(0)
noisy = X + 0.1 * torch.randn(X.shape, generator=g)      # "augmentation"
augmented = torch.cat([X, noisy])
labels = torch.cat([y, y])
order = torch.randperm(400, generator=g)
train_rows, val_rows = order[:300], order[300:]

model = make_net(drop=0.5)
fit(model, (augmented[train_rows], labels[train_rows]))
with torch.no_grad():
    accuracy = (model(augmented[val_rows]).argmax(1) == labels[val_rows]).float().mean()
print(f"validation accuracy: {accuracy.item():.2f}")
```

## Harder

**11. Slow or broken?** In the lesson, dropout with $p = 0.7$ together with augmentation gave an accuracy near 0.70. Train `make_net(drop=0.7)` with `augment=jitter` for 100 and for 300 epochs, and print the accuracy on the training and test sets. Was the combination broken or slow? What would you have concluded from the 100-epoch training accuracy alone?
