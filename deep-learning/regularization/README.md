# Regularization

**Course:** [Deep Learning](../README.md) · **Hands-on:** [notebook.ipynb](notebook.ipynb) · **Practice:** [exercises](exercises/problems.md), [assignment](assignment.md)

A network with tens of thousands of weights can learn 200 training examples perfectly and still get three new examples in ten wrong. Regularization is the name for what you change so that it does better on data it has not seen. This topic covers the tools used with neural networks, shows what each one computes, and tests them against each other.

## Learning goals

By the end of this topic you can:

- show that a network has memorised its training data, and read the gap between training and validation curves;
- apply weight decay to the right parameters and stop training early without losing the best weights;
- compute dropout, batch normalization and layer normalization by hand, and use `train()` and `eval()` correctly;
- choose data augmentations that keep the label true;
- smooth labels and mix examples, and compare regularizers fairly.

## Prerequisites

- [Regularization and Hyperparameter Tuning](../../machine-learning/regularization-and-hyperparameter-tuning/README.md): L2 penalties, weight decay and validation curves.
- [KNN and Model Evaluation](../../machine-learning/knn-and-model-evaluation/README.md): [training, validation and test sets](../../machine-learning/knn-and-model-evaluation/README.md#4-training-validation-and-test-sets) and [data leakage](../../machine-learning/knn-and-model-evaluation/README.md#6-data-leakage).
- [Expected value and variance](../../math/probability-and-statistics/expectation-variance-and-covariance/README.md#2-functions-of-a-variable-and-linearity).
- [Neural Network Basics](../neural-network-basics/README.md) (layers, cross-entropy, the PyTorch training loop), [Backpropagation](../backpropagation/README.md) and [Optimization](../optimization/README.md) (mini-batches, AdamW).

## Outline

The problem: [memorising, size and data](#1-memorising-network-size-and-data). Weights and training: [weight decay](#2-weight-decay-in-networks), [early stopping](#3-early-stopping). Inside the network: [dropout](#4-dropout), [batch and layer norm](#5-batch-and-layer-normalization). Data and targets: [augmentation](#6-data-augmentation), [soft targets](#7-label-smoothing-mixup-and-noise). Then a [mini-project](#8-mini-project-which-regularizer-helps).

> [!NOTE]
> **Concept ownership.** This topic teaches dropout, batch and layer normalization, early stopping, data augmentation and label smoothing in full. Later topics recap them and link back (see the [ownership map](../../docs/design-notes.md)).

| Left for later | Where |
|---|---|
| Initialization, schedules, optimizers | [Optimization](../optimization/README.md) |
| Normalizing feature maps in images | [Convolutional Networks](../convolutional-networks/README.md) |
| Residual connections and transfer learning | [CNN Architectures and Transfer Learning](../cnn-architectures-and-transfer-learning/README.md) |
| Advanced and learned augmentation | [Augmentation and Self-Supervised Learning](../augmentation-and-self-supervised-learning/README.md) |

## Key intuition

| Term or command | Meaning |
|---|---|
| overfitting | much better results on the training data than on new data |
| regularization | any change to the model, data or training meant to improve results on new data, sometimes at the cost of a worse training fit |
| dropout | setting random activations to zero during training |
| normalization layer | a layer that rescales activations to a standard mean and spread |
| `model.train()`, `model.eval()` | switch layers such as dropout and batch norm between their two behaviours |

Notation: $n$ examples with $p$ features form the $n \times p$ matrix $X$. A layer computes $z = Wa + b$ from the activations $a$ of the layer before. The **logits** are the raw outputs before softmax, $L$ is the loss of one example, $J$ the average loss, $\eta$ the learning rate and $\lambda$ the weight decay strength.

The code blocks build on each other, so run them in order. All data here are invented, and numbers from trained networks can differ a little between machines and library versions.

### 1. Memorising, network size and data

A lift company records the motor current while each door closes: 64 readings, measured from the normal level. A worn roller causes a short **surge**. A healthy door sometimes shows a short **dip** in the supply. Either can happen at any moment, and there are 200 labelled recordings to learn from.

The block below defines the data, the network and the training loop used all through this page, then trains the same network twice. The second time, the labels are shuffled, so they have nothing to do with the recordings.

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

train_set, val_set, test_set = make_doors(200, 1), make_doors(200, 2), make_doors(4000, 3)
X, y = train_set
shuffled = y[torch.randperm(len(y), generator=torch.Generator().manual_seed(0))]

for name, labels in [("real", y), ("shuffled", shuffled)]:
    model = make_net()
    fit(model, (X, labels))
    print(f"{name:8s} labels: train accuracy {evaluate(model, X, labels)[1]:.2f}"
          f"   test accuracy {evaluate(model, *test_set)[1]:.2f}")
```

```text
real     labels: train accuracy 1.00   test accuracy 0.69
shuffled labels: train accuracy 1.00   test accuracy 0.56
```

The network reaches 100% on the training data both times. With shuffled labels there is no pattern to find, so it must have **memorised** the 200 answers, and on new recordings it does little better than a coin toss. A perfect training score therefore says nothing about whether a network learned anything useful. [Zhang and co-authors](https://arxiv.org/abs/1611.03530) showed the same with large image networks.

With the real labels it did learn something, but 0.69 is far from the training score. That difference is the **generalization gap**. Section 3 plots it epoch by epoch.

**Does size hurt?** The classical [bias-variance picture](../../machine-learning/knn-and-model-evaluation/README.md#7-bias-and-variance) says that test error falls and then rises as a model grows. Neural networks do not always follow it: networks large enough to memorise random labels can still predict well on real ones. In [some experiments](https://arxiv.org/abs/1812.11118), test error rises to a peak near the size where the model first fits the training set exactly, then falls again as the model keeps growing. This is called **double descent**. It does not appear in every setting: it depends on things such as label noise and training time, and [well-tuned regularization can shrink the peak](https://arxiv.org/abs/2003.01897).

The next experiment changes the amount of data, then the width of the network.

```python
for n, width in [(200, 256), (800, 256), (3200, 256), (200, 4), (200, 2048)]:
    data, model = make_doors(n, 1), make_net(width)
    fit(model, data)
    print(f"n = {n:4d}  width {width:4d}   train {evaluate(model, *data)[1]:.2f}"
          f"   test {evaluate(model, *test_set)[1]:.2f}")
```

```text
n =  200  width  256   train 1.00   test 0.69
n =  800  width  256   train 1.00   test 0.76
n = 3200  width  256   train 1.00   test 0.98
n =  200  width    4   train 0.99   test 0.69
n =  200  width 2048   train 1.00   test 0.70
```

The widest network has 4.3 million parameters and the narrowest 290, both more than the number of examples, and the width made almost no difference to the test score. That shows no double descent; it only shows that a bigger network was not worse here. More data made a large difference: with 3200 recordings the same network goes from 0.69 to 0.98. If you can get more real data, try that first. The rest of this page is about what to do when you cannot, or when that is not enough.

**Check yourself:** (1) Which number exposes memorisation? (2) Does a network with more parameters than examples always overfit badly?

<details><summary>Answers</summary>

(1) The accuracy on data the network did not train on. (2) No. It can fit the training set exactly and still do well on new data.
</details>

### 2. Weight decay in networks

**Recap:** an [L2 penalty](../../machine-learning/regularization-and-hyperparameter-tuning/README.md#2-ridge-regression) adds $\frac{\lambda}{2}\sum w^2$ to the cost. A gradient descent step then becomes $w \leftarrow (1 - \eta\lambda) w - \eta g$, where $g$ is the gradient from the data, so each weight [decays](../../machine-learning/regularization-and-hyperparameter-tuning/README.md#6-three-other-views-of-a-penalty) a little at every step. In a network the sum runs over the weights of all layers.

Biases, and the scale and shift of normalization layers (section 5), are usually **left out**. They move or rescale a layer's output instead of deciding how strongly it reacts to an input, and there are few of them. This is only a common convention. In PyTorch you say it with **parameter groups**, a list of dictionaries that each have their own settings.

For plain SGD, the penalty in the loss and the decay of the weights are the same update. For Adam they differ. `torch.optim.Adam(weight_decay=...)` adds $\lambda w$ to the gradient, and Adam then [divides each gradient by its recent size](../../math/calculus-and-optimization/gradient-descent-and-its-variants/README.md#9-adam). `torch.optim.AdamW` shrinks the weight by the factor $1 - \eta\lambda$ separately and leaves the gradient alone. This is **decoupled weight decay** ([Optimization](../optimization/README.md) compares the optimizers).

The code shows both ideas. Its second part gives one weight $w = 10$ no gradient from the data and takes one step with $\eta = 0.1$.

```python
def decay_groups(model, weight_decay):
    matrices = [p for p in model.parameters() if p.ndim >= 2]     # weight matrices
    vectors = [p for p in model.parameters() if p.ndim < 2]       # biases, norm parameters
    return [{"params": matrices, "weight_decay": weight_decay},
            {"params": vectors, "weight_decay": 0.0}]

net = nn.Sequential(nn.Linear(64, 32, bias=False), nn.BatchNorm1d(32), nn.ReLU(), nn.Linear(32, 2))
print([(g["weight_decay"], [tuple(p.shape) for p in g["params"]]) for g in decay_groups(net, 0.1)])

def one_step(optimizer_class, lam):
    w = torch.tensor([10.0], dtype=torch.float64, requires_grad=True)
    opt = optimizer_class([w], lr=0.1, weight_decay=lam)
    w.grad = torch.zeros_like(w)              # the data do not care about w
    opt.step()
    return w.item()

for cls in [torch.optim.SGD, torch.optim.Adam, torch.optim.AdamW]:
    print(f"{cls.__name__:6s} lambda 0.01: {one_step(cls, 0.01):.5f}"
          f"   lambda 0.0001: {one_step(cls, 0.0001):.5f}")
```

```text
[(0.1, [(32, 64), (2, 32)]), (0.0, [(32,), (32,), (2,)])]
SGD    lambda 0.01: 9.99000   lambda 0.0001: 9.99990
Adam   lambda 0.01: 9.90000   lambda 0.0001: 9.90000
AdamW  lambda 0.01: 9.99000   lambda 0.0001: 9.99990
```

SGD and AdamW subtract $\eta\lambda w$, which scales with $\lambda$. Adam subtracts a whole learning rate, 0.1, whether $\lambda$ is 0.01 or 0.0001, because its first step depends only on the sign of the gradient (apart from a tiny constant). Later steps are less extreme, but the strength of an L2 penalty under Adam still depends on the other gradients that reach that weight. Use `AdamW` when you want weight decay. Its default is `weight_decay=0.01`, so this page passes the value explicitly.

**Check yourself:** (1) With $\eta = 0.003$ and $\lambda = 1$, what factor multiplies a weight at each AdamW step? (2) How does the code tell a bias from a weight matrix?

<details><summary>Answers</summary>

(1) $1 - 0.003 = 0.997$. (2) By the number of dimensions: a weight matrix has two, while biases and normalization parameters are vectors.
</details>

### 3. Early stopping

Training and validation loss fall together at first. Then the training loss keeps falling while the validation loss climbs: from that point on, the network is mostly memorising.

![Two panels of loss against epoch. Without regularization the training loss drops to zero while the validation loss reaches its lowest value at epoch 4 and then climbs steadily. With augmentation both losses stay flat for about 20 epochs, then fall together, and a patience of 5 would stop at epoch 6.](assets/curves.png)
*Left: the gap opens early and keeps growing. Right (augmentation, section 6): a long flat start can fool a short patience.*

**Early stopping** ends training when the validation score stops improving. Validation scores are noisy, so you wait a number of epochs, the **patience**, before giving up, and you **restore the best weights** rather than keep the last ones. By hand, with patience 3:

| Epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Validation loss | 0.90 | 0.70 | 0.62 | 0.65 | 0.61 | 0.66 | 0.68 | 0.63 |
| Epochs since the best | 0 | 0 | 0 | 1 | 0 | 1 | 2 | 3 |

Training stops after epoch 8 and returns the weights of epoch 5. The `fit` function above does this with `best_state`; `copy.deepcopy` matters, because `state_dict()` hands you references to the weights that keep changing.

```python
model = make_net()
history, best_epoch = fit(model, train_set, val_set, patience=10)
print(f"stopped after epoch {len(history)}, restored epoch {best_epoch}")
print(f"val loss {evaluate(model, *val_set)[0]:.3f}   test loss {evaluate(model, *test_set)[0]:.3f}")
```

```text
stopped after epoch 14, restored epoch 4
val loss 0.634   test loss 0.612
```

The validation score at the best epoch is **slightly optimistic**. You picked that epoch because its score was the lowest of many noisy scores, so some luck is included, just as with [`best_score_` after a search](../../machine-learning/regularization-and-hyperparameter-tuning/README.md#10-how-good-is-the-tuned-model-really). This is an average effect: in the run above the test loss happens to be lower than the validation loss. Report a score from a test set that played no part in the choice.

**Check yourself:** (1) Why not stop at the first epoch where the loss rises? (2) You stop at epoch 14 with patience 10. Which epoch was best?

<details><summary>Answers</summary>

(1) The loss is noisy, and in the table it rises at epoch 4 before reaching a new best at epoch 5. (2) Epoch 4, since 14 - 10 = 4.
</details>

### 4. Dropout

**Dropout** sets each activation of a layer to zero with probability $p$, independently, with a new random choice for every example at every step. A unit cannot count on any particular other unit being there, which discourages fragile partnerships between units.

PyTorch uses **inverted dropout**: the activations that survive are divided by $1 - p$ during training, and nothing is done at prediction time. Take activations $a = (2, -1, 4, 3)$ read by a unit with weights $(0.5, 1, -0.25, 1)$. Without dropout its input is $z = 1 - 1 - 1 + 3 = 2$. With $p = 0.5$ and the mask (keep, drop, drop, keep), the activations become $(4, 0, 0, 6)$ and $z = 2 + 6 = 8$.

Why divide by $1 - p$? Let the mask entry $m_i$ be 1 (keep) with probability $1 - p$ and 0 otherwise. The [expected value](../../math/probability-and-statistics/expectation-variance-and-covariance/README.md#2-functions-of-a-variable-and-linearity) of the new activation $\tilde a_i$ is

```math
E[\tilde a_i] = E\left[\frac{m_i a_i}{1 - p}\right] = \frac{a_i}{1 - p} E[m_i] = \frac{a_i}{1 - p} (1 - p) = a_i .
```

On average the next layer receives the same input with dropout as without, so it needs no correction later. The noise around that average has [variance](../../math/probability-and-statistics/expectation-variance-and-covariance/README.md#3-variance-and-standard-deviation) $a_i^2 p / (1 - p)$, which grows with $p$.

The first part of the code checks this over all 16 masks. The second writes dropout in NumPy and compares it with `nn.Dropout`. The two draw different random masks, so compare what they do on average.

```python
import itertools
a = np.array([2.0, -1.0, 4.0, 3.0])            # activations of a hidden layer
w = np.array([0.5, 1.0, -0.25, 1.0])           # weights of one unit that reads them

def dropout(a, p, keep, training=True):
    return a * keep / (1 - p) if training else a

masks = itertools.product([0, 1], repeat=4)    # all 16 are equally likely when p = 0.5
z = np.array([w @ dropout(a, 0.5, np.array(keep)) for keep in masks])
print("without dropout:", w @ a, "  average over masks:", z.mean(), "  variance:", z.var())

keep = np.random.default_rng(0).random(100_000) >= 0.6      # keep with probability 0.4
mine = dropout(np.ones(100_000), 0.6, keep)
torch.manual_seed(0)
layer = nn.Dropout(p=0.6)                      # a new module starts in training mode
theirs = layer(torch.ones(100_000)).numpy()
for name, out in [("NumPy", mine), ("torch", theirs)]:
    print(f"{name}: values {np.unique(out).round(2)}  share zero {np.mean(out == 0):.3f}  mean {out.mean():.3f}")
```

```text
without dropout: 2.0   average over masks: 2.0   variance: 12.0
NumPy: values [0.  2.5]  share zero 0.600  mean 0.999
torch: values [0.  2.5]  share zero 0.602  mean 0.995
```

> [!IMPORTANT]
> In the [original dropout paper](paper.md), $p$ is the probability of **keeping** a unit, and the weights are multiplied by it at test time. In PyTorch, `p` is the probability of **dropping**.

Each mask defines a smaller network that shares its weights with all the others. Training samples these networks, and using every unit at prediction time acts roughly like **averaging** them. It is exact for the input of the next unit, as above. After a non-linearity it is only an approximation, since $E[g(z)]$ is generally not $g(E[z])$. These are also not independently trained models, so do not expect all the benefit of a real [ensemble](../../math/probability-and-statistics/expectation-variance-and-covariance/README.md#averaging-models).

**Train and eval mode.** `nn.Dropout` behaves differently in the two **modes** of a module. `model.train()` switches dropout on and `model.eval()` switches it off. `torch.no_grad()` only stops gradient tracking and does not change the mode. A classic bug is predicting while still in training mode:

```python
model = make_net(drop=0.5)
fit(model, make_doors(3200, 1), epochs=30)
X_test, y_test = test_set
print(f"model.eval():  accuracy {evaluate(model, X_test, y_test)[1]:.3f}")

model.train()                                   # the bug: predicting in training mode
with torch.no_grad():                           # no_grad does NOT switch dropout off
    first, second = model(X_test).argmax(1), model(X_test).argmax(1)
for answers in [first, second]:
    print(f"model.train(): accuracy {(answers == y_test).float().mean().item():.3f}")
print("recordings answered differently by the two calls:", int((first != second).sum()))
```

```text
model.eval():  accuracy 0.986
model.train(): accuracy 0.957
model.train(): accuracy 0.961
recordings answered differently by the two calls: 223
```

Nothing crashes. The accuracy is simply worse, and the same recording can get a different answer each time you ask. As for placement, put dropout after the activation of a hidden layer, never on the output logits. Rates from 0.1 to 0.5 are common for hidden layers, with a small rate or none on the inputs. A layer needs some spare width to afford dropout, and you [tune the rate on validation data](../../machine-learning/regularization-and-hyperparameter-tuning/README.md#7-hyperparameters-and-the-validation-curve).

**Check yourself:** (1) With $p = 0.2$, by what factor are survivors multiplied during training? (2) Does `torch.no_grad()` turn dropout off?

<details><summary>Answers</summary>

(1) $1 / 0.8 = 1.25$. (2) No. Only `model.eval()` (or `train(False)`) does.
</details>

### 5. Batch and layer normalization

**Batch normalization** ([Ioffe and Szegedy](https://arxiv.org/abs/1502.03167)) rescales each feature using the mean and variance of the current mini-batch, then applies a learned scale $\gamma$ and shift $\beta$:

```math
\hat z = \frac{z - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}, \qquad \text{output} = \gamma \hat z + \beta .
```

Here $\mu_B$ and $\sigma_B^2$ are computed over the batch, separately for every feature, and $\epsilon$ (by default $10^{-5}$) prevents division by zero.

*By hand.* One feature takes the values $2, 4, 4, 6$ in a batch. Then $\mu_B = 4$ and $\sigma_B^2 = (4 + 0 + 0 + 4)/4 = 2$, so $\hat z \approx (-1.414, 0, 0, 1.414)$. With $\gamma = 3$ and $\beta = 10$ the output is about $(5.76, 10, 10, 14.24)$.

At prediction time there may be only one example, so the layer also keeps **running estimates** while training, and uses them in eval mode. PyTorch updates them as

```math
\text{new running value} = (1 - m) \cdot \text{old value} + m \cdot \text{value from this batch},
```

where the `momentum` argument $m$ (default 0.1) is the share of the **new** value. It is unrelated to [momentum in an optimizer](../../math/calculus-and-optimization/gradient-descent-and-its-variants/README.md#7-momentum), and some libraries define it the other way round: in [Keras](https://keras.io/api/layers/normalization_layers/batch_normalization/) it is the share of the old value.

According to the [PyTorch documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.BatchNorm1d.html), the batch is normalized with the **biased** variance (divide by the batch size, here 4), but the running variance is updated with the **unbiased** one (divide by the batch size minus 1, here 3, giving $8/3$). See [why the two differ](../../math/probability-and-statistics/estimation-and-mle/README.md#4-why-the-sample-variance-divides-by-n-minus-1). The running mean starts at 0 and the running variance at 1, so after one batch they are $0.4$ and $0.9 + 0.1 \cdot 8/3 \approx 1.1667$.

```python
x = torch.tensor([[2.0], [4.0], [4.0], [6.0]])      # batch of 4, one feature
bn = nn.BatchNorm1d(1)
with torch.no_grad():
    bn.weight.fill_(3.0)                            # gamma, normally learned
    bn.bias.fill_(10.0)                             # beta, normally learned

print("training output:", bn(x).detach().flatten().numpy().round(2))
print(f"running mean {bn.running_mean.item():.4f}   running var {bn.running_var.item():.4f}")
bn.eval()
print("eval output for 4.0:", round(bn(torch.tensor([[4.0]])).item(), 2))
```

```text
training output: [ 5.76 10.   10.   14.24]
running mean 0.4000   running var 1.1667
eval output for 4.0: 20.0
```

The same input, 4, gave 10 in training mode and 20 in eval mode. After one batch the running estimates are still far from the data. They close in over many batches, so eval results can be poor after very little training.

**Small batches.** In training mode, the output for one example depends on which other examples share its batch. With small batches the batch statistics are noisy. With a single value per feature there is no variance, and `nn.BatchNorm1d` raises `ValueError: Expected more than 1 value per channel when training`. The noise acts as a mild regularizer, but very small batches can make training poor.

**Why it helps training.** In many experiments, networks with batch norm tolerate larger learning rates and are less sensitive to initialization. The original explanation was that it reduces **internal covariate shift**, the drifting of each layer's inputs as earlier layers change. [Santurkar and co-authors](https://arxiv.org/abs/1805.11604) tested that and found little connection; their evidence suggests that batch norm makes the loss surface smoother, so gradient steps are more predictable. Treat the full explanation as open.

**A bias just before batch norm is redundant.** Adding a constant to every example of a feature changes the batch mean by the same constant, which is then subtracted. $\beta$ does the shifting, so write `nn.Linear(..., bias=False)` before `nn.BatchNorm1d`.

**Layer normalization** ([Ba, Kiros and Hinton](https://arxiv.org/abs/1607.06450)) uses the same formula but averages over the **features of one example** instead of over the examples of a batch.

![Two grids of four examples by three features. For batch norm one column is shaded: its mean is taken over all examples of a feature. For layer norm one row is shaded: its mean is taken over all features of one example.](assets/norm-axes.png)
*The shaded numbers share one mean and variance.*

*By hand.* For the row $(1, 2, 9)$ the mean is 4 and the biased variance is $(9 + 4 + 25)/3 \approx 12.67$, so layer norm gives about $(-0.84, -0.56, 1.40)$, before its own learned scale and shift. `nn.LayerNorm(3)` computes this for every row.

Layer norm ignores the rest of the batch, so it keeps no running estimates, behaves the same in training and eval mode, and works with a batch of one. It is the usual choice in [transformers](../transformers/README.md). Two relatives: **group normalization** splits the channels of one example into groups and normalizes each (`nn.GroupNorm`), and **RMS normalization** skips subtracting the mean and only divides by the root mean square (`nn.RMSNorm` in recent PyTorch).

**Check yourself:** (1) With running mean 0.4, batch mean 4 and momentum 0.1, what is the new running mean? (2) Which of the two layers needs `eval()` to predict correctly?

<details><summary>Answers</summary>

(1) $0.9 \cdot 0.4 + 0.1 \cdot 4 = 0.76$. (2) Batch norm. Layer norm computes the same thing in both modes.
</details>

### 6. Data augmentation

**Data augmentation** makes new training examples by changing existing ones in ways that **keep the label true**. A shifted photo of a cat still shows a cat. For a sensor or audio signal, you might start the recording a little earlier or later, add noise, or move the zero level, if none of these changes what the label describes.

![Top row: a drawn right arrow, then shifted, noisy and fainter copies that keep the label, and a mirrored copy that has become a left arrow. Bottom row: a current recording with a surge, then shifted, noisy and raised copies that keep the label, and a copy with flipped sign in which the surge looks like a dip.](assets/augmentations.png)
*Whether a change is harmless depends on what the labels mean.*

Mirroring is fine for cats and wrong for arrows, letters and left or right hands. Turning a 6 upside down gives a 9. In the lift data, the sign is the whole point. Ask of each change: would a person who knows the task give the new example the same label?

The changes are drawn at random for every batch, so the network rarely sees exactly the same input twice. Apply augmentation to the **training data only, after the split**. If copies of one recording end up in both training and validation sets, the validation score is [leaked](../../machine-learning/knn-and-model-evaluation/README.md#6-data-leakage). The `fit` function takes an `augment` function and uses it on training batches alone. The one other use is **test-time augmentation**, which averages the predictions for several augmented copies of a test input.

```python
def shift(x, g):                      # roll each recording by its own number of steps
    n, length = x.shape
    steps = torch.randint(0, length, (n, 1), generator=g)
    return x.gather(1, (torch.arange(length) - steps) % length)

def jitter(x, g):                     # also move the zero level and add a little noise
    offset = 0.1 * torch.randn(len(x), 1, generator=g)
    return shift(x, g) + offset + 0.1 * torch.randn(x.shape, generator=g)

def upside_down(x, g):                # also flip the sign at random: the meaning changes
    sign = 2 * torch.randint(0, 2, (len(x), 1), generator=g) - 1
    return sign * jitter(x, g)

for augment in [shift, jitter, upside_down]:
    model = make_net()
    fit(model, train_set, augment=augment)
    print(f"{augment.__name__:12s} test accuracy {evaluate(model, *test_set)[1]:.3f}")
```

```text
shift        test accuracy 0.986
jitter       test accuracy 0.988
upside_down  test accuracy 0.596
```

Shifting helps enormously here because the data really are shift-invariant: where the event happens says nothing about the label, and an ordinary fully connected network does not know that until you show it. Do not expect a jump this large in general. The sign flip teaches the network that surges and dips are the same thing, and it ends near a coin toss.

**Check yourself:** (1) Is a horizontal flip label-preserving for reading digits? (2) Why not augment the validation set?

<details><summary>Answers</summary>

(1) No. Many mirrored digits are not digits. (2) It should look like the data the model will meet, and changed copies would measure something else.
</details>

### 7. Label smoothing, mixup and noise

With a one-hot target, cross-entropy keeps rewarding the network for pushing the logit of the right class further above the others, without limit. **Label smoothing** ([Szegedy and co-authors](https://arxiv.org/abs/1512.00567)) replaces the target by $1 - \varepsilon$ times the one-hot vector plus $\varepsilon / C$ for every one of the $C$ classes.

*By hand.* With three classes and $\varepsilon = 0.1$, the target for class 0 is $(0.9333, 0.0333, 0.0333)$. For logits $(2, 0, -1)$ the [softmax](../../machine-learning/logistic-regression-and-naive-bayes/README.md#6-more-than-two-classes-softmax) probabilities are about $(0.844, 0.114, 0.042)$, and the smoothed loss weighs all three log-probabilities:

```math
L = -(0.9333 \ln 0.844 + 0.0333 \ln 0.114 + 0.0333 \ln 0.042) \approx 0.337 .
```

The loss is now lowest at a finite gap between logits, where the probabilities equal the target. This tends to make a network less overconfident, and [it can improve calibration](https://arxiv.org/abs/1906.02629) (check with a [calibration curve](../../machine-learning/logistic-regression-and-naive-bayes/README.md#9-two-ways-to-model-and-whether-to-believe-them) rather than assume it).

```python
logits, target = torch.tensor([[2.0, 0.0, -1.0]]), torch.tensor([0])
smooth = 0.9 * F.one_hot(target, 3) + 0.1 / 3
print("smoothed target:", smooth.numpy().round(4))
print(f"hard loss {F.cross_entropy(logits, target).item():.4f}"
      f"   by hand {-(smooth * F.log_softmax(logits, 1)).sum().item():.4f}"
      f"   label_smoothing=0.1 {F.cross_entropy(logits, target, label_smoothing=0.1).item():.4f}")
```

```text
smoothed target: [[0.9333 0.0333 0.0333]]
hard loss 0.1698   by hand 0.3365   label_smoothing=0.1 0.3365
```

**Mixup** ([Zhang and co-authors](https://arxiv.org/abs/1710.09412)) blends two training examples and their targets with the same weight, drawn from a Beta distribution. A blend of 42% healthy and 58% worn gets the **soft target** $(0.42, 0.58)$, which `F.cross_entropy` accepts as class probabilities.

**Noise on the inputs** is the simplest augmentation. For a linear model with squared error, adding independent zero-mean noise of variance $\sigma^2$ to the inputs gives, on average, the old loss plus $\sigma^2 \sum w^2$: an L2 penalty.

**Check yourself:** (1) With $C = 2$ and $\varepsilon = 0.2$, what is the smoothed target for class 1? (2) In mixup, why must the target be mixed too?

<details><summary>Answers</summary>

(1) $(0.1, 0.9)$. (2) The blended input is partly each class, and a hard label would claim it is only one.
</details>

### 8. Mini-project: which regularizer helps?

Now compare them on the lift data. Every run gets the same 200 training recordings, at most 100 epochs and the same five seeds for starting weights and batch order. Each method tries two or three settings and keeps the one with the best mean **validation** accuracy; the test set is used only to report. Then everything is switched on at once, and finally single settings are added to augmentation. Expect a minute or two.

```python
options = {
    "none":           [{}],
    "weight decay":   [{"weight_decay": w} for w in [0.1, 1.0, 3.0]],
    "dropout":        [{"drop": p} for p in [0.2, 0.5, 0.7]],
    "early stopping": [{"patience": k} for k in [5, 10, 20]],
    "augmentation":   [{"augment": f} for f in [shift, jitter]],
}

def run(settings):                  # five seeds; columns: val accuracy, test loss, test accuracy
    rows = []
    for seed in range(5):
        rest = dict(settings)
        model = make_net(drop=rest.pop("drop", 0.0), seed=seed)
        fit(model, train_set, val_set, seed=seed, **rest)
        rows.append((evaluate(model, *val_set)[1], *evaluate(model, *test_set)))
    return np.array(rows)

def report(name, rows):
    _, loss, acc = rows.T
    print(f"{name:32s} accuracy {acc.mean():.3f} ({acc.min():.3f} to {acc.max():.3f})"
          f"   loss {loss.mean():.2f}")

best = {}
for name, candidates in options.items():
    results = [run(c) for c in candidates]
    pick = int(np.argmax([r[:, 0].mean() for r in results]))       # chosen on validation
    best[name] = candidates[pick]
    report(name, results[pick])
report("all four", run({k: v for setting in best.values() for k, v in setting.items()}))

extras = {"weight decay": best["weight decay"], "dropout": best["dropout"],
          "early stopping": best["early stopping"],
          "dropout 0.2": {"drop": 0.2}, "patience 20": {"patience": 20}}
for name, extra in extras.items():
    report("augmentation + " + name, run({**best["augmentation"], **extra}))
```

```text
none                             accuracy 0.693 (0.687 to 0.700)   loss 2.36
weight decay                     accuracy 0.691 (0.687 to 0.695)   loss 1.53
dropout                          accuracy 0.706 (0.696 to 0.712)   loss 2.53
early stopping                   accuracy 0.703 (0.683 to 0.718)   loss 0.60
augmentation                     accuracy 0.986 (0.982 to 0.989)   loss 0.04
all four                         accuracy 0.665 (0.663 to 0.666)   loss 0.61
augmentation + weight decay      accuracy 0.981 (0.976 to 0.984)   loss 0.06
augmentation + dropout           accuracy 0.708 (0.695 to 0.720)   loss 0.56
augmentation + early stopping    accuracy 0.661 (0.652 to 0.669)   loss 0.61
augmentation + dropout 0.2       accuracy 0.987 (0.986 to 0.990)   loss 0.04
augmentation + patience 20       accuracy 0.985 (0.979 to 0.989)   loss 0.04
```

Augmentation alone reaches 0.99. Weight decay, dropout and early stopping leave the accuracy near 0.70. Early stopping cuts the test **loss** from 2.36 to 0.60, because it stops before the network becomes confidently wrong, but it cannot teach the network anything new. Our explanation for the rest: the weakness here is not knowing that position is irrelevant, and smaller or noisier weights do not supply that knowledge.

"All four" is worse than doing nothing, and the last five rows show why.

![A dot plot of test accuracy over five seeds. No regularization, weight decay, dropout and early stopping sit near 0.70, augmentation near 0.99, all four near 0.67. Added to augmentation, dropout 0.2 and patience 20 stay near 0.99, while dropout 0.7 and patience 5 fall to about 0.70 or lower.](assets/comparison.png)
*Orange dots add one setting to augmentation.*

Two of the winning settings each undo augmentation. Augmented training starts with a long plateau (right panel in section 3), so a patience of 5 stops before anything has happened. Dropout with $p = 0.7$ slows learning so much that 100 epochs are not enough. Both had been chosen without augmentation: the three patience values had even tied there, and the search took the first. A setting that is best alone need not be best in company.

A sensible order to try things:

1. Get more real data if you can.
2. Add augmentation that mimics how real inputs vary.
3. Keep the best validation weights, with a generous patience.
4. Add a little weight decay, then dropout if a gap remains.

Change **one thing at a time** and compare on several seeds. Too much of everything **underfits**, and the sign is a poor score even on the clean training data. On other data the ranking can be very different.

**Check yourself:** (1) Why were the settings chosen on validation and not test accuracy? (2) Training accuracy is 0.75 and validation accuracy 0.74. Should you add regularization?

<details><summary>Answers</summary>

(1) Choosing on the test set would make the reported score optimistic. (2) No. There is hardly a gap, so the network is underfitting: regularize less, train longer or use a better model.
</details>

## Common mistakes

- **Predicting in training mode.** Call `model.eval()`; `torch.no_grad()` is not enough. Call `model.train()` again before more training.
- **Mixing up the two meanings of `p`** in dropout, or of `momentum` in batch norm.
- **Augmenting before splitting**, augmenting the validation set, or using a change that alters the label.
- **Expecting `Adam(weight_decay=...)` to decay weights** the way `AdamW` does.
- **Saving a reference instead of a copy** of the best weights, so that "restoring" does nothing.

## Why this matters for AI/ML

- Large language models are commonly trained with AdamW and weight decay, with layer or RMS normalization, and sometimes with dropout. Fine-tuning on a small dataset often relies on early stopping.
- Image models lean heavily on augmentation and usually on batch or group normalization.
- With few labelled examples, as for rare machine faults or medical signals, knowing which changes keep a label true can be worth more than a bigger network. In deployment, a forgotten `eval()` can quietly break a good model.

## Summary

- A network can memorise meaningless labels, so judge it on unseen data. Here size alone did not hurt, and more data helped a lot.
- Decay weight matrices with `AdamW`, and restore the best epoch when you stop early.
- Inverted dropout divides survivors by $1 - p$, so expected inputs stay the same.
- Batch norm averages over the batch and needs `eval()`; layer norm averages over one example's features.
- Augmentation must keep labels true. Settings interact, so change one at a time.
- Next, [convolutional networks](../convolutional-networks/README.md) build knowledge about position into the network itself.

## Further reading

See [resources.md](resources.md) for books, papers and documentation, and [paper.md](paper.md) for a one-page account of the dropout paper.

## Practice

- [Notebook](notebook.ipynb): the same ideas on small drawn images of arrows.

  | Lesson section | Notebook section |
  |---|---|
  | 1 to 3. Data, weight decay, early stopping | 1. Stamps, 2. Memorising, 3. Parameter groups, 4. Early stopping |
  | 4 and 5. Dropout, normalization | 5. Dropout, 6. Batch and layer norm |
  | 6 to 8. Augmentation, soft targets, comparison | 7. Augmentation, 8. Smoothing and mixup, 9. A fair comparison |

- [Exercises](exercises/problems.md) (with [solutions](exercises/solutions.md)): eleven problems, easy to harder.
- [Assignment](assignment.md): teach a small network to tell two animal calls apart from 200 recordings, and check it with a script.

---

[← Previous: Optimization](../optimization/README.md) | [Next: Convolutional Networks →](../convolutional-networks/README.md)
