# Solutions: Regularization

Worked answers to the [problems](problems.md). Back to the [topic](../README.md). Numbers from trained networks may differ a little on your machine.

## 1. Patience

Epoch 4 has the best loss so far, and epochs 5 and 6 fail to improve on it. With patience 2, training stops after epoch 6 and you keep the weights of epoch 4. It never sees the 0.79 of epoch 7. With patience 3 it reaches epoch 7, which is a new best, resets the count and continues. A short patience saves time and can stop too early.

## 2. Dropout by hand

1. $z = 5 \cdot 1 + 2 \cdot (-2) + (-3) \cdot 1 = -2$.
2. The survivors are divided by $0.75$: $\tilde a = (6.667, 0, -4)$, so $z = 6.667 - 4 = 2.667$.
3. The expected value equals the value without dropout, $-2$. The entries are dropped independently, so their variances add:

```math
\mathrm{Var}(z) = \frac{p}{1 - p} \sum_i (w_i a_i)^2 = \frac{1}{3}(25 + 16 + 9) \approx 16.67 .
```

One sample of $z$ can be far from its mean, and even have the other sign.

## 3. Two conventions

1. `p = 0.2`, the probability of dropping.
2. Training: each activation survives with probability 0.8, so the expected input is $0.8 \cdot (4 + 8) = 9.6$. At test time all units are present and the weights are multiplied by 0.8, giving $9.6$.
3. Training: survivors are divided by 0.8 (they become 5 and 10), so the expected input is $0.8 \cdot 15 = 12$. At test time nothing is scaled and the input is 12.

Each version is consistent with itself. Mixing them goes wrong: if you also scaled the weights of a PyTorch model by 0.8, the test input would be 9.6 where training averaged 12.

## 4. Batch norm by hand

The batch mean is 4 and the biased variance $(9 + 1 + 1 + 9)/4 = 5$. The normalized values are $(-3, -1, 1, 3)/\sqrt5 \approx (-1.342, -0.447, 0.447, 1.342)$, and $2 \hat z + 1$ gives $(-1.683, 0.106, 1.894, 3.683)$.

The unbiased variance is $20/3$. The running mean becomes $0.8 \cdot 0 + 0.2 \cdot 4 = 0.8$ and the running variance $0.8 \cdot 1 + 0.2 \cdot 20/3 \approx 2.133$. In eval mode the input 4 gives $2 (4 - 0.8)/\sqrt{2.133} + 1 \approx 5.382$.

```python
import torch
from torch import nn

bn = nn.BatchNorm1d(1, momentum=0.2)
with torch.no_grad():
    bn.weight.fill_(2.0)
    bn.bias.fill_(1.0)
out = bn(torch.tensor([[1.0], [3.0], [5.0], [7.0]]))
print(out.detach().flatten().numpy().round(3))
print(f"running mean {bn.running_mean.item():.4f}   running var {bn.running_var.item():.4f}")
bn.eval()
print(f"eval output for 4: {bn(torch.tensor([[4.0]])).item():.3f}")
```

```text
[-1.683  0.106  1.894  3.683]
running mean 0.8000   running var 2.1333
eval output for 4: 5.382
```

## 5. Two directions

Batch norm works down each column. The columns $(2, 4)$ and $(6, 4)$ have variance 1. The column $(4, 4)$ has variance 0, so there $\epsilon$ does its job and the result is 0.

```math
\text{batch norm: } \begin{pmatrix} -1 & 0 & 1 \\ 1 & 0 & -1 \end{pmatrix}, \qquad \text{layer norm: } \begin{pmatrix} -1.225 & 0 & 1.225 \\ 0 & 0 & 0 \end{pmatrix}.
```

For layer norm, the first row has mean 4 and variance $8/3$. The second row is constant and becomes zero. A third example changes the column means and variances, so the batch norm output of the first example can change. Its layer norm output cannot.

## 6. Label smoothing

1. The target is $(0.05, 0.05, 0.85, 0.05)$, and $L = -(3 \cdot 0.05 \ln 0.1 + 0.85 \ln 0.7) \approx 0.649$.
2. The lowest loss is reached when the predictions equal the target. It is $-(3 \cdot 0.05 \ln 0.05 + 0.85 \ln 0.85) \approx 0.588$, not zero.
3. With softmax, the difference of two logits is the logarithm of the ratio of their probabilities: $\ln(0.85/0.05) = \ln 17 \approx 2.83$.

## 7. One step, three optimizers

- SGD adds $\lambda w = -0.2$ to the gradient: $w = -2 - 0.01 \cdot (-0.2) = -1.998$.
- AdamW multiplies by $1 - \eta\lambda = 0.999$, then takes an Adam step with gradient 0: $w = -1.998$.
- Adam turns $\lambda w = -0.2$ into a first step of size $\eta$ in the direction of its sign: $w = -2 + 0.01 = -1.99$.

## 8. Which changes keep the label?

1. Yes. A mirrored cat is a cat.
2. No. Mirroring turns `b` into `d`.
3. No, not with the old label: the heart rate is 20% higher afterwards. You may use the change if you also multiply the target by 1.2.
4. No. A reversed opening looks like a closing, if the two are mirror images in time.
5. Yes, as long as a person can still hear the word.
6. No, unless the target moves with the picture: shift the ball's position by the same amount.

## 9. Decay by module type

```python
import torch
from torch import nn

model = nn.Sequential(nn.Linear(10, 20), nn.LayerNorm(20), nn.ReLU(), nn.Linear(20, 3))

def decay_groups(model, weight_decay):
    decay, no_decay = [], []
    for module in model.modules():
        for name, p in module.named_parameters(recurse=False):
            is_matrix = isinstance(module, nn.Linear) and name == "weight"
            (decay if is_matrix else no_decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0}]

for group in decay_groups(model, 0.1):
    print(group["weight_decay"], sum(p.numel() for p in group["params"]))
print("all:", sum(p.numel() for p in model.parameters()))
```

```text
0.1 260
0.0 63
all: 323
```

The first linear layer has $10 \cdot 20 = 200$ weights and the second $20 \cdot 3 = 60$. The other group holds two bias vectors (20 and 3) and the layer norm's scale and shift (20 each). `recurse=False` lists only the parameters that belong to the module itself, so none is counted twice.

## 10. Find the mistakes

To compare with fresh recordings, add these lines to the end of `buggy.py`:

```python
from lift import evaluate, test_set

print(f"test accuracy:       {evaluate(model, *test_set)[1]:.2f}")
```

The script then prints:

```text
validation accuracy: 0.97
test accuracy:       0.70
```

- **Augmentation before the split.** Noisy copies of one recording land in both parts, so validation mostly tests memory. This is the large error.
- **No `model.eval()`.** `fit` leaves the model in training mode, so dropout is active and the score changes from call to call. `torch.no_grad()` does not help.
- **The validation set contains augmented data.** It should contain originals only.
- **The copies are fixed.** One noisy copy made in advance is memorised like any other example. Draw new changes for every batch.
- Shifting is missing, although it is the change that matters here.

Save this as `fixed.py` next to `lift.py`:

```python
import torch
from lift import evaluate, fit, jitter, make_net, test_set, train_set

X, y = train_set
g = torch.Generator().manual_seed(0)
order = torch.randperm(200, generator=g)                      # split the originals first
train_rows, val_rows = order[:150], order[150:]

model = make_net(drop=0.2)
fit(model, (X[train_rows], y[train_rows]), augment=jitter)    # fresh copies, training only
print(f"validation accuracy {evaluate(model, X[val_rows], y[val_rows])[1]:.2f}")   # eval mode
print(f"test accuracy       {evaluate(model, *test_set)[1]:.2f}")
```

```text
validation accuracy 1.00
test accuracy       0.98
```

## 11. Slow or broken?

```python
from lift import evaluate, fit, jitter, make_net, test_set, train_set

for epochs in [100, 300]:
    model = make_net(drop=0.7)
    fit(model, train_set, augment=jitter, epochs=epochs)
    print(f"{epochs} epochs: train accuracy {evaluate(model, *train_set)[1]:.3f}"
          f"   test accuracy {evaluate(model, *test_set)[1]:.3f}")
```

```text
100 epochs: train accuracy 0.720   test accuracy 0.687
300 epochs: train accuracy 0.990   test accuracy 0.979
```

It was slow. After 100 epochs even the **training** accuracy is low, which means underfitting, and the test score alone would not tell you why. With three times as many epochs the same settings work. Dropout this strong costs training time, so the number of epochs and the dropout rate have to be chosen together.
