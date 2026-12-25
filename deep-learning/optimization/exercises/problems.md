# Exercises: Optimization

Ten problems, easy to harder. Do the first six on paper, then check with code if you like. For the rest you need NumPy and PyTorch. All numbers and data are invented. Worked answers are in [solutions.md](solutions.md); give each problem a real attempt before you open them. Back to the [topic](../README.md).

## Warm up

**1. Count the steps.** A training set has 2500 examples, the batch size is 96 and you train for 8 epochs.

1. How many steps is one epoch, and how large is the last batch?
2. How many times is `opt.step()` called in total? How many with `drop_last=True`?
3. You use a cosine schedule that should reach zero at the end, stepped after every batch. What is `T_max`?

**2. Three rules for one layer.** A layer has 300 inputs and 100 outputs. Give the standard deviation of the weights and the uniform range $c$ for:

1. Xavier;
2. He, using fan-in;
3. the `nn.Linear` default.

**3. Signal through six layers.** Six ReLU layers, each 200 units wide, start with weights of standard deviation $0.05$. Using the lesson's approximation:

1. By what factor does the variance change per layer?
2. By what factor has the standard deviation changed after six layers?
3. Which standard deviation keeps it steady?

**4. One step, five optimizers.** Two weights are $w = (3, -0.5)$, the gradient is $g = (0.2, -8)$ and $\eta = 0.05$. Compute the weights after one step of:

1. SGD;
2. SGD with `weight_decay=0.2`;
3. Adam;
4. Adam with `weight_decay=0.2`;
5. AdamW with `weight_decay=0.2`.

Which two results are identical, and why?

**5. A schedule by hand.** The base rate is $0.2$. The `warmup_cosine` function of the [mini-project](../README.md#mini-project-a-training-run-you-can-trust) is used with `warmup=4` and `total=12`.

1. Give the rate at steps 0, 1, 3, 4, 6 and 8 (steps count from 0).
2. What would the rate be at step 12?
3. For comparison, give the rates that `StepLR(step_size=3, gamma=0.1)` with base rate $0.2$ uses at steps 0 to 7.

## Core

**6. Four sick runs.** A classifier has 7 balanced classes. For each log, name the most likely cause and the first thing you would try.

1. The loss starts at 1.95 and is still 1.95 after 2000 steps.
2. The loss at step 0 is 38.
3. The loss falls from 1.9 to 0.9, then reads 4.1, 27, `nan`.
4. The loss falls to 0.02 on the training set, while the validation loss falls at first and then climbs to 2.6.

**7. Clip by the global norm.** Write `clip_by_global_norm(grads, limit)`. It takes a list of NumPy arrays (one per parameter), treats them as one long vector, and returns new arrays and the length before clipping. Check it against `torch.nn.utils.clip_grad_norm_`. Then clip each array on its own to the same limit and show that the direction of the whole gradient changes.

**8. Accumulate without cheating.** A batch of 10 examples is processed in pieces of 4, 4 and 2 with `CrossEntropyLoss`. A colleague divides each piece's loss by the number of pieces, 3.

1. What weight does each example get, compared with the correct $1/10$?
2. Build a small linear model, and compare the gradient of three versions with the gradient of the whole batch: divided by 3, weighted by the piece's share, and `reduction="sum"` divided by 10.

## Harder

**9. Noise without replacement.** The lesson sampled batches with replacement. A shuffled `DataLoader` samples without replacement. For a training set of $n$ examples, theory says this multiplies the noise by $\sqrt{(n - B)/(n - 1)}$.

1. What is the factor for $n = 200$ and $B = 100$? For $B = 200$?
2. Measure it. Use a linear regression gradient on invented data with $n = 200$, draw 4000 batches of each kind for $B = 10, 100, 200$, and compare the ratio of the noises with the formula.
3. Why did the lesson not need to care?

**10. Resume exactly.** The function below trains with momentum, a warm-up schedule and a shuffled loader. Extend it so that it can stop after any epoch, write a checkpoint file, and later continue to **exactly** the same weights as an uninterrupted run. Test with 6 epochs stopped after 3. Then find out which saved items are really needed by leaving each one out.

```python
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def train(epochs=6):
    torch.manual_seed(0)
    X = torch.randn(200, 5)
    y = (X[:, 0] * X[:, 1] > 0).long()
    model = nn.Sequential(nn.Linear(5, 16), nn.ReLU(), nn.Linear(16, 2))
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: min(1.0, (step + 1) / 30))
    shuffler = torch.Generator().manual_seed(1)
    loader = DataLoader(TensorDataset(X, y), batch_size=32, shuffle=True, generator=shuffler)
    for epoch in range(epochs):
        for xb, yb in loader:
            opt.zero_grad()
            nn.functional.cross_entropy(model(xb), yb).backward()
            opt.step()
            sched.step()
    return model
```
