# Assignment: Where Does the Warehouse Signal Reach?

A warehouse has two wireless routers. A tall steel rack stands beside one of them and blocks part of its signal. The manager walked around with a handheld barcode scanner and noted, at 1200 spots, whether it could connect. Your job is to train a small neural network that fills in the rest of the map. Plan on two to three hours. You need NumPy, scikit-learn, PyTorch and Matplotlib; everything runs on a CPU in seconds. Back to the [topic](README.md).

## The data

The data are invented. Save this as `warehouse_data.py`. The function contains the rule that made the data, so try not to study it until you have finished.

```python
import numpy as np


def make_survey(n, seed):
    rng = np.random.default_rng(seed)
    spots = np.column_stack([rng.uniform(0, 120, n), rng.uniform(0, 80, n)]).round(1)
    signal = np.zeros(n)
    for centre, reach in [((32.0, 50.0), 30.0), ((90.0, 30.0), 34.0)]:
        step = spots - np.array(centre)
        distance = np.hypot(step[:, 0], step[:, 1])
        if centre[0] < 60:                                  # a rack shades one side of this router
            angle = np.arctan2(step[:, 1], step[:, 0])
            distance = distance * (1 + 1.5 * np.exp(-((angle + 0.2) / 0.45) ** 2) * (distance > 9))
        signal = np.maximum(signal, reach / (distance * np.exp(rng.normal(0, 0.05, n)) + 1e-9))
    return spots, (signal >= 1).astype(int)
```

Your data are `make_survey(1200, seed=5)`. It returns an array of shape `(1200, 2)` with the position of each spot in metres, on a floor 120 m wide and 80 m deep, and an array of labels: 1 if the scanner connected, 0 if not.

## Tasks

1. **Split and look.** Keep 300 of the spots as a validation set, chosen with a seeded random permutation. Plot the training spots on the map, with a different marker for each class.
2. **Baselines.** Report validation accuracy for always predicting the more common class and for logistic regression on the two coordinates. Explain the second number in one or two sentences.
3. **Count first.** Design an MLP with one output logit. Before building it, write down the shape of every weight matrix and bias vector and the total number of parameters. Then check your total with PyTorch.
4. **Train.** Standardize the inputs with the training mean and standard deviation. Train with `nn.BCEWithLogitsLoss` and Adam, and plot training and validation loss against the step. Try at least three widths and choose one on the validation set.
5. **Map.** Draw the decision regions of logistic regression and of your MLP side by side, with the validation spots on top.
6. **Break it.** Report validation accuracy and loss (a) with the activation functions removed, (b) without standardizing, (c) with all weights and biases set to zero at the start. Explain each result.
7. **Another method.** Fit k-nearest neighbours, choosing `k` on the validation set. How does it compare with your MLP, and which would you hand to the manager? A tie is a possible answer.
8. **Limits.** Ask your model about the spot at `(250, 200)`, far outside the building. What does it say, how sure is it, and why should the manager ignore the answer?

## The checker

Save your final model as `model.py`. It must define one function:

```python
def fit_predict(x_train, y_train, x_new, seed):
    """Train on the given spots and return the probability of a connection for each row of x_new."""
```

Keep every step inside the function, including the scaling. Set `torch.manual_seed(seed)` at its start, so that a run can be repeated. Return a one-dimensional NumPy array of probabilities, not logits and not classes.

Save this as `check.py` in the same folder and run `python check.py`.

```python
import numpy as np

from warehouse_data import make_survey
from model import fit_predict

x_train, y_train = make_survey(1200, seed=5)
x_new, truth = make_survey(4000, seed=99)

passed = True
for seed in [0, 1, 2]:
    p = np.asarray(fit_predict(x_train.copy(), y_train.copy(), x_new.copy(), seed), dtype=float)
    if p.shape != truth.shape:
        raise SystemExit(f"expected shape {truth.shape}, got {p.shape}")
    if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
        raise SystemExit("these are not all probabilities between 0 and 1: did you return logits?")

    accuracy = np.mean((p > 0.5) == truth)
    clipped = np.clip(p, 1e-7, 1 - 1e-7)
    log_loss = -np.mean(truth * np.log(clipped) + (1 - truth) * np.log(1 - clipped))
    ok = accuracy >= 0.93 and log_loss <= 0.25
    passed = passed and ok
    print(f"seed {seed}: accuracy {accuracy:.3f}, log loss {log_loss:.3f}  {'ok' if ok else 'not yet'}")

print("PASS" if passed else "not yet: check the loss, the scaling, the activations and the starting weights")
```

To pass, every seed needs an accuracy of **at least 0.93** and a log loss of **at most 0.25** on 4000 new spots. A straight-line model reaches neither. The checker cannot see which method you used, and a well-tuned nearest-neighbour model can pass too; hand in an MLP, since that is what you are practising.

## What to hand in

`model.py`, the checker's output, and a short notebook or report with the plots from tasks 1, 4 and 5, your parameter count, a table of the widths you tried, and the answers to tasks 2 and 6 to 8.

## Stretch (optional)

- Now read the rule, and add the distances to the two routers as extra features. How small can the network become while still passing?
- Replace ReLU with tanh, then with GELU. Compare with five seeds each and report the mean and the range of the scores.
- Predict three classes (no signal, weak, strong) by thresholding the signal at two levels, and switch to `nn.CrossEntropyLoss`.
