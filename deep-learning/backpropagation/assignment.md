# Assignment: Your Own Backward Passes

A candle maker wants to know from a recipe whether a candle will tunnel (the flame is too weak and burns a hole down the middle), burn cleanly or smoke. You will build a small network for this from operations whose backward passes you write yourself, including two that the lesson did not cover. A checker compares every gradient with central differences and tells you what kind of mistake it sees. Plan on two to three hours. You need NumPy and PyTorch (the checker uses PyTorch for reference values). Back to the [topic](README.md).

## The data

The data are invented and say nothing about real candles. Save this as `candle_data.py`.

```python
import numpy as np

CLASSES = ["tunnels", "burns cleanly", "smokes"]


def make_candles(n, seed):
    rng = np.random.default_rng(seed)
    wick = rng.uniform(1.0, 4.0, n)          # wick thickness, mm
    diameter = rng.uniform(4.0, 10.0, n)     # candle diameter, cm
    melt = rng.uniform(48.0, 68.0, n)        # wax melting point, degrees C
    scent = rng.uniform(0.0, 10.0, n)        # share of fragrance oil, percent
    flame = wick * (1 - 0.015 * (melt - 58)) * (1 - 0.02 * (scent - 5))
    needed = 1.8 + 0.16 * (diameter - 6.5) ** 2                # narrow and wide jars both need more
    ratio = flame / needed * np.exp(rng.normal(0, 0.05, n))
    labels = np.digitize(ratio, [0.8, 1.2])
    return np.column_stack([wick, diameter, melt, scent]), labels
```

The four features are on different scales, and the checker standardizes them with the training statistics before training.

## Tasks

Save the following as `ops.py` next to the data file and fill in the functions. Use NumPy only. Do not call PyTorch or any automatic differentiation in this file.

```python
import numpy as np


def linear_forward(A, W, b):
    """A: (n, m), W: (k, m), b: (k,). Return Z = A W^T + b and a cache."""
    raise NotImplementedError


def linear_backward(G, cache):
    """G: gradient for Z, (n, k). Return gradients for A, W and b."""
    raise NotImplementedError


def silu_forward(Z):
    """Return z * sigmoid(z), element by element, and a cache."""
    raise NotImplementedError


def silu_backward(G, cache):
    """Return the gradient for Z."""
    raise NotImplementedError


def layernorm_forward(A, eps=1e-5):
    """Normalise each row: (a - row mean) / sqrt(row variance + eps). Return Y and a cache."""
    raise NotImplementedError


def layernorm_backward(G, cache):
    """Return the gradient for A."""
    raise NotImplementedError


def softmax_ce_forward(Z, y):
    """Z: logits (n, k), y: true classes (n,). Return the mean cross-entropy and a cache."""
    raise NotImplementedError


def softmax_ce_backward(cache):
    """Return the gradient for Z."""
    raise NotImplementedError


def network(params, X, y):
    """params = [W1, b1, W2, b2]: linear, layernorm, silu, linear, softmax cross-entropy.
    Return the cost and the list of gradients [gW1, gb1, gW2, gb2]."""
    raise NotImplementedError
```

Some notes:

- The **cache** is anything your backward function needs from the forward pass. A tuple of arrays is fine.
- $`G`$ is the gradient arriving at the output of the operation, the same shape as that output. It does not have to come from a mean, so do not divide by $n$ inside `linear_backward`.
- **SiLU** is $`z \, \sigma(z)`$. Derive its slope on paper first.
- **Layer normalization** without learned parameters shifts and scales every row to mean 0 and variance about 1. Its mean and variance depend on every entry of the row, so its backward pass is more than a division. Write $`y_j = (a_j - \mu)/s`$ for one row, find $`\partial y_j / \partial a_i`$, and add over $j$.
- The softmax part must survive large logits.

## The checker

Save this as `check.py` in the same folder and run `python check.py`. It takes a few seconds.

```python
import numpy as np
import torch
import torch.nn.functional as F

import ops
from candle_data import make_candles

failures = []


def report(name, ok, hint=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + ("" if ok else f": {hint}"))
    if not ok:
        failures.append(name)


def rel(a, b):
    return np.linalg.norm(a - b) / (np.linalg.norm(a) + np.linalg.norm(b) + 1e-30)


def numeric_grad(f, x, h=1e-6):
    """Central differences of the scalar function f at the array x."""
    g = np.zeros_like(x)
    for idx in np.ndindex(x.shape):
        step = np.zeros_like(x)
        step[idx] = h
        g[idx] = (f(x + step) - f(x - step)) / (2 * h)
    return g


def diagnose(got, want, n):
    """Turn a wrong gradient into a hint."""
    if got.shape != want.shape:
        if got.shape == want.shape[::-1]:
            return f"shape {got.shape} is transposed, expected {want.shape}"
        if got.ndim == want.ndim + 1 and got.shape[1:] == want.shape:
            return f"shape {got.shape}: add over the batch to get {want.shape}"
        return f"shape {got.shape}, expected {want.shape} (check which axis you reduce)"
    for factor in (n, 1 / n):
        if rel(got, want * factor) < 1e-5:
            return f"off by a factor of {n}: a sum and a mean are mixed up (1/{n} missing or applied twice)"
    if got.ndim == 2 and got.shape[0] == got.shape[1] and rel(got, want.T) < 1e-5:
        return "this is the transpose of the right answer"
    if rel(-got, want) < 1e-5:
        return "the sign is flipped"
    return f"values differ from central differences (relative error {rel(got, want):.1e})"


def compare(name, got, want, n, extra=()):
    got = np.asarray(got, dtype=float)
    if got.shape == want.shape and rel(got, want) < 1e-6:
        report(name, True)
        return
    for candidate, hint in extra:
        if got.shape == candidate.shape and rel(got, candidate) < 1e-5:
            report(name, False, hint)
            return
    report(name, False, diagnose(got, want, n))


def check_linear(n, m, k, rng, tag):
    A, W, b, G = rng.normal(size=(n, m)), rng.normal(size=(k, m)), rng.normal(size=k), rng.normal(size=(n, k))
    Z, cache = ops.linear_forward(A.copy(), W.copy(), b.copy())
    want = F.linear(torch.tensor(A), torch.tensor(W), torch.tensor(b)).numpy()
    report(f"linear forward {tag}", Z.shape == want.shape and np.allclose(Z, want), "Z differs from A W^T + b")
    got = ops.linear_backward(G.copy(), cache)
    f = lambda A_, W_, b_: np.sum(G * (A_ @ W_.T + b_))
    compare(f"linear backward, input {tag}", got[0], numeric_grad(lambda v: f(v, W, b), A), n)
    compare(f"linear backward, weights {tag}", got[1], numeric_grad(lambda v: f(A, v, b), W), n)
    compare(f"linear backward, bias {tag}", got[2], numeric_grad(lambda v: f(A, W, v), b), n,
            extra=[(G.sum(axis=1), "you added over the outputs; add over the examples (axis=0)")])


def check_silu(rng):
    Z, G = rng.normal(size=(5, 4)) * 2, rng.normal(size=(5, 4))
    A, cache = ops.silu_forward(Z.copy())
    report("silu forward", np.allclose(A, F.silu(torch.tensor(Z)).numpy()), "expected z * sigmoid(z)")
    want = numeric_grad(lambda v: np.sum(G * F.silu(torch.tensor(v)).numpy()), Z)
    s = 1 / (1 + np.exp(-Z))
    compare("silu backward", ops.silu_backward(G.copy(), cache), want, 5,
            extra=[(G * s, "only one term of the product rule: z * sigmoid(z) has two factors with z"),
                   (G * s * (1 - s), "this is the backward pass of sigmoid, not of z * sigmoid(z)")])


def check_layernorm(rng):
    A, G, eps = rng.normal(size=(5, 6)) * 3 + 1, rng.normal(size=(5, 6)), 0.1
    torch_norm = lambda v: F.layer_norm(torch.tensor(v), (v.shape[1],), eps=eps).numpy()
    Y, cache = ops.layernorm_forward(A.copy(), eps)
    report("layernorm forward", Y.shape == A.shape and np.allclose(Y, torch_norm(A)),
           "normalise each row with sqrt(variance + eps), dividing the variance by the row length")
    want = numeric_grad(lambda v: np.sum(G * torch_norm(v)), A)
    std = np.sqrt(A.var(axis=1, keepdims=True) + eps)
    compare("layernorm backward", ops.layernorm_backward(G.copy(), cache), want, 5,
            extra=[(G / std, "mean and standard deviation were treated as constants; both depend on every entry of the row"),
                   ((G - G.mean(axis=1, keepdims=True)) / std, "the mean is handled, the standard deviation is not")])


def check_softmax_ce(rng):
    Z, y = rng.normal(size=(6, 3)) * 2, rng.integers(0, 3, 6)
    J, cache = ops.softmax_ce_forward(Z.copy(), y.copy())
    ce = lambda v: F.cross_entropy(torch.tensor(v), torch.tensor(y)).item()
    report("softmax cross-entropy value", np.isclose(J, ce(Z)), "expected the mean of -log p[true class]")
    with np.errstate(all="ignore"):
        J_big = ops.softmax_ce_forward(Z * 1000, y.copy())[0]
    report("softmax cross-entropy with huge logits", bool(np.isfinite(J_big)),
           "overflow or log(0): subtract the row maximum and compute log p directly")
    compare("softmax cross-entropy backward", ops.softmax_ce_backward(cache), numeric_grad(ce, Z), 6)


def check_network(rng):
    X, y = rng.normal(size=(6, 4)), rng.integers(0, 3, 6)
    params = [rng.normal(size=(5, 4)), rng.normal(size=5), rng.normal(size=(3, 5)), rng.normal(size=3)]

    def cost(ps):
        W1, b1, W2, b2 = (torch.tensor(p) for p in ps)
        hidden = F.silu(F.layer_norm(F.linear(torch.tensor(X), W1, b1), (5,)))
        return F.cross_entropy(F.linear(hidden, W2, b2), torch.tensor(y)).item()

    J, grads = ops.network([p.copy() for p in params], X.copy(), y.copy())
    report("network cost", np.isclose(J, cost(params)), "linear, layernorm, silu, linear, softmax cross-entropy")
    shapes_ok = [np.shape(g) for g in grads] == [p.shape for p in params]
    report("network gradient shapes", shapes_ok,
           "return [gW1, gb1, gW2, gb2] in this order, each with the shape of its parameter")
    if not shapes_ok:
        return
    for i, name in enumerate(["W1", "b1", "W2", "b2"]):
        want = numeric_grad(lambda v: cost(params[:i] + [v] + params[i + 1:]), params[i])
        compare(f"network gradient of {name}", grads[i], want, 6)


def train_and_score():
    X, y = make_candles(600, seed=5)
    X_new, y_new = make_candles(1000, seed=77)
    mu, sd = X.mean(axis=0), X.std(axis=0)
    X, X_new = (X - mu) / sd, (X_new - mu) / sd
    rng = np.random.default_rng(0)
    params = [rng.normal(0, 0.7, (16, 4)), np.zeros(16), rng.normal(0, 0.35, (3, 16)), np.zeros(3)]
    for _ in range(600):
        J, grads = ops.network(params, X, y)
        params = [p - 0.5 * g for p, g in zip(params, grads)]
    hidden = ops.silu_forward(ops.layernorm_forward(ops.linear_forward(X_new, *params[:2])[0])[0])[0]
    accuracy = (ops.linear_forward(hidden, *params[2:])[0].argmax(axis=1) == y_new).mean()
    baseline = (np.bincount(y).argmax() == y_new).mean()
    print(f"training cost {J:.3f}, accuracy on 1000 new candles {accuracy:.3f} (baseline {baseline:.3f})")
    report("trained network reaches 0.88", accuracy >= 0.88, "look for a failed check above")


def main():
    rng = np.random.default_rng(123)
    checks = [("linear 5x4x3", lambda: check_linear(5, 4, 3, rng, "(5 examples, 4 in, 3 out)")),
              ("linear 4x4x4", lambda: check_linear(4, 4, 4, rng, "(all sizes 4)")),
              ("silu", lambda: check_silu(rng)),
              ("layernorm", lambda: check_layernorm(rng)),
              ("softmax cross-entropy", lambda: check_softmax_ce(rng)),
              ("network", lambda: check_network(rng)),
              ("training", train_and_score)]
    for name, run in checks:
        try:
            run()
        except NotImplementedError:
            report(name, False, "not written yet")
        except Exception as err:
            report(name, False, f"{type(err).__name__}: {err}")
    print("all checks passed" if not failures else f"{len(failures)} check(s) failed")


if __name__ == "__main__":
    main()
```

Work from the top of the output down, since the network checks depend on the operations above them. All lines should say `PASS`.

For orientation, on the checker's 1000 new candles a correct solution reaches about 0.92 accuracy. Always predicting the most common class reaches about 0.42, and a linear softmax classifier on the same four features about 0.76.

## What to hand in

`ops.py`, the checker's output, and a short note with:

1. your derivation of the backward pass of layer normalization;
2. one mistake the checker caught, what the message said and what was wrong (if nothing failed, break something on purpose);
3. the number of forward passes a central-difference gradient would need for the trained network, and the number your backward pass needs.

## Stretch (optional)

- Invent your own activation function, write both passes, and test them with `numeric_grad` imported from `check.py`. Try it in the network.
- Give layer normalization a learned gain and shift per column, $`c_j y_j + d_j`$, and derive their gradients.
- Remove the layer normalization and train again with several initial seeds. Report what changes, with the spread, before you draw a conclusion.
