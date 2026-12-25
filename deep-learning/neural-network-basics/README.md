# Neural Network Basics

**Course:** [Deep Learning](../README.md) · **Hands-on:** [notebook.ipynb](notebook.ipynb) · **Practice:** [exercises](exercises/problems.md), [assignment](assignment.md)

A loaf of bread needs time to rise before it goes into the oven. Too little and it is dense, too much and it collapses, and the right time depends on how warm the kitchen is. No single straight line through temperature and time separates the good loaves from the rest. A neural network can learn such a curved boundary, and it is built from a part you already know: logistic regression.

## Learning goals

By the end of this topic you can:

- compute the output of a small network by hand, and say why its hidden layer can solve what one neuron cannot;
- explain why layers need an activation function, and choose one;
- state the shape of every array in a multilayer perceptron and count its parameters;
- pick the output layer and loss for regression, binary, multiclass and multi-label tasks;
- write a forward pass in NumPy and in PyTorch, and write a PyTorch training loop with validation;
- say what universal approximation promises, and when a simpler model is the better choice.

## Prerequisites

- From logistic regression, the [sigmoid](../../machine-learning/logistic-regression-and-naive-bayes/README.md#1-from-a-straight-line-to-the-sigmoid), [log loss](../../machine-learning/logistic-regression-and-naive-bayes/README.md#3-log-loss-and-gradient-descent) and [softmax](../../machine-learning/logistic-regression-and-naive-bayes/README.md#6-more-than-two-classes-softmax); from [linear regression](../../machine-learning/linear-regression/README.md), weights and squared error.
- [Matrix products](../../math/linear-algebra/vectors-and-matrices/README.md#4-multiplying-two-matrices), [Gradient Descent](../../math/calculus-and-optimization/gradient-descent-and-its-variants/README.md) and losses from [maximum likelihood](../../math/probability-and-statistics/estimation-and-mle/README.md#cross-entropy-is-a-negative-log-likelihood).
- [Data splits](../../machine-learning/knn-and-model-evaluation/README.md#4-training-validation-and-test-sets) and [feature scaling](../../machine-learning/feature-engineering-and-scaling/README.md#6-scaling-three-ways-and-who-needs-it).
- Python 3.10 or newer with NumPy, PyTorch, scikit-learn and Matplotlib.

## Outline

The model: [one neuron](#1-from-logistic-regression-to-one-neuron), [a hidden layer](#2-a-hidden-layer-learns-its-own-features), [why activations](#3-without-activations-the-layers-collapse), [shapes](#4-layers-shapes-and-parameter-counts), [activation functions](#5-activation-functions). In code: [tensors and modules](#6-tensors-modules-and-the-forward-pass), [outputs and losses](#7-outputs-and-losses), [training](#8-the-first-training-loop), [starting weights](#9-why-the-weights-must-start-different). Then [limits](#10-what-an-mlp-can-and-cannot-do) and a [mini-project](#mini-project-a-proofing-advisor).

> [!NOTE]
> **Concept ownership.** This topic teaches the neuron, layers, activation functions, output layers, the forward pass and a first training loop. See the [ownership map](../../docs/design-notes.md).

| Left for later | Where |
|---|---|
| How gradients are computed; vanishing and exploding gradients | [Backpropagation](../backpropagation/README.md) |
| Mini-batches, initialization in depth, schedules, debugging training | [Optimization](../optimization/README.md) |
| Weight decay, dropout, normalization, early stopping | [Regularization](../regularization/README.md) |
| Layers made for images | [Convolutional networks](../convolutional-networks/README.md) |

## Key intuition

| Word | Meaning |
|---|---|
| neuron (unit) | a weighted sum plus a bias, then a function |
| activation function $g$ | the function applied to the weighted sum |
| hidden layer | a layer between the input and the output |
| MLP (multilayer perceptron) | layers in a row, each fully connected to the next |
| logits | the raw outputs, before any sigmoid or softmax |
| forward pass | computing the output from an input |

We write $n$ for the number of examples, $p$ for the number of features and $X$ for the $n$ by $p$ matrix with one example per row. All data on this page is invented. Run the code blocks in order in one Python session.

### 1. From logistic regression to one neuron

[Logistic regression](../../machine-learning/logistic-regression-and-naive-bayes/README.md#1-from-a-straight-line-to-the-sigmoid) computes a score $z = w \cdot x + b$, turns it into a probability with the sigmoid $\sigma(z) = 1/(1 + e^{-z})$, and is fitted by minimizing the [log loss](../../machine-learning/logistic-regression-and-naive-bayes/README.md#3-log-loss-and-gradient-descent). A **neuron** is the first half of that with the function left open:

```math
z = w \cdot x + b, \qquad a = g(z).
```

Here $x$ is the input, $w$ the weights, $b$ the **bias**, $z$ the **pre-activation**, $g$ the **activation function** and $a$ the neuron's output, its **activation**. With $g = \sigma$ the neuron is exactly logistic regression.

Take $x = (2, 1)$, $w = (1.5, 1)$ and $b = -3.5$. Then $z = 1.5 \times 2 + 1 \times 1 - 3.5 = 0.5$. With a sigmoid the output is $0.622$. Another common choice, ReLU, is $g(z) = \max(0, z)$ and gives $0.5$.

With a sigmoid, the neuron predicts "yes" when $p > 0.5$, which means $z > 0$. The border $w \cdot x + b = 0$ is a straight line for two features (a flat plane for more). One neuron can only split the input space with a single straight cut.

**Check yourself:** (1) What is the output of the example with $b = -5$ and a ReLU? (2) Does changing from sigmoid to ReLU move the line $z = 0$?

<details><summary>Answers</summary>

(1) $z = -1$, so the output is $0$. (2) No. The line depends on $w$ and $b$ only. The activation changes what is reported on each side.
</details>

### 2. A hidden layer learns its own features

In a toy rule for bread, $x_1$ is the hours a dough rested and $x_2$ is how warm the kitchen was, in steps above a cool room. Warmth speeds up rising, and in this invented rule a loaf is good when the total $x_1 + x_2$ is between 2 and 4. Take loaf A at $(0.5, 0.5)$ and loaf B at $(2.5, 2.5)$, both bad, and loaf C at $(2, 1)$ and loaf D at $(1, 2)$, both good.

No single neuron gets A to D right. The point halfway between C and D is $(1.5, 1.5)$, and it is also halfway between A and B. A score $w \cdot x + b$ at a halfway point is the average of the two end scores. So $z_C + z_D = z_A + z_B$. If C and D have positive scores, the left side is positive, and then A or B has a positive score too.

Now use two ReLU neurons side by side, and feed their outputs into a third neuron:

```math
a_1 = \max(0,\ x_1 + x_2 - 1), \qquad a_2 = \max(0,\ x_1 + x_2 - 3), \qquad z = 4a_1 - 8a_2 - 4.
```

For loaf C the total is 3, so $a_1 = 2$, $a_2 = 0$ and $z = 4$, a probability of $0.982$. For loaf B the total is 5, so $a_1 = 4$, $a_2 = 2$ and $z = 16 - 16 - 4 = -4$, a probability of $0.018$. All six loaves at once, with the two hidden neurons as the rows of a weight matrix:

```python
import numpy as np

X = np.array([[0.5, 0.5], [2.5, 2.5], [2, 1], [1, 2], [3, 0], [3, 2]])   # hours, warmth


def relu(z):
    return np.maximum(z, 0)


W1 = np.array([[1.0, 1.0], [1.0, 1.0]])     # 2 hidden units, 2 inputs
b1 = np.array([-1.0, -3.0])
W2 = np.array([[4.0, -8.0]])                # 1 output, 2 hidden units
b2 = np.array([-4.0])

A1 = relu(X @ W1.T + b1)                    # one row per loaf
logits = (A1 @ W2.T + b2).ravel()
prob = 1 / (1 + np.exp(-logits))
print(A1.T)
print(logits)
print(prob.round(3))
```

```text
[[0. 4. 2. 2. 2. 4.]
 [0. 2. 0. 0. 0. 2.]]
[-4. -4.  4.  4.  4. -4.]
[0.018 0.018 0.982 0.982 0.982 0.018]
```

The two neurons in the middle form a **hidden layer**: the data never says what their values should be. They turn the inputs into two new features, how far the total is above 1 and how far it is above 3, and in those features one straight line does the job. In [feature engineering](../../machine-learning/feature-engineering-and-scaling/README.md#1-one-good-feature-can-beat-a-bigger-model) you invented such columns yourself. A network learns them from data. We chose these weights by hand to make the idea visible; training finds its own, which are rarely this tidy.

![Left: six loaves plotted by hours and warmth, the good ones in a diagonal band between two parallel lines. Right: the same loaves plotted by the two hidden values, where one straight line separates good from bad.](assets/hidden-space.png)

*The hidden layer moves the points so that the output neuron only needs one straight cut.*

**Check yourself:** (1) What does the network output for a loaf with $x = (1, 1)$? (2) Loaves C, D and E differ in the inputs. What happens to them in the hidden layer?

<details><summary>Answers</summary>

(1) The total is 2, so $a = (1, 0)$, $z = 0$ and the probability is $0.5$: the loaf is on the border. (2) All three become $(2, 0)$. The hidden layer keeps the total and drops how it was made up.
</details>

### 3. Without activations the layers collapse

Remove both `relu` calls. The two layers then compute

```math
W^{(2)}\big(W^{(1)}x + b^{(1)}\big) + b^{(2)} = \big(W^{(2)}W^{(1)}\big)x + \big(W^{(2)}b^{(1)} + b^{(2)}\big).
```

The superscript is the layer number. The right side is one layer, with weights $W^{(2)}W^{(1)}$ and bias $W^{(2)}b^{(1)} + b^{(2)}$. Check it with the loaf network:

```python
W = W2 @ W1
b = W2 @ b1 + b2
no_relu = ((X @ W1.T + b1) @ W2.T + b2).ravel()
print(W, b)
print(no_relu)
```

```text
[[-4. -4.]] [16.]
[12. -4.  4.  4.  4. -4.]
```

Without ReLU the three neurons equal one neuron with $z = 16 - 4(x_1 + x_2)$. Loaves C, D and E now sit between A (12) and B (-4), so no threshold separates them. Stacking 100 such layers changes nothing: the product is still one matrix ([shown for weights alone](../../math/linear-algebra/linear-transformations/README.md#two-linear-layers-collapse-into-one-and-convolution-as-a-matrix)). The non-linear function between layers is what makes depth useful.

**Check yourself:** (1) What would the collapsed neuron output for a total of 10? (2) Is a network with activations between hidden layers but none after the output layer also one linear layer?

<details><summary>Answers</summary>

(1) $16 - 40 = -24$. (2) No. Only the last step is linear. The hidden activations keep the whole network non-linear.
</details>

### 4. Layers, shapes and parameter counts

An **MLP** is a chain of **fully connected** layers, where every neuron reads every output of the layer before. Start with $a^{(0)} = x$ and repeat for layers $l = 1, \dots, L$:

```math
z^{(l)} = W^{(l)} a^{(l-1)} + b^{(l)}, \qquad a^{(l)} = g\big(z^{(l)}\big).
```

The function $g$ acts on each number separately, and the last layer usually skips it (section 7). The number of neurons in a layer is its **width**, and the number of layers with weights, $L$, is the **depth**. We count the output layer and not the input. The loaf network has depth 2 and hidden width 2.

If layer $l$ has $d_l$ neurons, then $W^{(l)}$ is $d_l$ by $d_{l-1}$, written (outputs, inputs), and $b^{(l)}$ has $d_l$ entries. For a whole batch with one example per row, the same layer is

```math
Z^{(l)} = A^{(l-1)} {W^{(l)}}^{\top} + b^{(l)}, \qquad A^{(0)} = X,
```

which is what the code in section 2 did. For an MLP with 2 inputs, two hidden layers of 16 and 3 outputs:

| Array | One example | Batch of 900 | Parameters |
|---|---|---|---|
| input | (2,) | (900, 2) | none |
| first hidden layer | (16,) | (900, 16) | $16 \times 2 + 16 = 48$ |
| second hidden layer | (16,) | (900, 16) | $16 \times 16 + 16 = 272$ |
| output (logits) | (3,) | (900, 3) | $3 \times 16 + 3 = 51$ |

A layer has $d_l \times d_{l-1}$ weights plus $d_l$ biases, 371 parameters in total here. They are learned. Width, depth and the choice of $g$ are [hyperparameters](../../machine-learning/regularization-and-hyperparameter-tuning/README.md#7-hyperparameters-and-the-validation-curve): you choose them on validation data.

**Check yourself:** (1) How many parameters has an MLP with 10 inputs, one hidden layer of 20 and 1 output? (2) What shape are its hidden activations for a batch of 64?

<details><summary>Answers</summary>

(1) $(10 \times 20 + 20) + (20 \times 1 + 1) = 241$. (2) $(64, 20)$.
</details>

### 5. Activation functions

| Name | $g(z)$ | Output range | Slope |
|---|---|---|---|
| sigmoid | $1/(1 + e^{-z})$ | 0 to 1 | at most 0.25 |
| tanh | $(e^z - e^{-z})/(e^z + e^{-z})$ | -1 to 1 | at most 1 |
| ReLU | $\max(0, z)$ | 0 and up | 0 or 1 |
| leaky ReLU | $z$ if $z > 0$, else $0.01z$ | all numbers | 0.01 or 1 |
| GELU | $`z\,\Phi(z)`$ | about -0.17 and up | smooth |

$\Phi$ is the cumulative distribution function of the standard normal distribution, so GELU is a smooth relative of ReLU. **ELU** is $z$ for positive $z$ and $e^z - 1$ otherwise. In PyTorch these are `nn.Sigmoid`, `nn.Tanh`, `nn.ReLU`, `nn.LeakyReLU` (slope 0.01 unless you set it), `nn.GELU` and `nn.ELU`.

![Six panels, one per activation, each with the function as a solid line and its slope as a dashed line.](assets/activations.png)

*Look at the dashed slopes: training can only move a weight through a neuron where the slope is not zero.*

Training follows gradients, and by the [chain rule](../../math/calculus-and-optimization/derivatives-and-taylor-series/README.md#4-the-chain-rule) the gradient reaching a weight is multiplied by the slope $g'(z)$. Sigmoid and tanh **saturate**: for large positive or negative $z$ the curve is flat. At $z = 10$ the sigmoid's slope is about $0.000045$, so almost no signal passes. What happens when many such factors multiply is the subject of [backpropagation](../backpropagation/README.md).

ReLU does not saturate on the positive side, and it is cheap. Its weakness is a **dead unit**: if $z$ is negative for every training example, the output is always 0, the slope is always 0, and no gradient reaches that neuron's weights. Leaky ReLU keeps a small slope there for this reason. (At exactly $z = 0$ ReLU has no derivative, and PyTorch uses 0.) In hidden layers, ReLU is a good default. GELU is common in Transformer models. Try leaky ReLU if many units die, and keep sigmoid for an output that must lie between 0 and 1.

**Check yourself:** (1) Compute ELU at $-1$. (2) A ReLU neuron has $w = 1$, $b = -10$ and its inputs lie between 0 and 5. What is its gradient?

<details><summary>Answers</summary>

(1) $e^{-1} - 1 = -0.632$. (2) Zero for both $w$ and $b$, because $z$ is always negative. The unit is dead on this data.
</details>

### 6. Tensors, modules and the forward pass

A PyTorch **tensor** is an array with a `shape` and a `dtype`, much like a NumPy array. It differs in that it can live on a GPU, PyTorch can record the operations on it to compute gradients, and new float tensors are `float32` where NumPy uses `float64`. `torch.from_numpy` keeps the NumPy dtype and shares memory with the array.

You define your own model by subclassing `nn.Module`: create the layers in `__init__` and write the forward pass in `forward`. Calling `net(x)` runs `forward`. For a straight chain, `nn.Sequential` saves you the class. Here is the loaf network, with our hand-picked weights copied in:

```python
import torch
from torch import nn


class LoafNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(2, 2)
        self.out = nn.Linear(2, 1)

    def forward(self, x):
        return self.out(torch.relu(self.hidden(x)))


net = LoafNet().double()                       # float64, like the NumPy arrays
with torch.no_grad():                          # we are setting weights, not training
    for param, value in zip(net.parameters(), [W1, b1, W2, b2]):
        param.copy_(torch.from_numpy(value))
    out = net(torch.from_numpy(X))

print(out.shape, out.dtype)
print(np.allclose(out.numpy().ravel(), logits))
```

```text
torch.Size([6, 1]) torch.float64
True
```

NumPy and PyTorch give the same numbers. Each `nn.Linear` stores its `weight` with shape (outputs, inputs) and computes `x @ weight.T + bias`, the batch formula of section 4.

**Check yourself:** (1) What is the shape of `nn.Linear(2, 16).weight`? (2) Why did we call `.double()` before feeding NumPy data to the model?

<details><summary>Answers</summary>

(1) `(16, 2)`. (2) The NumPy data is `float64` and new layers are `float32`; PyTorch raises an error when they are mixed in a linear layer.
</details>

### 7. Outputs and losses

Hidden layers look alike in most MLPs. The last layer and the loss depend on the task. The **loss** $L$ scores one example, and the **cost** $J$ is its average over a batch.

| Task | Network outputs | PyTorch loss | Target | To read the prediction |
|---|---|---|---|---|
| regression | 1 number, no activation | `nn.MSELoss` | float, same shape as output | the output itself |
| binary | 1 logit | `nn.BCEWithLogitsLoss` | float 0 or 1, same shape | sigmoid |
| one of $K$ classes | $K$ logits | `nn.CrossEntropyLoss` | integer class, shape $(n,)$ | softmax |
| $K$ yes-or-no labels | $K$ logits | `nn.BCEWithLogitsLoss` | float 0 or 1, shape $(n, K)$ | sigmoid on each |

These losses are the [negative log-likelihoods](../../math/probability-and-statistics/estimation-and-mle/README.md#cross-entropy-is-a-negative-log-likelihood) from before: squared error for Gaussian noise, and cross-entropy for a Bernoulli or categorical target. `nn.MSELoss` has no factor of one half. Three examples by hand, with natural logarithms:

- Binary, logit 4, true label 1: $p = 0.982$ and $L = -\ln 0.982 = 0.018$.
- Three classes, logits $(3, 1, 0)$, true class 0: [softmax](../../machine-learning/logistic-regression-and-naive-bayes/README.md#6-more-than-two-classes-softmax) gives $(0.844, 0.114, 0.042)$ and $L = -\ln 0.844 = 0.170$.
- Three labels at once ("burnt", "cracked", "dense"), logits $(2, -1, 0.5)$, targets $(1, 0, 1)$: the three binary losses are $0.127$, $0.313$ and $0.474$, with mean $0.305$. Each label has its own sigmoid, so the probabilities need not add to 1.

The losses take logits for numerical reasons. A probability close to 0 or 1 cannot be stored precisely. In `float32`, $\sigma(20)$ rounds to exactly 1, so a later $\ln(1 - p)$ is $\ln 0$. A loss that receives the logit can rearrange the formula and stay exact. For several classes the tool is **log-sum-exp**: with $m = \max_j z_j$,

```math
\ln \sum_j e^{z_j} = m + \ln \sum_j e^{z_j - m}.
```

```python
logit, target = torch.tensor([20.0]), torch.tensor([0.0])
print("with logits:   ", nn.BCEWithLogitsLoss()(logit, target).item())
print("sigmoid first: ", nn.BCELoss()(torch.sigmoid(logit), target).item())

z = np.array([1000.0, 1001.0, 999.0])
m = z.max()
log_sum = m + np.log(np.exp(z - m).sum())     # log of the sum of e^z
print("loss if class 0 is right:", (log_sum - z[0]).round(4))

logits3, label = torch.tensor([[5.0, 0.0, 0.0]]), torch.tensor([0])
ce = nn.CrossEntropyLoss()
print(f"logits in:        {ce(logits3, label).item():.4f}")
print(f"probabilities in: {ce(torch.softmax(logits3, dim=1), label).item():.4f}")
```

```text
with logits:    20.0
sigmoid first:  100.0
loss if class 0 is right: 1.4076
logits in:        0.0134
probabilities in: 0.5599
```

The true loss for the logit 20 is 20, but `nn.BCELoss` receives $p = 1$ and reports 100, the cap PyTorch puts on the logarithm. In the second demonstration, $e^{1001}$ would overflow. Subtracting $m$ keeps every exponent at or below zero.

The last two lines of output show a common mistake with softmax. `nn.CrossEntropyLoss` applies log-softmax itself, so a model that ends in softmax has it applied twice. Nothing raises an error. The second softmax gets numbers between 0 and 1, so with three classes the loss can never fall below about 0.55, however sure the model is.

**Check yourself:** (1) A batch of 32 and 4 classes: what shapes are the logits and the target? (2) Where do sigmoid and softmax belong?

<details><summary>Answers</summary>

(1) Logits `(32, 4)`, target `(32,)` holding integers 0 to 3. (2) Where you want probabilities to read, after the model. Not between the model and a loss that takes logits.
</details>

### 8. The first training loop

The mini-project's data has temperature in degrees Celsius and hours of rest, and three classes: under-proofed, ready and over-proofed (**proofing** is the baker's word for this resting time). We scale with the training mean and standard deviation only.

```python
def make_loaves(n, seed):
    rng = np.random.default_rng(seed)
    temp = rng.uniform(16, 36, n)                      # kitchen temperature, degrees C
    hours = rng.uniform(0.5, 7, n)                     # resting time
    speed = np.exp(-((temp - 29) / 9) ** 2)            # the dough is fastest at 29 C
    rise = hours * speed * np.exp(rng.normal(0, 0.08, n))
    label = np.digitize(rise, [1.5, 3.0])              # 0 under, 1 ready, 2 over
    return np.column_stack([temp, hours]).round(2), label


X_all, y_all = make_loaves(1500, seed=7)
X_train, y_train = X_all[:900], y_all[:900]
X_val, y_val = X_all[900:1200], y_all[900:1200]
X_test, y_test = X_all[1200:], y_all[1200:]
mean, std = X_train.mean(axis=0), X_train.std(axis=0)   # training rows only


def to_tensor(A):
    return torch.tensor((A - mean) / std, dtype=torch.float32)


Xt, yt = to_tensor(X_train), torch.from_numpy(y_train)
Xv, yv = to_tensor(X_val), torch.from_numpy(y_val)
```

Training repeats five lines. Here they are inside a function that also scores the validation set after every step. All 900 rows are used in each step; [Optimization](../optimization/README.md) introduces mini-batches.

```python
def make_mlp(width):
    return nn.Sequential(nn.Linear(2, width), nn.ReLU(),
                         nn.Linear(width, width), nn.ReLU(),
                         nn.Linear(width, 3))


def fit(model, steps=500, rate=0.02):
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=rate)
    history = []
    for step in range(steps + 1):
        model.train()                       # training mode
        optimizer.zero_grad()               # 1. clear the old gradients
        logits = model(Xt)                  # 2. forward pass
        loss = loss_fn(logits, yt)          # 3. loss
        loss.backward()                     # 4. gradients of the loss
        optimizer.step()                    # 5. update the parameters

        model.eval()                        # evaluation mode
        with torch.no_grad():               # no gradients needed here
            val_logits = model(Xv)
            val_loss = loss_fn(val_logits, yv)
            val_acc = (val_logits.argmax(dim=1) == yv).float().mean()
        history.append((loss.item(), val_loss.item(), val_acc.item()))
    return history


torch.manual_seed(0)
model = make_mlp(16)
print("parameters:", sum(p.numel() for p in model.parameters()))
history = fit(model)
for step in [0, 50, 100, 200, 500]:
    loss, val_loss, val_acc = history[step]
    print(f"step {step:3d}: train loss {loss:.3f}, val loss {val_loss:.3f}, val accuracy {val_acc:.3f}")
```

```text
parameters: 371
step   0: train loss 1.098, val loss 1.053, val accuracy 0.363
step  50: train loss 0.130, val loss 0.146, val accuracy 0.940
step 100: train loss 0.099, val loss 0.115, val accuracy 0.953
step 200: train loss 0.091, val loss 0.131, val accuracy 0.950
step 500: train loss 0.086, val loss 0.141, val accuracy 0.947
```

The first training loss, measured before any update, is close to $\ln 3 = 1.099$, what equal probabilities for three classes would give. That is a useful first check of any classifier. The five numbered lines:

1. `zero_grad()`: PyTorch **adds** new gradients to the stored ones, so clear them first.
2. `model(Xt)`: the forward pass.
3. `loss_fn`: one number, the average loss $J$.
4. `loss.backward()`: fills `p.grad` for every parameter `p` with $\partial J/\partial p$, in the shape of `p`. Treat it as a black box until [Backpropagation](../backpropagation/README.md).
5. `optimizer.step()`: changes each parameter using its gradient, here with [Adam](../../math/calculus-and-optimization/gradient-descent-and-its-variants/README.md#9-adam) and learning rate $\eta = 0.02$.

`model.train()` and `model.eval()` switch layers that behave differently in the two phases, such as [dropout and batch normalization](../regularization/README.md). This model has none, so they change nothing yet; write them anyway. `torch.no_grad()` is a separate thing: it stops PyTorch recording operations for gradients, which saves memory and time.

![Two plots of training and validation loss against step. With 900 loaves the curves stay close; with 60 loaves the training loss goes to zero while the validation loss turns up.](assets/curves.png)

*Left: the run above. Right: a wider network on only 60 loaves memorizes them, and its validation loss rises.*

Curves like the right one mean [overfitting](../../machine-learning/regularization-and-hyperparameter-tuning/README.md#8-learning-curves-what-to-try-next). Two high curves that stay together mean underfitting. The left run overfits a little: its validation loss rises slightly after step 100. Outputs of trained networks can differ slightly between PyTorch versions and machines.

**Check yourself:** (1) What goes wrong without `zero_grad()`? (2) Does `model.eval()` turn gradient tracking off?

<details><summary>Answers</summary>

(1) Each step uses the sum of all gradients so far, so the updates no longer follow the current gradient. (2) No. That is what `torch.no_grad()` does.
</details>

### 9. Why the weights must start different

Training needs starting values. Setting every weight to the same number is tempting, so try it. Biases start at zero in the first two runs:

```python
for fill in [0.0, 0.5, None]:                        # None keeps PyTorch's default
    torch.manual_seed(0)
    model = make_mlp(16)
    if fill is not None:
        with torch.no_grad():
            for name, p in model.named_parameters():
                p.fill_(fill if "weight" in name else 0.0)
    history = fit(model)
    different = len(torch.unique(model[0].weight.detach().round(decimals=4), dim=0))
    start = "default" if fill is None else f"all {fill}"
    print(f"{start:8s}: {different:2d} different rows in layer 1, val accuracy {history[-1][2]:.3f}")
```

```text
all 0.0 :  1 different rows in layer 1, val accuracy 0.310
all 0.5 :  1 different rows in layer 1, val accuracy 0.690
default : 16 different rows in layer 1, val accuracy 0.947
```

Neurons in one layer that start identical see the same inputs, produce the same output and receive the same gradient. After every update they are still identical, so 16 neurons do the work of one. This is the **symmetry** problem. With all zeros it is worse: the hidden outputs are 0, so the hidden weights get no gradient and the model predicts one class for every loaf.

Random starting weights break the symmetry. By default `nn.Linear` draws each weight and bias uniformly between $`-1/\sqrt{d}`$ and $`1/\sqrt{d}`$, where $d$ is the number of inputs of the layer. How the scale should depend on layer size, especially in deep networks, is covered in [Optimization](../optimization/README.md).

**Check yourself:** (1) Is it a problem if only the biases start at zero? (2) A layer of 64 neurons starts with all weights 0.5 and all biases 0. How many different features can it learn?

<details><summary>Answers</summary>

(1) No. Random weights already make the neurons differ. (2) One: all 64 stay copies of each other.
</details>

### 10. What an MLP can and cannot do

The **universal approximation theorem** says, roughly: take any continuous function on a closed, bounded region of inputs, and any error you are willing to accept. Then a network with **one** hidden layer, a suitable activation (sigmoid, ReLU, or almost any function that is not a polynomial), a linear output and enough units stays within that error everywhere in the region.

The theorem does not say how wide, and the number can be enormous. It does not say that gradient descent will find those weights. It says nothing about what happens between your data points or outside the region: a loaf model trained up to 36 °C has no guarantee at 50 °C. In practice depth also helps, since some functions need few units in a deep network and vastly more in a shallow one.

So being able to represent a function is no reason to expect a win. On a small table of numbers, simpler models often do as well. The notebook tests this on an invented rule with 8 measurements of a jar of jam (did it set?), mostly straight with one product term. Logistic regression and an MLP get the same training rows and the same 200 validation rows, to pick the penalty strength or the best training step. Both are then tested on 4000 fresh jars, over 10 data sets:

| Training rows | Logistic regression | MLP (two layers of 32) | Logistic ahead on |
|---|---|---|---|
| 150 | 0.824 | 0.815 | 7 of 10 data sets |
| 5000 | 0.840 | 0.846 | 1 of 10 data sets |

The result depends on the rule we invented, but the habit carries over: try a linear model and a method such as [KNN](../../machine-learning/knn-and-model-evaluation/README.md) or [gradient boosting](../../machine-learning/gradient-boosting/README.md) first. An MLP needs scaled inputs and more settings, and its weights are hard to read. It pays off most when data is plentiful and useful features are hard to write down, as with images, sound and text.

**Check yourself:** (1) Your network has high training error. Does the theorem rule that out? (2) Why must both models see the same validation rows?

<details><summary>Answers</summary>

(1) No. The width may be too small, or training may not have found good weights. (2) Otherwise a difference could come from the data each one got, and not from the model.
</details>

## Mini-project: a proofing advisor

Build a model that tells a baker whether a dough will be under-proofed, ready or over-proofed. The data is from section 8. Start with [baselines](../../machine-learning/what-is-machine-learning/README.md#7-baselines), then choose the KNN neighbour count and the MLP width on validation data. Each width runs with five seeds.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

print(f"majority class: {np.mean(y_val == np.bincount(y_train).argmax()):.3f}")
linear = make_pipeline(StandardScaler(), LogisticRegression()).fit(X_train, y_train)
print(f"logistic regression: {linear.score(X_val, y_val):.3f}")

for k in [1, 5, 15, 45]:
    knn = make_pipeline(StandardScaler(), KNeighborsClassifier(k)).fit(X_train, y_train)
    print(f"KNN k={k:2d}: {knn.score(X_val, y_val):.3f}")

for width in [2, 4, 16, 64]:
    accs = []
    for seed in range(5):
        torch.manual_seed(seed)
        accs.append(fit(make_mlp(width))[-1][2])
    print(f"MLP width {width:2d}: mean {np.mean(accs):.3f}, range {min(accs):.3f} to {max(accs):.3f}")
```

```text
majority class: 0.310
logistic regression: 0.700
KNN k= 1: 0.930
KNN k= 5: 0.910
KNN k=15: 0.927
KNN k=45: 0.927
MLP width  2: mean 0.666, range 0.310 to 0.920
MLP width  4: mean 0.938, range 0.930 to 0.947
MLP width 16: mean 0.945, range 0.940 to 0.953
MLP width 64: mean 0.940, range 0.933 to 0.943
```

Width 2 is unreliable, since its result depends heavily on the seed. From width 4 on the scores are close, and we take width 16. For KNN we take $k = 1$, the best on validation. Only now do we use the test set. The last lines also try logistic regression, with a very weak penalty, on columns built from knowledge of the rule: $\ln(\text{hours})$, temperature and temperature squared.

```python
torch.manual_seed(0)
model = make_mlp(16)
fit(model)
model.eval()
with torch.no_grad():
    mlp_test = (model(to_tensor(X_test)).argmax(dim=1).numpy() == y_test).mean()
knn = make_pipeline(StandardScaler(), KNeighborsClassifier(1)).fit(X_train, y_train)
print(f"test accuracy: logistic {linear.score(X_test, y_test):.3f}, "
      f"KNN {knn.score(X_test, y_test):.3f}, MLP {mlp_test:.3f}")


def better_features(A):
    temp, hours = A[:, 0], A[:, 1]
    return np.column_stack([np.log(hours), temp, temp**2])


smart = make_pipeline(StandardScaler(), LogisticRegression(C=1000)).fit(better_features(X_train), y_train)
print(f"logistic on better features: val {smart.score(better_features(X_val), y_val):.3f}, "
      f"test {smart.score(better_features(X_test), y_test):.3f}")
```

```text
test accuracy: logistic 0.690, KNN 0.937, MLP 0.953
logistic on better features: val 0.950, test 0.960
```

![Decision regions over temperature and hours for logistic regression and for the MLP, with validation loaves as points and the true borders as dashed curves. The straight bands of logistic regression miss the U shape; the MLP follows it closely.](assets/decision-regions.png)

*Dashed curves are the rule that made the data. Logistic regression can only draw straight borders.*

The MLP is far ahead of logistic regression on the raw columns and slightly ahead of KNN. It does not beat a linear model that was given the right columns, because our rule happens to be linear in them. The network had to find that shape from temperature and hours alone.

## Common mistakes

- **Softmax (or sigmoid) before a loss that takes logits.** No error, worse training.
- **Wrong target shape or type.** `nn.MSELoss` with output `(n, 1)` and target `(n,)` compares every output with every target; PyTorch only warns. `nn.CrossEntropyLoss` wants integer classes of shape `(n,)`.
- **Forgetting `zero_grad()`,** so gradients pile up.
- **No activation between layers,** which leaves a linear model.
- **Unscaled inputs,** or a mean and standard deviation taken from validation or test rows ([data leakage](../../machine-learning/knn-and-model-evaluation/README.md#6-data-leakage)).
- **Choosing width or training steps by test score.**

## Why this matters for AI/ML

An MLP is a component of much larger systems. A [convolutional network](../convolutional-networks/README.md) often ends in fully connected layers, and every block of a [Transformer](../transformers/README.md) contains a small MLP. A language model picking the next token is a classifier with one logit per token, trained with the cross-entropy of section 7.

The hidden layer of the loaf network turned two inputs into two more useful ones. Deep networks repeat this, each layer building features from those below, so they can start from raw pixels or characters. The hidden values can be reused too: see [transfer learning](../cnn-architectures-and-transfer-learning/README.md) and [embeddings](../text-representations/README.md).

## Summary

A neuron is a weighted sum, a bias and an activation; with a sigmoid it is logistic regression. A hidden layer turns inputs into new features, and the activation is what stops the layers from collapsing into one. A layer from $d_{l-1}$ to $d_l$ units has $d_l d_{l-1} + d_l$ parameters. Use ReLU inside, raw outputs at the end, and a loss that takes logits. Train with zero_grad, forward, loss, backward and step, watch a validation curve, and start the weights at random. Compare with simpler models before you keep the network.

## Further reading

Free books, documentation and papers are listed in [resources.md](resources.md).

## Practice

- [Notebook](notebook.ipynb): the same ideas on invented wind turbine data, with a regression network and a multi-label network.

  | Lesson section | Notebook section |
  |---|---|
  | 1 to 3. Neurons, hidden layers, collapse | 1. A network by hand, 2. Why the activation |
  | 4 to 6. Shapes, activations, tensors | 3. Shapes and counting, 4. Activations, 5. Tensors |
  | 7 and 8. Losses and training | 6. Losses, 7. Training a regression network, 8. Several labels |
  | 9 and 10. Starting weights, limits | 9. Equal starting weights, 10. A small table, 11. Outside the data |

- [Exercises](exercises/problems.md) (with [solutions](exercises/solutions.md)): ten problems, easy to harder.
- [Assignment](assignment.md): map where the wireless signal reaches in a warehouse and pass a checker.

---

[← Previous: Review and Project](../../machine-learning/review-and-project/README.md) | [Next: Backpropagation →](../backpropagation/README.md)
