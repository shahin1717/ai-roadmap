# Paper: Understanding the difficulty of training deep feedforward neural networks

Xavier Glorot and Yoshua Bengio, AISTATS 2010. [Free copy from the publisher](https://proceedings.mlr.press/v9/glorot10a.html). Back to the [topic](README.md).

## The problem

In 2010 deep networks were hard to train from random weights, and the successful ones relied on extra steps such as training one layer at a time first. The authors asked a plainer question: what goes wrong when you use ordinary gradient descent from a random start?

## The idea

Watch the network while it trains. They recorded the activations and gradients of every layer in dense networks with up to five hidden layers of a thousand units each, using sigmoid, tanh and softsign (like tanh, with gentler tails) activations.

Then they asked what a good start must do. Treating each layer as linear near zero, the spread of the signal going forward stays the same if (inputs of the layer) times (variance of a weight) equals 1. The spread of the gradient going backward stays the same if (outputs of the layer) times (variance of a weight) equals 1. Both cannot hold when a layer changes width, so they took the compromise $`2/(n_{in}+n_{out})`$, drawn from a uniform distribution with range $`\sqrt{6/(n_{in}+n_{out})}`$. This is what we now call Xavier or Glorot initialization. [Section 2 of the lesson](README.md#2-initialization-keep-the-signal-alive) derives the forward half.

## What they showed

- With sigmoid units, the top hidden layer was pushed to 0, where the sigmoid is flat, early in training. It recovered slowly or not at all, which produced long plateaus.
- With tanh and the usual initialization of the time, the layers saturated one after another, starting from the first. The authors reported that they could not yet explain why.
- The usual initialization was a uniform range of $`1/\sqrt{n_{in}}`$. It multiplies the variance by about one third per layer, so the gradients shrank on the way back. The new rule kept them of similar size across layers.
- On four image tasks, tanh networks with the new rule had lower test error than with the old one. The gain was large on a synthetic set of shapes (from 27.2% to 15.6%) and small on handwritten digits (1.76% to 1.64%).
- The cross-entropy loss showed fewer flat plateaus than the squared error for classification.

## What changed since

ReLU became the common activation. It breaks the assumption of being linear near zero, and He and others added the factor of 2 that repays the half it removes. Normalization layers and residual connections later made networks much less sensitive to the starting scale.

The "usual initialization" that the paper improved on, a uniform range of $`1/\sqrt{n_{in}}`$, is what `nn.Linear` still does by default. PyTorch offers the paper's rule as `nn.init.xavier_uniform_`.

Their diagnostic is still in use too: printing the size of the activations and gradients per layer is a good first step when a deep network refuses to learn.
