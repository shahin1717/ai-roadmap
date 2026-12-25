# Paper: Dropout: a simple way to prevent neural networks from overfitting

Nitish Srivastava, Geoffrey Hinton, Alex Krizhevsky, Ilya Sutskever and Ruslan Salakhutdinov, Journal of Machine Learning Research 15, 2014. [Free copy from the journal](https://jmlr.org/papers/v15/srivastava14a.html). Back to the [topic](README.md).

## The problem

A large network with little data learns accidents of its training set. Averaging the predictions of many different networks helps against that, but training many large networks, and then running all of them for every prediction, costs too much.

## The idea

During training, remove units at random: each hidden or input unit is kept with some probability $p$, separately for every example. Each mask defines a smaller "thinned" network. A network with $n$ droppable units has $2^n$ of them, all sharing weights, and training with dropout trains a random sample of them.

At test time nothing is removed. Instead, the outgoing weights of each unit are multiplied by $p$, so that the next layer receives, on average, what it received during training. This single pass stands in for the average over all the thinned networks. It is an approximation.

The paper explains the effect this way: a unit cannot rely on any particular other unit being present, so it has to learn something useful on its own. The authors call the failure that dropout prevents **co-adaptation**, and they draw a comparison with sexual reproduction, which mixes genes and so favours genes that work in many combinations.

## What they showed

- On handwritten digits (MNIST), a standard network from earlier work had 1.60% test error. Dropout networks with ReLU units reached 1.25%, and 1.06% once the length of each unit's incoming weight vector was also capped (**max-norm**). Larger networks went below 1%.
- With convolutional networks on colour images, error on CIFAR-10 fell from 14.98% to 14.32% with dropout in the fully connected layers only, and to 12.61% with dropout in all layers.
- It helped on speech too, and much less on a text task.
- On a small genetics data set, a Bayesian neural network, which weighs its many models by how well they fit, still did better than dropout. Dropout did better than the other networks and simpler models compared there.
- **Data size matters.** On subsets of MNIST with 100 or 500 examples, dropout gave no improvement. The gain grew with more data and then shrank again.
- Averaging the predictions of about 50 random masks did as well as the single scaled pass, which suggests that the shortcut is a fair one.

## Practical advice in the paper

Keep hidden units with a probability near 0.5 and inputs with a probability near 0.8. Use layers wider than you would otherwise, a learning rate 10 to 100 times higher, high momentum and the max-norm limit. Expect training to take two to three times longer. The paper also found that multiplying units by random Gaussian noise, instead of zeros and ones, works about as well.

## What changed since

- **Which way $p$ points.** The paper's $p$ is the probability of keeping a unit. PyTorch's `p` is the probability of dropping it.
- **When the scaling happens.** The usual form today is inverted dropout, which divides by the keep probability during training, so test time needs no change. The paper mentions this variant.
- **How much it is used.** Normalization layers and data augmentation now do part of this work, especially in convolutional networks, where dropout is used less than before. It remains common in fully connected heads and in transformers.
- The advice about very high learning rates and momentum belongs to plain SGD of that time. With Adam and AdamW, do not copy it without testing.

[Section 4 of the lesson](README.md#4-dropout) works through the method by hand and in code.
