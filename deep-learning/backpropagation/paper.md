# Paper: Learning representations by back-propagating errors

David E. Rumelhart, Geoffrey E. Hinton and Ronald J. Williams, *Nature* 323, 533 to 536, 1986. A copy is [on Hinton's page](https://www.cs.toronto.edu/~hinton/absps/naturebp.pdf). Back to the [topic](README.md).

## The problem

A network whose inputs connect straight to its outputs was easy to train: for each output unit you know what it should have said, so you know which way to change its weights. Such a network cannot solve many tasks. Adding **hidden units** between input and output helps, but the training data never says what a hidden unit should output, so there was no obvious error to correct.

## The idea

Give every unit a smooth activation (the paper uses the sigmoid) and define one number for the whole network's error: half the sum of squared differences between outputs and desired outputs, over all training cases. A smooth network has a derivative of that error with respect to every weight.

The derivatives come from two passes. The forward pass computes the units layer by layer. The backward pass starts from the difference at the outputs and applies the chain rule downwards: a unit's share of the error is the sum, over the units it feeds, of their shares times the connecting weights, multiplied by the slope of its own activation. Each weight's derivative is then the share of the unit it enters times the output of the unit it leaves. This is [section 4](README.md#4-a-whole-batch-at-once) of the lesson written one unit at a time.

The authors add up the derivatives over all training cases, take a gradient descent step, and add a fraction of the previous step (**momentum**). They start from small random weights so that hidden units do not stay identical.

## What they showed

- Mirror symmetry is the task of saying whether a row of six on/off inputs reads the same from both ends. The network solved it with two hidden units, and the weights it found can be read: opposite positions got equal weights with opposite signs, so a symmetric input cancels out.
- For family trees, two invented families with the same shape were described by facts such as who is whose aunt. A network with several hidden layers, trained on 100 of the 104 facts, answered the four it had not seen. Some hidden units had come to stand for properties nobody had told it about, such as generation and branch of the family.
- For networks with loops, the authors noted that a network run for several time steps can be unrolled into a layered one whose weights are shared between layers.

The family trees show what the title means: the hidden layers learned useful **representations** of the input. The authors also state limits. Gradient descent may stop in a local minimum, though they rarely saw this matter, and they did not regard the procedure as a plausible model of how brains learn.

## What changed since

The backward pass is still the one in every deep learning library. Reverse-mode differentiation had been described before 1986, and the paper itself notes that others had found variants independently. The survey by Baydin and coauthors in [resources.md](resources.md) traces that history. The paper's contribution was to show a wide audience that the method lets hidden layers learn.

Several details have changed. Classifiers usually use softmax with cross-entropy instead of squared error, hidden layers mostly use ReLU and its relatives, updates use mini-batches, and nobody derives the backward pass of each new network by hand. The unrolling trick is now called backpropagation through time and returns in [recurrent networks](../recurrent-networks/README.md).
