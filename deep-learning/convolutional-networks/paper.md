# Paper: Gradient-Based Learning Applied to Document Recognition

Yann LeCun, Léon Bottou, Yoshua Bengio and Patrick Haffner, Proceedings of the IEEE, 1998. [PDF from a coauthor](https://leon.bottou.org/publications/pdf/ieee-1998.pdf). Back to the [topic](README.md).

The paper is long. This note covers mainly its sections on convolutional networks and on the digit experiments.

## The problem

To read a handwritten digit, the usual system of the time had two parts. A person designed a **feature extractor** that turned the image into a short list of numbers, and a trainable classifier worked on that list. Accuracy depended on how good the hand design was, and the design had to be redone for each new task. The authors argue that with more data and faster computers, the features can be learned from the pixels by gradient descent too.

Feeding pixels into a fully connected network is one way to try. The paper gives the objections that section 2 of our lesson illustrates: a large number of weights, no built-in tolerance to shifted or distorted characters, and no use of the fact that neighbouring pixels belong together.

## The idea

Build what you know about images into the architecture:

- each unit looks at a small **local** patch;
- all units of a feature map **share** their weights, so a detector useful in one place is applied everywhere;
- **subsampling** layers lower the resolution, because the rough position of a feature matters more than the exact one.

The idea of local, shared weights was older than this paper, which cites earlier work including Fukushima's Neocognitron and the authors' own networks from the years before. The paper's network, **LeNet-5**, stacks convolution and subsampling layers so that the maps shrink while their number grows (6, then 16), and ends in layers of 120 and 84 units and one output per class. It has about 340000 connections but only about 60000 trainable parameters, thanks to the sharing. The whole network is trained end to end with backpropagation.

## What they showed

The experiments use a set of handwritten digits that the authors assembled from data of NIST, the US standards institute, and called **MNIST**, with 60000 training images and 10000 test images in the experiments. Test error rates, as reported:

| Method | Error |
|---|---|
| linear classifier on pixels | 12% |
| nearest neighbours on pixels | 5.0% |
| fully connected, one hidden layer of 300 | 4.7% |
| support vector machine, degree 4 polynomial | 1.1% |
| LeNet-5 | 0.95% |
| LeNet-5 with distorted copies added to training | 0.8% |
| three combined LeNet-4 networks, with distortions | 0.7% |

The authors put the uncertainty of these rates at about 0.1 percentage points, so the smallest gaps should not be read as rankings. They also compare computing time and memory, where the convolutional networks do well against the methods of similar accuracy.

The second half of the paper goes beyond single characters. It proposes **graph transformer networks**, a way to train all the modules of a document reading system together, and describes a system for reading bank checks built this way that was in commercial use.

## What changed since

The layout is still recognizable, and most parts have been replaced:

| In the paper | Common today |
|---|---|
| a scaled tanh non-linearity | ReLU and its relatives |
| subsampling: each 2 by 2 window summed, times a learned factor, plus a bias, then squashed | max pooling or strided convolution |
| each second-stage map sees a chosen subset of first-stage maps | every filter sees every input channel (or groups) |
| distance-based output units with hand-drawn targets | a linear layer with softmax cross-entropy |
| a stochastic second-order method | mini-batch SGD or Adam |

The larger change is scale. Much bigger networks of this family, trained on GPUs with far more data, took over image recognition from 2012 on. See [CNN architectures and transfer learning](../cnn-architectures-and-transfer-learning/README.md).
