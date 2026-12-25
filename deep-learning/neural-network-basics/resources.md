# Resources: Neural Network Basics

Titles, authors, chapter pointers, and free links only.

## Read

| Source | Where to look | Covers |
|---|---|---|
| Zhang, Lipton, Li and Smola, *Dive into Deep Learning* ([free online](https://d2l.ai/)) | [4.1 multilayer perceptrons](https://d2l.ai/chapter_multilayer-perceptrons/mlp.html), [3.1 softmax regression](https://d2l.ai/chapter_linear-classification/softmax-regression.html), [chapter 5 on computation](https://d2l.ai/chapter_builders-guide/index.html) | Hidden layers and activations, classification losses, modules and parameters in PyTorch |
| Goodfellow, Bengio and Courville, *Deep Learning* ([free from the authors](https://www.deeplearningbook.org/)) | [Chapter 6](https://www.deeplearningbook.org/contents/mlp.html): 6.1 (a problem one linear model cannot solve), 6.2 (losses and output units), 6.3 (hidden units), 6.4 (architecture and universal approximation) | A deeper and more mathematical account of this topic |
| Prince, *Understanding Deep Learning* ([free from the author](https://udlbook.github.io/udlbook/)) | Chapters 3 (shallow networks), 4 (deep networks) and 5 (loss functions) | Pictures of how ReLU networks fold and join straight pieces |

## Look up

- PyTorch: [Learn the Basics](https://docs.pytorch.org/tutorials/beginner/basics/intro.html), a short tour from tensors to a training loop.
- PyTorch reference: [tensors](https://docs.pytorch.org/docs/stable/tensors.html), [`nn.Module`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html), [`nn.Linear`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html) (shapes and default initialization), [`nn.CrossEntropyLoss`](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) and [`nn.BCEWithLogitsLoss`](https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html).
- NumPy: [broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html), which explains how a bias vector is added to every row of a batch.
- scikit-learn user guide: [neural network models](https://scikit-learn.org/stable/modules/neural_networks_supervised.html), a ready-made MLP with the same `fit` and `predict` interface as earlier models.

## Papers

- Glorot, Bordes and Bengio, *Deep Sparse Rectifier Neural Networks*, 2011 ([PMLR](https://proceedings.mlr.press/v15/glorot11a.html)): why ReLU units help to train deeper networks.
- Hendrycks and Gimpel, *Gaussian Error Linear Units (GELUs)*, 2016 ([arXiv](https://arxiv.org/abs/1606.08415)).
- Clevert, Unterthiner and Hochreiter, *Fast and Accurate Deep Network Learning by Exponential Linear Units (ELUs)*, 2015 ([arXiv](https://arxiv.org/abs/1511.07289)).
- Telgarsky, *Benefits of Depth in Neural Networks*, 2016 ([arXiv](https://arxiv.org/abs/1602.04485)): functions that deep networks compute far more cheaply than shallow ones.

## Try

- [TensorFlow Playground](https://playground.tensorflow.org/): add neurons and layers in the browser and watch the decision region change.

## Where this topic is used later

- [Backpropagation](../backpropagation/README.md): how `loss.backward()` works.
- [Optimization](../optimization/README.md): mini-batches, initialization and learning rates.
- [Regularization](../regularization/README.md): keeping large networks from overfitting.
- [Convolutional networks](../convolutional-networks/README.md): layers made for images.
