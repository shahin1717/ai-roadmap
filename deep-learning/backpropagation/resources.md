# Resources: Backpropagation

Titles, authors, chapter pointers, and free links only.

## Read

| Source | Where to look | Covers |
|---|---|---|
| Zhang, Lipton, Li and Smola, *Dive into Deep Learning* ([free online](https://d2l.ai/)) | [Backpropagation](https://d2l.ai/chapter_multilayer-perceptrons/backprop.html), [numerical stability and initialization](https://d2l.ai/chapter_multilayer-perceptrons/numerical-stability-and-init.html), [automatic differentiation](https://d2l.ai/chapter_preliminaries/autograd.html) | Graphs, vanishing and exploding gradients, autograd |
| Goodfellow, Bengio and Courville, *Deep Learning* ([free from the authors](https://www.deeplearningbook.org/)) | [Section 6.5, back-propagation and other differentiation algorithms](https://www.deeplearningbook.org/contents/mlp.html) | A general and more formal treatment |
| Prince, *Understanding Deep Learning* ([free from the author](https://udlbook.github.io/udlbook/)) | Chapter 7, gradients and initialization, with its notebooks | Backward pass and why starting weights matter |
| Rumelhart, Hinton and Williams, "Learning representations by back-propagating errors", *Nature* 323, 533 to 536, 1986 ([copy on Hinton's page](https://www.cs.toronto.edu/~hinton/absps/naturebp.pdf)) | Four pages | The paper that made the method widely known; see [paper.md](paper.md) |
| Baydin, Pearlmutter, Radul and Siskind, "Automatic differentiation in machine learning: a survey" ([arXiv](https://arxiv.org/abs/1502.05767)) | Sections on reverse mode and its history | Forward and reverse mode, cost, earlier inventors |

## Look up

- PyTorch notes: [autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html) (graph, saved tensors, in-place operations, gradients at kinks).
- PyTorch reference: [`torch.autograd.gradcheck`](https://docs.pytorch.org/docs/stable/generated/torch.autograd.gradcheck.gradcheck.html), a ready-made numerical check. Give it 64-bit inputs.
- PyTorch tutorial: [automatic differentiation with `torch.autograd`](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html).

## Try

- Andrej Karpathy, [micrograd](https://github.com/karpathy/micrograd): a well-known small scalar autograd engine. The engine in this lesson is written differently; comparing the two designs is a good exercise.

## Where this topic is used later

- [Optimization](../optimization/README.md)
- [Regularization](../regularization/README.md)
- [Convolutional networks](../convolutional-networks/README.md)
- [Recurrent networks](../recurrent-networks/README.md)
