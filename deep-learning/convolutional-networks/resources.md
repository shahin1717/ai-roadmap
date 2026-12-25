# Resources: Convolutional Networks

Titles, authors, chapter pointers, and free links only.

## Read

| Source | Where to look | Covers |
|---|---|---|
| Zhang, Lipton, Li and Smola, *Dive into Deep Learning* ([free online](https://d2l.ai/chapter_convolutional-neural-networks/index.html)) | 6.1 to 6.6 (from fully connected layers to LeNet), [20.10](https://d2l.ai/chapter_computer-vision/transposed-conv.html) (transposed convolution) | Most of this topic, with code |
| Prince, *Understanding Deep Learning* ([free from the author](https://udlbook.github.io/udlbook/)) | Chapter 10 (convolutional networks) | Equivariance, channels, receptive fields, up- and downsampling |
| Goodfellow, Bengio and Courville, *Deep Learning* ([free online](https://www.deeplearningbook.org/contents/convnets.html)) | 9.1 to 9.5 | Why convolution and pooling help, and the variants of the operation |
| Stanford CS231n course notes ([free online](https://cs231n.github.io/convolutional-networks/)) | Convolutional layer, pooling layer, layer patterns | Shape arithmetic and common layouts |
| Dumoulin and Visin, [*A guide to convolution arithmetic for deep learning*](https://arxiv.org/abs/1603.07285) | The whole report | Every combination of padding and stride, also for transposed convolution; the [animations](https://github.com/vdumoulin/conv_arithmetic) are by the first author |

## Go deeper

- Araujo, Norris and Sim, [*Computing receptive fields of convolutional neural networks*](https://distill.pub/2019/computing-receptive-fields/).
- Luo, Li, Urtasun and Zemel, [*Understanding the effective receptive field in deep convolutional neural networks*](https://arxiv.org/abs/1701.04128).
- Odena, Dumoulin and Olah, [*Deconvolution and checkerboard artifacts*](https://distill.pub/2016/deconv-checkerboard/).
- Lin, Chen and Yan, [*Network in network*](https://arxiv.org/abs/1312.4400): 1 by 1 convolutions and global average pooling.
- Yu and Koltun, [*Multi-scale context aggregation by dilated convolutions*](https://arxiv.org/abs/1511.07122).
- Howard and coauthors, [*MobileNets*](https://arxiv.org/abs/1704.04861): depthwise separable convolutions.
- Azulay and Weiss, [*Why do deep convolutional networks generalize so poorly to small image transformations?*](https://arxiv.org/abs/1805.12177)
- Zhang, [*Making convolutional networks shift-invariant again*](https://arxiv.org/abs/1904.11486).
- Zeiler and Fergus, [*Visualizing and understanding convolutional networks*](https://arxiv.org/abs/1311.2901).
- Olah, Mordvintsev and Schubert, [*Feature visualization*](https://distill.pub/2017/feature-visualization/).

## The paper

LeCun, Bottou, Bengio and Haffner, *Gradient-based learning applied to document recognition*, Proceedings of the IEEE 86(11), 1998: [publication page](https://leon.bottou.org/papers/lecun-98h) and [PDF from a coauthor](https://leon.bottou.org/publications/pdf/ieee-1998.pdf). Our summary is in [paper.md](paper.md).

## Look up

- PyTorch: [`Conv1d`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv1d.html), [`Conv2d`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html), [`ConvTranspose2d`](https://docs.pytorch.org/docs/stable/generated/torch.nn.ConvTranspose2d.html), [`MaxPool2d`](https://docs.pytorch.org/docs/stable/generated/torch.nn.MaxPool2d.html), [`AdaptiveAvgPool2d`](https://docs.pytorch.org/docs/stable/generated/torch.nn.AdaptiveAvgPool2d.html) and [`interpolate`](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.interpolate.html).
- NumPy: [`correlate`](https://numpy.org/doc/stable/reference/generated/numpy.correlate.html) and [`sliding_window_view`](https://numpy.org/doc/stable/reference/generated/numpy.lib.stride_tricks.sliding_window_view.html).

## Where this topic is used later

- [CNN architectures and transfer learning](../cnn-architectures-and-transfer-learning/README.md)
- [Detection, segmentation and pose](../detection-segmentation-and-pose/README.md)
- [Vision transformers and multimodal](../vision-transformers-and-multimodal/README.md)
- [Generative models](../generative-models/README.md)
