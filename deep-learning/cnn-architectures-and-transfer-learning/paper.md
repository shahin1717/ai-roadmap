# Paper: Deep Residual Learning for Image Recognition

Kaiming He, Xiangyu Zhang, Shaoqing Ren and Jian Sun, CVPR 2016 (arXiv 2015). [arXiv 1512.03385](https://arxiv.org/abs/1512.03385). Back to the [topic](README.md).

## The problem

By 2015, adding layers had been one of the main ways to improve image recognition, and initialization and batch normalization made networks of a few tens of layers trainable. The authors asked whether adding more layers is enough, and found that it is not. Beyond some depth a plain stack of convolutions gets a higher error on the **training** data than a shallower one. Their first figure shows this on CIFAR-10 with 20 and 56 layers.

Overfitting cannot explain a higher training error. A deeper network could also do at least as well by construction: copy the shallower one and let the extra layers pass their input through. The optimizer does not find such a solution. The authors call this the **degradation** problem.

## The idea

Let a few layers learn a correction to their input. If the wanted mapping is $H(x)$, the layers learn $F(x) = H(x) - x$, and the block outputs $F(x) + x$. When the best thing to do is nearly nothing, pushing weights toward zero is easier than learning an identity through non-linear layers.

The addition is a **shortcut connection** with no parameters. When the shape changes, the paper compares padding the shortcut with zeros against a 1 by 1 projection; projections help a little, and the authors conclude they are not essential to fixing degradation. For the deeper networks they use a **bottleneck** block (1 by 1, 3 by 3, 1 by 1) to keep the cost down.

Shortcuts were not new. The paper discusses earlier work, including highway networks, published around the same time, whose shortcuts are gated by learned weights.

## What they showed

On ImageNet, with 18 and 34 layers (top-1 error, 10-crop validation):

| Layers | Plain | Residual |
|---|---|---|
| 18 | 27.94% | 27.88% |
| 34 | 28.54% | 25.03% |

The plain network gets worse with depth and the residual one gets better. At 18 layers the two end close together, and the residual one converges faster.

Going to 50, 101 and 152 layers kept improving the results. The 152-layer network needs fewer multiply-adds (11.3 billion) than VGG-19 (19.6 billion). An ensemble of residual networks reached 3.57% top-5 error on the ImageNet test set and won the 2015 classification competition. On CIFAR-10 they also trained a network with 1202 layers; it fitted the training data but tested worse than the 110-layer one, which they attribute to overfitting. Replacing VGG-16 with ResNet-101 inside an object detector improved the COCO detection score by 28% in relative terms.

The authors also looked at why plain networks struggle. With batch normalization the signals and gradients in their plain networks kept healthy sizes, so they argue that vanishing gradients are unlikely to be the cause. They conjecture that deep plain networks converge very slowly, and leave the question open.

## What changed since

- The same authors studied the shortcut further and moved the normalization and ReLU **before** the weights (**pre-activation**), which keeps the shortcut a clean identity and made a 1001-layer CIFAR network train well ([Identity Mappings](https://arxiv.org/abs/1603.05027)).
- Many libraries build the bottleneck with the stride in the 3 by 3 convolution, a variant often called ResNet-50 V1.5.
- Residual connections spread far beyond image classification. Every standard [transformer](../transformers/README.md) block uses them.
- [ConvNeXt](https://arxiv.org/abs/2201.03545) showed that a ResNet updated with newer training recipes and design choices stays competitive with vision transformers.
