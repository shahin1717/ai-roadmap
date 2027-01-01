# Paper: A simple framework for contrastive learning of visual representations (SimCLR)

Ting Chen, Simon Kornblith, Mohammad Norouzi and Geoffrey Hinton, ICML 2020. [Free copy from the proceedings](https://proceedings.mlr.press/v119/chen20j.html). Back to the [topic](README.md).

## The problem

Labelled images are costly. Earlier ways of learning from unlabelled images either generated pixels, which takes a lot of computation, or relied on hand-designed pretext tasks, which may limit what the features can be used for. Contrastive methods looked promising but often needed special network designs or a **memory bank** of stored outputs.

## The idea

SimCLR uses four ordinary parts and needs no memory bank.

1. **Augmentations.** Each image in the batch is changed twice at random: a random crop resized to full size (with random mirroring), a colour distortion and a Gaussian blur.
2. **Encoder.** A ResNet turns each view into a feature vector $h$.
3. **Projection head.** A small network with one hidden layer maps $h$ to a vector $z$ with 128 numbers.
4. **Loss.** NT-Xent asks each view to pick its partner among all the other views. With $N$ images in the batch, the other $2(N - 1)$ views are the negatives.

After training, the head is thrown away and $h$ is used. Batches were large, from 256 to 8192 images, and trained with the LARS optimizer. With the work spread over many processors, the authors computed batch-normalization statistics over all of them together, so that the network could not use statistics of one device as a hint for finding the partner.

## What they showed

- **The combination of augmentations matters.** Cropping together with colour distortion stood out. Two crops of one picture tend to have the same colour histogram, so without colour distortion the network can match them by colour alone.
- **Strength differs by setting.** Stronger colour distortion raised the linear-probe accuracy of SimCLR on ImageNet, while it did not help supervised training in the same way. A stronger policy found by searching with labels (AutoAugment) did no better for SimCLR than cropping with strong colour distortion.
- **The head helps.** A nonlinear head beat a linear one by about 3 points and no head by more than 10. Yet the layer before the head, $h$, was better for classification than $z$, by more than 10 points. The authors conjecture that the loss removes information from $z$, such as colour or orientation, that a later task can use.
- **Large batches matter most for short training.** With more epochs the gap between batch sizes shrank or vanished.
- **Accuracy.** With a linear probe on ImageNet, SimCLR reached 69.3% top-1 with a ResNet-50 and 76.5% with a network four times as wide, which matched a supervised ResNet-50.
- **Few labels.** Fine-tuned on 1% of the ImageNet labels, a ResNet-50 pretrained with SimCLR reached 75.5% top-5, against 48.4% for a ResNet-50 trained on those labels alone.
- **Transfer.** On 12 other image datasets, the widest SimCLR network, fine-tuned, was better than the supervised one on 5, worse on 2 and statistically tied on 5.

## How to read it

The headline numbers come from very large training runs on specialised hardware, and the best ones use a network much wider than the baseline it is compared with. The lessons that carry over to small projects are the ones about the design: choose augmentations for what the features should ignore, compute the loss on $z$ but keep $h$ for later, and expect the method to be sensitive to batch size and training length.

## What changed since

- Methods such as BYOL and SimSiam train without negative pairs, using other safeguards against collapse.
- Masked autoencoders learn from hidden patches instead of from pairs of views.
- Projection heads have become a common part of methods that compare views.

[Section 5 of the lesson](README.md#5-contrastive-learning) builds NT-Xent and a small SimCLR-style training loop.
