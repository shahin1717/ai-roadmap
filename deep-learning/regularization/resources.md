# Resources: Regularization

Titles, authors, chapter pointers, and free links only. Back to the [topic](README.md).

## Read

| Source | Where to look | Covers |
|---|---|---|
| Zhang, Lipton, Li and Smola, *Dive into Deep Learning* | [4.5: generalization in deep learning](https://d2l.ai/chapter_multilayer-perceptrons/generalization-deep.html), [4.6: dropout](https://d2l.ai/chapter_multilayer-perceptrons/dropout.html), [7.3: normalization layers](https://d2l.ai/chapter_convolutional-modern/batch-norm.html), [20.1: image augmentation](https://d2l.ai/chapter_computer-vision/image-augmentation.html) | Random labels, double descent, early stopping, dropout, normalization and augmentation, with code |
| Goodfellow, Bengio and Courville, *Deep Learning* ([free online](https://www.deeplearningbook.org/contents/regularization.html)) | Chapter 7: 7.4 (augmentation), 7.5 (noise), 7.8 (early stopping), 7.12 (dropout). Batch normalization is [8.7.1](https://www.deeplearningbook.org/contents/optimization.html) | The theory behind this topic |
| Prince, *Understanding Deep Learning* ([free from the author](https://udlbook.github.io/udlbook/)) | Chapter 9 (regularization) and the batch normalization part of chapter 11 | Penalties, implicit regularization, ensembles and augmentation |
| Stanford CS231n course notes | [Setting up the data and the model](https://cs231n.github.io/neural-networks-2/), the section on regularization | A short practical view of dropout |

## Papers

- Zhang, Bengio, Hardt, Recht and Vinyals (2016), [Understanding deep learning requires rethinking generalization](https://arxiv.org/abs/1611.03530). Networks fit random labels.
- Belkin, Hsu, Ma and Mandal (2018), [Reconciling modern machine learning practice and the bias-variance trade-off](https://arxiv.org/abs/1812.11118). Double descent.
- Nakkiran and others (2019), [Deep double descent](https://arxiv.org/abs/1912.02292), and Nakkiran, Venkat, Kakade and Ma (2020), [Optimal regularization can mitigate double descent](https://arxiv.org/abs/2003.01897).
- Hinton and others (2012), [Improving neural networks by preventing co-adaptation of feature detectors](https://arxiv.org/abs/1207.0580). The first dropout paper.
- Srivastava, Hinton, Krizhevsky, Sutskever and Salakhutdinov (2014), [Dropout: a simple way to prevent neural networks from overfitting](https://jmlr.org/papers/v15/srivastava14a.html). Summarised in [paper.md](paper.md).
- Ioffe and Szegedy (2015), [Batch normalization](https://arxiv.org/abs/1502.03167).
- Santurkar, Tsipras, Ilyas and Madry (2018), [How does batch normalization help optimization?](https://arxiv.org/abs/1805.11604)
- Ba, Kiros and Hinton (2016), [Layer normalization](https://arxiv.org/abs/1607.06450).
- Wu and He (2018), [Group normalization](https://arxiv.org/abs/1803.08494).
- Zhang and Sennrich (2019), [Root mean square layer normalization](https://arxiv.org/abs/1910.07467).
- Loshchilov and Hutter (2017), [Decoupled weight decay regularization](https://arxiv.org/abs/1711.05101).
- Szegedy and others (2015), [Rethinking the Inception architecture](https://arxiv.org/abs/1512.00567). Introduces label smoothing.
- Müller, Kornblith and Hinton (2019), [When does label smoothing help?](https://arxiv.org/abs/1906.02629)
- Zhang, Cisse, Dauphin and Lopez-Paz (2017), [mixup: beyond empirical risk minimization](https://arxiv.org/abs/1710.09412).

## Look up

- PyTorch: [`nn.Dropout`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Dropout.html), [`nn.BatchNorm1d`](https://docs.pytorch.org/docs/stable/generated/torch.nn.BatchNorm1d.html) (read the notes on momentum and variance), [`nn.LayerNorm`](https://docs.pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html), [`nn.GroupNorm`](https://docs.pytorch.org/docs/stable/generated/torch.nn.GroupNorm.html) and [`nn.RMSNorm`](https://docs.pytorch.org/docs/stable/generated/torch.nn.RMSNorm.html).
- PyTorch: [`CrossEntropyLoss`](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) (the `label_smoothing` argument) and [`AdamW`](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html).
- torchvision: [transforms](https://docs.pytorch.org/vision/stable/transforms.html), ready-made augmentations for images.
- Keras: [`BatchNormalization`](https://keras.io/api/layers/normalization_layers/batch_normalization/), where `momentum` is the share of the old running value.

## Where this topic is used later

- [Convolutional networks](../convolutional-networks/README.md)
- [CNN architectures and transfer learning](../cnn-architectures-and-transfer-learning/README.md)
- [Augmentation and self-supervised learning](../augmentation-and-self-supervised-learning/README.md)
- [Transformers](../transformers/README.md)
