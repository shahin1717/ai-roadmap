# Resources: Augmentation and Self-Supervised Learning

Titles, authors, chapter pointers, and free links only. Back to the [topic](README.md).

## Read

| Source | Where to look | Covers |
|---|---|---|
| Zhang, Lipton, Li and Smola, *Dive into Deep Learning* | [20.1: image augmentation](https://d2l.ai/chapter_computer-vision/image-augmentation.html), [20.2: fine-tuning](https://d2l.ai/chapter_computer-vision/fine-tuning.html), [18.8: BERT](https://d2l.ai/chapter_natural-language-processing-pretraining/bert.html) | Augmentation and transfer with code, and masked language modelling |
| Goodfellow, Bengio and Courville, *Deep Learning* ([free online](https://www.deeplearningbook.org/)) | [Chapter 7](https://www.deeplearningbook.org/contents/regularization.html): 7.4 (augmentation), 7.6 (semi-supervised learning). [Chapter 15](https://www.deeplearningbook.org/contents/representation.html): representation learning | Why unlabelled data can help |
| Prince, *Understanding Deep Learning* ([free from the author](https://udlbook.github.io/udlbook/)) | Chapter 9 (regularization) | Augmentation and transfer among other ways to generalise |
| Lilian Weng, Lil'Log | [Self-supervised representation learning](https://lilianweng.github.io/posts/2019-11-10-self-supervised/) and [Contrastive representation learning](https://lilianweng.github.io/posts/2021-05-31-contrastive/) | Long surveys with the formulas |
| Balestriero and others, *A Cookbook of Self-Supervised Learning* | [arXiv 2304.12210](https://arxiv.org/abs/2304.12210) | Practical advice on the main families of methods |

## Papers

Augmentation:

- DeVries and Taylor (2017), [Improved regularization of convolutional neural networks with Cutout](https://arxiv.org/abs/1708.04552).
- Zhong, Zheng, Kang, Li and Yang (2017), [Random erasing data augmentation](https://arxiv.org/abs/1708.04896).
- Yun and others (2019), [CutMix](https://arxiv.org/abs/1905.04899).
- Cubuk, Zoph, Shlens and Le (2019), [RandAugment](https://arxiv.org/abs/1909.13719).
- Azulay and Weiss (2018), [Why do deep convolutional networks generalize so poorly to small image transformations?](https://arxiv.org/abs/1805.12177)
- Wei and Zou (2019), [EDA: easy data augmentation for text classification](https://arxiv.org/abs/1901.11196).
- Sennrich, Haddow and Birch (2015), [Improving neural machine translation models with monolingual data](https://arxiv.org/abs/1511.06709). Back-translation.
- Park and others (2019), [SpecAugment](https://arxiv.org/abs/1904.08779), for speech.

Pretext tasks:

- Gidaris, Singh and Komodakis (2018), [Unsupervised representation learning by predicting image rotations](https://arxiv.org/abs/1803.07728).
- Zhang, Isola and Efros (2016), [Colorful image colorization](https://arxiv.org/abs/1603.08511).
- Noroozi and Favaro (2016), [Unsupervised learning of visual representations by solving jigsaw puzzles](https://arxiv.org/abs/1603.09246).
- Kolesnikov, Zhai and Beyer (2019), [Revisiting self-supervised visual representation learning](https://arxiv.org/abs/1901.09005).

Contrastive and related methods:

- van den Oord, Li and Vinyals (2018), [Representation learning with contrastive predictive coding](https://arxiv.org/abs/1807.03748). The InfoNCE loss.
- Chen, Kornblith, Norouzi and Hinton (2020), [A simple framework for contrastive learning of visual representations](https://proceedings.mlr.press/v119/chen20j.html). Summarised in [paper.md](paper.md).
- He, Fan, Wu, Xie and Girshick (2019), [Momentum contrast](https://arxiv.org/abs/1911.05722) (MoCo).
- Wang and Isola (2020), [Understanding contrastive representation learning through alignment and uniformity on the hypersphere](https://arxiv.org/abs/2005.10242).
- Grill and others (2020), [Bootstrap your own latent](https://arxiv.org/abs/2006.07733) (BYOL).
- Chen and He (2020), [Exploring simple Siamese representation learning](https://arxiv.org/abs/2011.10566) (SimSiam).
- Caron and others (2021), [Emerging properties in self-supervised vision transformers](https://arxiv.org/abs/2104.14294) (DINO).
- Zbontar, Jing, Misra, LeCun and Deny (2021), [Barlow Twins](https://arxiv.org/abs/2103.03230).
- Bardes, Ponce and LeCun (2021), [VICReg](https://arxiv.org/abs/2105.04906).
- Oquab and others (2023), [DINOv2: learning robust visual features without supervision](https://arxiv.org/abs/2304.07193).

Masking and semi-supervised learning:

- He and others (2021), [Masked autoencoders are scalable vision learners](https://arxiv.org/abs/2111.06377).
- Devlin, Chang, Lee and Toutanova (2018), [BERT](https://arxiv.org/abs/1810.04805).
- Sohn and others (2020), [FixMatch](https://arxiv.org/abs/2001.07685).

## Look up

- torchvision: [transforms](https://docs.pytorch.org/vision/stable/transforms.html), [`CutMix`](https://docs.pytorch.org/vision/stable/generated/torchvision.transforms.v2.CutMix.html), [`RandAugment`](https://docs.pytorch.org/vision/stable/generated/torchvision.transforms.v2.RandAugment.html) and the [CutMix and MixUp example](https://docs.pytorch.org/vision/stable/auto_examples/transforms/plot_cutmix_mixup.html).
- PyTorch: [`affine_grid`](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.affine_grid.html), [`grid_sample`](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.grid_sample.html), [`cross_entropy`](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.cross_entropy.html), [data loading](https://docs.pytorch.org/docs/stable/data.html) and [reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html).

## Where this topic is used later

- [Pretrained language models](../pretrained-language-models/README.md)
- [Vision transformers and multimodal models](../vision-transformers-and-multimodal/README.md)
- [Generative models](../generative-models/README.md)
