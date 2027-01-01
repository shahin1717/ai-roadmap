# Resources: CNN Architectures and Transfer Learning

Everything here is free to read online.

## Books and course notes

- Aston Zhang, Zachary Lipton, Mu Li and Alexander Smola, *Dive into Deep Learning*: the chapter [Modern Convolutional Neural Networks](https://d2l.ai/chapter_convolutional-modern/index.html) walks through AlexNet, VGG, Inception and ResNet with code, and the section [Fine-Tuning](https://d2l.ai/chapter_computer-vision/fine-tuning.html) covers reuse.
- Ian Goodfellow, Yoshua Bengio and Aaron Courville, *Deep Learning*, [chapter 15, Representation Learning](https://www.deeplearningbook.org/contents/representation.html): section 15.2 on transfer learning and domain adaptation.
- Stanford CS231n notes, [Transfer Learning](https://cs231n.github.io/transfer-learning/): short rules of thumb for choosing a strategy.
- Stanford CS231n notes, [Convolutional Networks](https://cs231n.github.io/convolutional-networks/): layer patterns and memory arithmetic for the classic networks.

## Documentation and tutorials

- PyTorch, [Transfer Learning for Computer Vision Tutorial](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html). It downloads a dataset and pretrained weights.
- torchvision, [Models and pre-trained weights](https://docs.pytorch.org/vision/stable/models.html): the model builders, the weights enums and their preprocessing.

## Architecture papers

- Alex Krizhevsky, Ilya Sutskever and Geoffrey Hinton, [ImageNet Classification with Deep Convolutional Neural Networks](https://proceedings.neurips.cc/paper_files/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html) (AlexNet).
- Karen Simonyan and Andrew Zisserman, [Very Deep Convolutional Networks for Large-Scale Image Recognition](https://arxiv.org/abs/1409.1556) (VGG).
- Christian Szegedy and coauthors, [Going Deeper with Convolutions](https://arxiv.org/abs/1409.4842) (GoogLeNet, Inception).
- Kaiming He, Xiangyu Zhang, Shaoqing Ren and Jian Sun, [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385) (ResNet), summarised in [paper.md](paper.md).
- The same authors, [Identity Mappings in Deep Residual Networks](https://arxiv.org/abs/1603.05027): where to put the activation so that the shortcut is a clean identity.
- Andrew Howard and coauthors, [MobileNets](https://arxiv.org/abs/1704.04861).
- Mingxing Tan and Quoc Le, [EfficientNet](https://arxiv.org/abs/1905.11946).
- Zhuang Liu and coauthors, [A ConvNet for the 2020s](https://arxiv.org/abs/2201.03545) (ConvNeXt).

## Transfer and shift

- Jason Yosinski, Jeff Clune, Yoshua Bengio and Hod Lipson, [How transferable are features in deep neural networks?](https://arxiv.org/abs/1411.1792)
- Ananya Kumar and coauthors, [Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution](https://arxiv.org/abs/2202.10054).
- Zirui Wang, Zihang Dai, Barnabás Póczos and Jaime Carbonell, [Characterizing and Avoiding Negative Transfer](https://arxiv.org/abs/1811.09751).
- Yanghao Li and coauthors, [Revisiting Batch Normalization For Practical Domain Adaptation](https://arxiv.org/abs/1603.04779) (AdaBN).
- Yaroslav Ganin and coauthors, [Domain-Adversarial Training of Neural Networks](https://arxiv.org/abs/1505.07818).
