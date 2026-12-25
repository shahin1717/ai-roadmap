# Resources: Optimization

Titles, authors, chapter pointers, and free links only.

## Read

| Source | Where to look | Covers |
|---|---|---|
| Zhang, Lipton, Li and Smola, *Dive into Deep Learning* | [4.4: numerical stability and initialization](https://d2l.ai/chapter_multilayer-perceptrons/numerical-stability-and-init.html), [9.2: stochastic and minibatch gradient descent](https://d2l.ai/chapter_optimization/minibatch-sgd.html), [9.7: schedules](https://d2l.ai/chapter_optimization/lr-scheduler.html) | Initialization, batch size, schedules and warm-up, with code |
| Goodfellow, Bengio and Courville, *Deep Learning* ([free online](https://www.deeplearningbook.org/contents/optimization.html)) | Chapter 8: 8.2 (challenges), 8.3 to 8.5 (algorithms and initialization), 8.6 (second-order methods) | The theory behind this topic |
| Prince, *Understanding Deep Learning* ([free from the author](https://udlbook.github.io/udlbook/)) | Chapters 6 and 7 (training, then gradients and initialization) | A careful second derivation of He initialization |
| Stanford CS231n course notes | [Setting up the data and the model](https://cs231n.github.io/neural-networks-2/), [learning and evaluation](https://cs231n.github.io/neural-networks-3/) | Sanity checks, the update-to-weight ratio, reading curves |
| Andrej Karpathy | [A recipe for training neural networks](https://karpathy.github.io/2019/04/25/recipe/) | A practical debugging routine |
| Google Research and others | [Deep learning tuning playbook](https://github.com/google-research/tuning_playbook) | Choosing optimizer, batch size and schedules by experiment |

## Papers

- Glorot and Bengio (2010), [Understanding the difficulty of training deep feedforward neural networks](https://proceedings.mlr.press/v9/glorot10a.html). Xavier initialization; summarised in [paper.md](paper.md).
- He, Zhang, Ren and Sun (2015), [Delving deep into rectifiers](https://arxiv.org/abs/1502.01852). Initialization for ReLU.
- Kingma and Ba (2014), [Adam: a method for stochastic optimization](https://arxiv.org/abs/1412.6980).
- Loshchilov and Hutter (2017), [Decoupled weight decay regularization](https://arxiv.org/abs/1711.05101). AdamW.
- Smith (2015), [Cyclical learning rates for training neural networks](https://arxiv.org/abs/1506.01186). Includes the learning-rate range test.
- Goyal and others (2017), [Accurate, large minibatch SGD](https://arxiv.org/abs/1706.02677). The linear scaling rule with warm-up.
- Shallue and others (2018), [Measuring the effects of data parallelism on neural network training](https://arxiv.org/abs/1811.03600). How much batch size effects differ between problems.
- McCandlish and others (2018), [An empirical model of large-batch training](https://arxiv.org/abs/1812.06162). When a bigger batch stops helping.
- Choi and others (2019), [On empirical comparisons of optimizers for deep learning](https://arxiv.org/abs/1910.05446). How much the tuning protocol affects which optimizer wins.
- Dauphin and others (2014), [Identifying and attacking the saddle point problem](https://arxiv.org/abs/1406.2572).
- Dinh, Pascanu, Bengio and Bengio (2017), [Sharp minima can generalize for deep nets](https://arxiv.org/abs/1703.04933). A caution about "flat minima generalize better".
- Pascanu, Mikolov and Bengio (2012), [On the difficulty of training recurrent neural networks](https://arxiv.org/abs/1211.5063). Gradient clipping.
- Micikevicius and others (2017), [Mixed precision training](https://arxiv.org/abs/1710.03740).

## Look up

- PyTorch: [`torch.optim`](https://docs.pytorch.org/docs/stable/optim.html) (optimizers, parameter groups, schedulers), [`SGD`](https://docs.pytorch.org/docs/stable/generated/torch.optim.SGD.html) (read the note on momentum) and [`AdamW`](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html).
- PyTorch: [`torch.nn.init`](https://docs.pytorch.org/docs/stable/nn.init.html), [`nn.Linear`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html), [`torch.utils.data`](https://docs.pytorch.org/docs/stable/data.html) and [`clip_grad_norm_`](https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html).
- PyTorch: [automatic mixed precision](https://docs.pytorch.org/docs/stable/amp.html), [examples with scaling, clipping and accumulation](https://docs.pytorch.org/docs/stable/notes/amp_examples.html), [reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html) and [saving and loading models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html).

## Where this topic is used later

- [Regularization](../regularization/README.md)
- [Convolutional networks](../convolutional-networks/README.md)
- [Recurrent networks](../recurrent-networks/README.md)
- [Transformers](../transformers/README.md)
