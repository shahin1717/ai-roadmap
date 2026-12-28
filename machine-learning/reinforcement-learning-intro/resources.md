# Resources: Reinforcement Learning Intro

Titles, authors, chapter pointers, and free links only.

## Read

| Source | Where to look | Covers |
|---|---|---|
| Sutton and Barto, *Reinforcement Learning: An Introduction*, 2nd ed. ([free from the authors](http://incompleteideas.net/book/the-book-2nd.html)) | Ch. 2 (bandits), 3 (decision processes, values), 4 (dynamic programming), 6 (TD, SARSA, Q-learning; Example 6.6 compares the last two on a cliff walk), 9 and 11 (approximation, divergence), 13 (policy gradients), 17.4 (designing rewards) | Almost all of this topic, in more depth |
| Szepesvári, *Algorithms for Reinforcement Learning* ([free from the author](https://sites.ualberta.ca/~szepesva/rlbook.html)) | Ch. 2 (Markov decision processes), 3 (value prediction), 4 (control) | A short, more mathematical account |
| Lattimore and Szepesvári, *Bandit Algorithms* ([free PDF](https://tor-lattimore.com/downloads/book/book.pdf)) | Ch. 4 (stochastic bandits and regret), 7 (the upper confidence bound algorithm) | Regret and UCB with proofs |
| OpenAI, *Spinning Up in Deep RL* | [Key concepts](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html) and [policy optimization](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html) | The same vocabulary, then policy gradients derived step by step |

## Watch

- David Silver, [lectures on reinforcement learning](https://davidstarsilver.wordpress.com/teaching/): slides and videos.

## Papers

- Watkins and Dayan, [Q-learning](https://www.gatsby.ucl.ac.uk/~dayan/papers/cjch.pdf) (1992): the convergence proof.
- Auer, Cesa-Bianchi and Fischer, [Finite-time analysis of the multiarmed bandit problem](https://homes.di.unimi.it/~cesabian/Pubblicazioni/ml-02.pdf) (2002): UCB1.
- Ng, Harada and Russell, [Policy invariance under reward transformations](https://ai.stanford.edu/~ang/papers/shaping-icml99.pdf) (1999): potential-based shaping.
- Pardo, Tavakoli, Levdik and Kormushev, [Time limits in reinforcement learning](https://arxiv.org/abs/1712.00378) (2018): terminated against truncated.
- Amodei and co-authors, [Concrete problems in AI safety](https://arxiv.org/abs/1606.06565) (2016): reward hacking and safe exploration.
- Henderson and co-authors, [Deep reinforcement learning that matters](https://arxiv.org/abs/1709.06560) (2018): how much results depend on seeds and details.

## Look up

- Gymnasium documentation: [basic usage](https://gymnasium.farama.org/introduction/basic_usage/) and [handling time limits](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/).
- Google DeepMind, [Specification gaming: the flip side of AI ingenuity](https://deepmind.google/blog/specification-gaming-the-flip-side-of-ai-ingenuity/): examples of rewards that were exploited.

## Where this topic is used later

- [Neural network basics](../../deep-learning/neural-network-basics/README.md)
- [Alignment and responsible AI](../../deep-learning/alignment-and-responsible-ai/README.md)
