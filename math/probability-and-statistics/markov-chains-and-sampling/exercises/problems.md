# Exercises: Markov Chains and Sampling

Eleven problems, easy to harder. Do the first ten on paper (a calculator is fine, and the [notebook](../notebook.ipynb) only to check), then do the last one in code. Worked answers are in [solutions.md](solutions.md). Give each problem a real attempt before you open them.

Back to the [topic](../README.md).

## Markov chains

**1. A study habit.** Each day a learner either practises or skips. After a day of practice she practises again with probability $0.7$. After a skipped day she practises with probability $0.2$.

- (a) Write the transition matrix.
- (b) She practised today. What is the probability that she practises the day after tomorrow?
- (c) Find the stationary distribution. What share of days does she practise in the long run?
- (d) Does $\pi$ satisfy detailed balance?

**2. A delivery robot.** At each step a robot is at the dock (D), in the hallway (H) or in an office (O). The rows of its transition matrix, in the order D, H, O, are $(0.2, 0.8, 0)$, $(0.1, 0.5, 0.4)$ and $(0.3, 0, 0.7)$.

- (a) Is the chain irreducible? Is it aperiodic?
- (b) Find the stationary distribution by hand.
- (c) Does it satisfy detailed balance?
- (d) In the long run, what fraction of steps are a move from the office straight to the dock?

**3. Classify three chains.** For each, say whether it is irreducible and aperiodic, find all stationary distributions, and say whether $`\mu_t`$ converges from every start.

- (a) Three states visited in a fixed cycle: 1 to 2 to 3 to 1.
- (b) States 1 and 3 are never left. From state 2 the chain goes to 1 or to 3 with probability $0.5$ each.
- (c) From state 1 the chain stays with probability $0.5$ and moves to state 2 otherwise. State 2 is never left.

## Monte Carlo and distributions

**4. Slow requests.** In $2500$ simulated requests, $300$ took longer than one second.

- (a) Estimate the probability of a slow request and its standard error.
- (b) Give an approximate $`95\%`$ interval.
- (c) How many simulations would bring the standard error down to $`0.002`$?
- (d) For an event of probability $0.001$ and $2500$ simulations, how large is the standard error as a fraction of the probability?

**5. Right, wrong or abstain.** A classifier answers $20$ independent questions. Each answer is correct with probability $0.8$, wrong with probability $0.15$, and an abstention otherwise.

- (a) Find the probability that all $20$ answers are correct.
- (b) Find the mean and variance of the number of wrong answers, and the covariance of the numbers of correct and wrong answers.
- (c) The score is correct minus wrong. Find its mean and variance.
- (d) Name one realistic reason the multinomial model could fail here.

**6. Temperature and fan speed.** A server's temperature (in degrees) and fan speed (in rpm) are modelled as a bivariate Gaussian with means $60$ and $2000$, standard deviations $5$ and $200$, and correlation $0.6$.

- (a) Write the mean vector and covariance matrix.
- (b) The temperature is $70$. What is the distribution of the fan speed now?
- (c) Compare $P(\text{speed} \gt 2500)$ with and without that temperature reading.
- (d) Find the Cholesky factor $L$ and the sample produced by $z = (1, -0.5)$.

## Sampling methods

**7. A sloping density.** You want samples from $`f(x) = 1.5\,(1 - x^2)`$ on $[0, 1]$.

- (a) For a $\text{Uniform}(0, 1)$ proposal, find the smallest $M$ and the acceptance rate.
- (b) About how many proposals do you need for $600$ accepted values?
- (c) Apply the rule to the pairs $(x, u) = (0.6, 0.5)$ and $(0.9, 0.3)$.
- (d) A colleague proposes $\text{Uniform}(0, 2)$ and another $\text{Uniform}(0, 0.5)$. Judge both.

**8. Retries.** The number of retries $X$ of a request is $0, 1, 2, 3$ with probabilities $0.7, 0.2, 0.08, 0.02$. You sample from the uniform proposal on the four values and get $3, 0, 3, 1, 2$.

- (a) Find the weight of each draw.
- (b) Estimate $E[X]$ with plain importance weights and with self-normalised weights. The exact value is $0.42$.
- (c) Find the effective sample size.
- (d) For estimating $P(X = 3)$, compare the variance of one term under plain Monte Carlo and under the uniform proposal.

**9. Metropolis-Hastings on three states.** The target is proportional to $h = (1, 2, 3)$ on states $1, 2, 3$, arranged in a circle. From any state the proposal moves clockwise ($`1 \to 2 \to 3 \to 1`$) with probability $2/3$ and anticlockwise with probability $1/3$.

- (a) Find the six acceptance probabilities.
- (b) Write the transition matrix of the resulting chain.
- (c) Check detailed balance with $\pi = (1/6, 1/3, 1/2)$.
- (d) Harder: a friend leaves the $q$ terms out of the ratio. Find the stationary distribution of the friend's chain. Is it the target?

**10. Gibbs on a small table.** For a request, $X = 1$ if it hit a cache and $Y = 1$ if it was fast, with joint probabilities $p(0,0) = 0.3$, $p(0,1) = 0.1$, $p(1,0) = 0.2$, $p(1,1) = 0.4$, written as $p(x, y)$.

- (a) Find the four full conditional probabilities $P(X = 1 \mid Y = y)$ and $P(Y = 1 \mid X = x)$.
- (b) One sweep draws $Y$ from its conditional given $X$, then a new $X$ given that $Y$. Write the transition matrix of $X$ from sweep to sweep.
- (c) Find its stationary distribution and compare it with the marginal of $X$.
- (d) What would go wrong if $p(0,1) = p(1,0) = 0$ and $`p(0,0) = p(1,1) = 0.5`$?

## Code

**11. A rare long wait.** Ten independent jobs each take an $\text{Exp}(1)$ time. You want $P(S \gt 25)$, where $S$ is their total.

- (a) Find the exact value with `scipy.stats.gamma`.
- (b) Estimate it with plain Monte Carlo from $100000$ totals.
- (c) Use importance sampling: draw the job times from an exponential with rate $0.4$. Show that the weight of one set of ten is $0.4^{-10} e^{-0.6 S}$, and report the estimate and its standard error.
- (d) Try rate $2.5$ instead. Explain what you see.
