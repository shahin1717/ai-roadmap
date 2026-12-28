# Reinforcement Learning Intro

**Course:** [Machine Learning](../README.md) · **Hands-on:** [notebook.ipynb](notebook.ipynb) · **Practice:** [exercises](exercises/problems.md), [assignment](assignment.md)

You look after a small fishing pond. Fishing today fills your basket, but a pond that is fished too hard can empty for good, and leaving it alone pays nothing until later. Nobody hands you a table of correct decisions. You only see what happens after each choice, and you have to work out how to act. Reinforcement learning is the study of programs that learn in that situation.

## Learning goals

By the end of this topic you can:

- name the state, action and reward of a problem, and say when reinforcement learning is the wrong tool;
- estimate action values from rewards and compare greedy, epsilon-greedy and UCB choices by their regret;
- compute returns and state values of a small Markov decision process by hand;
- solve a known model with policy iteration and value iteration, and say why value iteration converges;
- learn from experience with TD(0), Q-learning and SARSA, and tell on-policy from off-policy;
- evaluate a learned policy honestly and catch a badly chosen reward or a mishandled episode end.

## Prerequisites

- [Markov chains](../../math/probability-and-statistics/markov-chains-and-sampling/README.md#1-markov-chains-and-transition-matrices) and [Monte Carlo estimation](../../math/probability-and-statistics/markov-chains-and-sampling/README.md#5-monte-carlo-estimation).
- [Expected value](../../math/probability-and-statistics/expectation-variance-and-covariance/README.md#1-expected-value-the-balance-point) and the [standard error](../../math/probability-and-statistics/hypothesis-testing-and-confidence-intervals/README.md#1-samples-statistics-and-standard-error) of a noisy result.
- [Kinds of learning](../what-is-machine-learning/README.md#5-learning-without-given-answers) and honest evaluation from [KNN and Model Evaluation](../knn-and-model-evaluation/README.md).
- [Gradient descent](../../math/calculus-and-optimization/gradient-descent-and-its-variants/README.md#1-gradient-descent-walk-downhill), for the last section. Python 3.10 or newer with NumPy and Matplotlib.

## Outline

The setting: [the problem](#1-what-makes-a-problem-reinforcement-learning), [bandits](#2-bandits-learning-which-action-pays), [decision processes and values](#3-decision-processes-returns-and-values). Known model: [planning](#4-best-values-policy-iteration-and-value-iteration). Unknown model: [TD(0) and Q-learning](#5-when-the-model-is-unknown), [SARSA](#6-sarsa-learning-about-what-you-really-do). Practice: [settings and evaluation](#7-settings-and-honest-evaluation), [rewards and episode ends](#8-two-traps-rewards-and-episode-ends), [beyond tables](#9-beyond-tables). Then a [mini-project](#mini-project-the-charcoal-stall).

> [!NOTE]
> **Concept ownership.** This topic teaches bandits, Markov decision processes, value iteration, Q-learning and a first look at policy ideas. Markov chains and Monte Carlo are recapped and linked.

| Left for later | Where |
|---|---|
| Neural networks, the usual way to get past tables | [Neural Network Basics](../../deep-learning/neural-network-basics/README.md) |
| Learning from human preferences for language models | [Alignment and Responsible AI](../../deep-learning/alignment-and-responsible-ai/README.md) |

## Key intuition

| Word | Meaning | On the pond |
|---|---|---|
| agent | the program that decides | you |
| state $s$ | what the agent knows before deciding | `plenty` or `scarce` |
| action $a$ | a choice the agent can make | `fish` or `rest` |
| reward $r$ | a number received after an action | baskets of fish |
| policy $\pi$ | a rule that picks an action in each state | "rest when scarce" |
| episode | one run from a start to an end | until the pond empties |

All the data and every number on this page is invented. Run the code blocks in order in one Python session.

### 1. What makes a problem reinforcement learning

The agent and the environment take turns. At time $t$ the agent sees the state $`s_t`$ and picks an action $`a_t`$. The environment answers with a reward $`r_{t+1}`$ and the next state $`s_{t+1}`$.

```mermaid
flowchart LR
    A[Agent] -- action --> E[Environment]
    E -- "next state and reward" --> A
```

Three things set this apart from [supervised learning](../what-is-machine-learning/README.md#4-supervised-learning-classes-and-numbers):

- **Actions change what you see next.** Fish hard and tomorrow's pond is different. The data the agent learns from depends on how it behaves.
- **Reward can be delayed.** Resting pays nothing today. Its benefit shows up in later catches, and the agent has to connect the two.
- **No correct answer is given.** A catch of 1 basket says what that action produced, and nothing about what the other one would have produced.

Many tasks do not need this. A house price estimate changes nothing about the house, so ordinary regression fits. If you already know exactly how the environment behaves and it is small, you can compute the best policy without learning (section 4). If a mistake is expensive and there is no safe place to practise, trial and error is a bad idea. And if a simple rule already works, keep it.

**Check yourself:** (1) Is sorting mail into spam and not spam a reinforcement learning problem? (2) Name a state, an action and a reward for a thermostat.

<details><summary>Answers</summary>

(1) Normally not: each message has a right answer and your choice does not change the next message. (2) For example: the room temperature; heating on or off; a penalty for being far from the wanted temperature plus a penalty for energy used.
</details>

### 2. Bandits: learning which action pays

Start with the simplest case, where there is no state: every decision faces the same situation. A dance school has four flyer designs. Each person who gets a flyer books a trial class (reward 1) or does not (reward 0), and the booking rate of each design is unknown. This is a **multi-armed bandit**, named after a row of slot machines; each design is an **arm**.

The **action value** of an arm is its expected reward, and the natural estimate $Q(a)$ is the average reward seen so far. You do not need to store past rewards. With $N(a)$ pulls counted, including the new one,

```math
Q(a) \leftarrow Q(a) + \frac{1}{N(a)}\big(r - Q(a)\big).
```

*By hand.* One flyer gets the rewards 1, 0, 0, 1. The estimate goes $1$, then $1 + \frac12(0 - 1) = 0.5$, then $0.5 + \frac13(0 - 0.5) = 0.333$, then $0.333 + \frac14(1 - 0.333) = 0.5$, which is 2 bookings in 4.

Picking the arm with the best estimate is called **exploiting**. Trying another arm to learn more about it is **exploring**. Three ways to balance them:

- **greedy:** always the best estimate, ties broken at random;
- **epsilon-greedy:** with probability $\varepsilon$ a random arm, otherwise greedy;
- **UCB** (upper confidence bound): pick the arm with the largest estimate plus a bonus that is large for arms tried rarely (untried arms go first, and the classic rule, UCB1, has $c = \sqrt 2$),

```math
a_t = \arg\max_a \left[ Q(a) + c \sqrt{\frac{\ln t}{N(a)}} \right].
```

**Regret** is the reward you lose by not knowing the best arm: add up, over all pulls, the best true rate minus the rate of the arm you chose. Only a simulation knows the true rates, so only there can you measure it. One run depends on luck, so the code plays 200 independent runs at once.

```python
import numpy as np

rates = np.array([0.30, 0.45, 0.60, 0.50])      # true booking rates, hidden from the agent


def argmax_ties(scores, rng):
    return np.argmax(scores + 1e-9 * rng.random(scores.shape), axis=1)


def play(eps=0.0, c=None, steps=10_000, runs=200, seed=0):
    rng = np.random.default_rng(seed)
    Q, N = np.zeros((runs, 4)), np.zeros((runs, 4))         # one row per independent run
    rows, regret = np.arange(runs), np.zeros((steps, runs))
    for t in range(steps):
        if c is None:                                       # greedy or epsilon-greedy
            explore = rng.random(runs) < eps
            a = np.where(explore, rng.integers(0, 4, runs), argmax_ties(Q, rng))
        else:                                               # UCB
            bonus = np.where(N > 0, c * np.sqrt(np.log(t + 1) / np.maximum(N, 1)), np.inf)
            a = argmax_ties(Q + bonus, rng)
        r = rng.random(runs) < rates[a]
        N[rows, a] += 1
        Q[rows, a] += (r - Q[rows, a]) / N[rows, a]
        regret[t] = rates.max() - rates[a]
    return regret.cumsum(axis=0)


for name, setting in [("greedy", {}), ("epsilon 0.1", dict(eps=0.1)),
                      ("UCB c=1.41", dict(c=2**0.5)), ("UCB c=0.5", dict(c=0.5))]:
    regret = play(**setting)
    low, high = np.quantile(regret[-1], [0.1, 0.9])
    print(f"{name:12s} regret after 2000: {regret[1999].mean():5.1f}  "
          f"after 10000: {regret[-1].mean():6.1f}  (80% of runs: {low:.0f} to {high:.0f})")
```

```text
greedy       regret after 2000: 218.6  after 10000: 1092.6  (80% of runs: 0 to 3000)
epsilon 0.1  regret after 2000:  53.4  after 10000:  167.9  (80% of runs: 136 to 204)
UCB c=1.41   regret after 2000:  97.3  after 10000:  203.3  (80% of runs: 168 to 238)
UCB c=0.5    regret after 2000:  29.0  after 10000:   40.0  (80% of runs: 20 to 56)
```

![Two panels of regret against number of pulls. Left: greedy climbs in a straight line with a very wide band while the other three stay low. Right, without greedy: epsilon 0.1 climbs steadily and both UCB curves flatten, the one with c 1.41 ending highest of the three and the one with c 0.5 far lowest.](assets/bandit-regret.png)

*Lines are averages over 200 runs and the bands hold 80% of them.*

Greedy is a gamble: some runs happen to start on the best arm and lose nothing, others settle on a poor arm and never leave. Epsilon-greedy finds the best arm but keeps paying for random pulls, so its regret keeps growing in a straight line. UCB explores less as evidence piles up, and its curve flattens. It is not automatically better: at these lengths, UCB1 loses to $\varepsilon = 0.1$, and a smaller bonus does much better here. $\varepsilon$ and $c$ are [hyperparameters](../regularization-and-hyperparameter-tuning/README.md).

**Check yourself:** (1) With $\varepsilon = 0.1$ and four arms, what is the largest long-run share of pulls on the best arm? (2) Why can greedy have zero regret in some runs and 3000 in others?

<details><summary>Answers</summary>

(1) $0.9 + 0.1/4 = 0.925$: a random pull still hits the best arm a quarter of the time. (2) Which arm first earns a reward is luck. Greedy then stays with it for good: its average remains above zero, and every other estimate is still 0.
</details>

### 3. Decision processes, returns and values

Now actions change the state. A **Markov decision process** (MDP) has states, actions, probabilities $P(s' \mid s, a)$ of the next state $s'$, rewards, and a discount $\gamma$. As in a [Markov chain](../../math/probability-and-statistics/markov-chains-and-sampling/README.md#1-markov-chains-and-transition-matrices), the next state depends only on the present state (and now the action), not on the earlier history. The whole pond fits in one table:

| state | action | next state (probability) | reward |
|---|---|---|---|
| plenty | fish | plenty (0.5), scarce (0.5) | 4 |
| plenty | rest | plenty (1) | 0 |
| scarce | fish | scarce (0.5), empty (0.5) | 1 |
| scarce | rest | plenty (0.5), scarce (0.5) | 0 |

`empty` is a **terminal** state: the episode is over, no more reward arrives, and its value is 0. An episode is scored by its **return**, the sum of rewards with later ones shrunk by $\gamma$, a number from 0 to 1:

```math
G_t = r_{t+1} + \gamma\, r_{t+2} + \gamma^2 r_{t+3} + \dots = r_{t+1} + \gamma\, G_{t+1}.
```

*By hand, with $\gamma = 0.8$.* An episode goes: fish a plenty pond (4), rest a scarce one (0), fish plenty (4), fish scarce (1), empty. Work backwards from the end: $G_3 = 1$, $G_2 = 4 + 0.8 \times 1 = 4.8$, $G_1 = 0 + 0.8 \times 4.8 = 3.84$, and $G_0 = 4 + 0.8 \times 3.84 = 7.072$.

The **discount** says how much a later reward is worth now: at $0.8$, a basket three steps away counts as $0.8^3 \approx 0.51$ of a basket today. It also keeps endless sums finite: a reward of 1 at every step adds up to $1/(1-\gamma) = 5$.

A **policy** $\pi$ says which action to take in each state, or with what probability, written $\pi(a \mid s)$. Its **state value** is the expected return when you start in $s$ and follow it, $`V^\pi(s) = E[G_t \mid s_t = s]`$. The **action value** $Q^\pi(s, a)$ is the same, except that the first action is $a$, whatever the policy would have done. Values obey a rule that links each state to its neighbours. Derive it in three steps.

1. Split the return: $`G_t = r_{t+1} + \gamma G_{t+1}`$.
2. Take the expectation from state $s$: $`V^\pi(s) = E[r_{t+1}] + \gamma E[G_{t+1}]`$.
3. After landing in $s'$, the past no longer matters, so the expected rest of the return is $V^\pi(s')$. Average over the actions and next states.

The result is the **Bellman expectation equation**, with $R(s,a)$ the expected reward:

```math
V^\pi(s) = \sum_a \pi(a \mid s) \left[ R(s,a) + \gamma \sum_{s'} P(s' \mid s, a)\, V^\pi(s') \right].
```

The bracket is $Q^\pi(s,a)$. *By hand, for "always fish"* with $\gamma = 0.8$ and $V(\text{empty}) = 0$, writing $`V_p`$ and $`V_s`$ for plenty and scarce:

```math
V_p = 4 + 0.8\,(0.5\,V_p + 0.5\,V_s), \qquad V_s = 1 + 0.8\,(0.5\,V_s).
```

The second gives $`V_s = 1/0.6 = 1.667`$, and then the first gives $`V_p = 7.778`$. For the patient policy, *fish when plenty, rest when scarce*, the second equation becomes $`V_s = 0.8\,(0.5 V_p + 0.5 V_s)`$, so $`V_s = \tfrac23 V_p`$. Then $`V_p = 12`$ and $`V_s = 8`$. Patience is worth far more in both states, although resting pays nothing on the day.

Fixing a policy turns the MDP into a Markov chain with rewards, and the equations are linear: $`V = R_\pi + \gamma P_\pi V`$. So a computer can solve $(I - \gamma P_\pi) V = R_\pi$ directly.

**Check yourself:** (1) Under the patient policy, what is $Q(\text{plenty}, \text{rest})$? (2) What is $`G_0`$ of the episode above if $\gamma = 0$?

<details><summary>Answers</summary>

(1) $0 + 0.8 \times 12 = 9.6$, less than the 12 you get by fishing. (2) Just the first reward, 4.
</details>

### 4. Best values: policy iteration and value iteration

The **optimal value** $`V^*(s)`$ is the largest value any policy can reach from $s$. It satisfies the **Bellman optimality equation**, which takes the best action in place of the policy's average:

```math
V^*(s) = \max_a \left[ R(s,a) + \gamma \sum_{s'} P(s' \mid s, a)\, V^*(s') \right].
```

A policy that picks a maximising action in every state is optimal. The $\max$ makes the equations nonlinear, so we solve them by repetition.

**Policy iteration** alternates two moves: evaluate the current policy, then switch each state to the action that looks best with those values. From "always fish", with $V = (7.78, 1.67)$: in scarce, resting is worth $0.8 \times (0.5 \times 7.78 + 0.5 \times 1.67) = 3.78 > 1.67$, so switch. In plenty, resting is worth $0.8 \times 7.78 = 6.22 < 7.78$, so keep fishing. The new policy has $V = (12, 8)$ and no state wants to change, so it is optimal.

**Value iteration** skips the full evaluation. Start at $V = 0$ and apply the right-hand side of the optimality equation again and again. The first sweeps give $(4, 1)$, then $(6, 2)$: in plenty, $4 + 0.8 \times (0.5 \times 4 + 0.5 \times 1) = 6$; in scarce, resting gives $0.8 \times 2.5 = 2$ and beats fishing, $1.4$.

In code the model is an array `P[s, a, s2]` of probabilities and an array `R[s, a]` of expected rewards, with the empty state looping to itself at reward 0. The block evaluates policies by the linear system, runs value iteration, then policy iteration.

```python
P, R = np.zeros((3, 2, 3)), np.zeros((3, 2))
PLENTY, SCARCE, EMPTY = 0, 1, 2
FISH, REST = 0, 1
P[PLENTY, FISH], R[PLENTY, FISH] = [0.5, 0.5, 0.0], 4
P[PLENTY, REST] = [1.0, 0.0, 0.0]
P[SCARCE, FISH], R[SCARCE, FISH] = [0.0, 0.5, 0.5], 1
P[SCARCE, REST] = [0.5, 0.5, 0.0]
P[EMPTY, :] = [0.0, 0.0, 1.0]


def evaluate_policy(policy, gamma=0.8):
    rows = np.arange(3)
    P_pi, R_pi = P[rows, policy], R[rows, policy]       # a Markov chain and its rewards
    return np.linalg.solve(np.eye(3) - gamma * P_pi, R_pi)


V = np.zeros(3)
for sweep in range(1, 61):                              # value iteration
    V = (R + 0.8 * P @ V).max(axis=1)
    if sweep in (1, 2, 3, 20, 60):
        print(f"sweep {sweep:2d}: V = {V.round(4)}  largest error {np.abs(V - [12, 8, 0]).max():.4f}")

policy = np.array([FISH, FISH, FISH])                   # policy iteration
while True:
    V_pi = evaluate_policy(policy)
    print(f"policy {policy[:2]} (0 fish, 1 rest) has values {V_pi.round(3)}")
    better = (R + 0.8 * P @ V_pi).argmax(axis=1)
    if np.array_equal(better, policy):
        break
    policy = better
```

```text
sweep  1: V = [4. 1. 0.]  largest error 8.0000
sweep  2: V = [6. 2. 0.]  largest error 6.0000
sweep  3: V = [7.2 3.2 0. ]  largest error 4.8000
sweep 20: V = [11.8919  7.8919  0.    ]  largest error 0.1081
sweep 60: V = [12.  8.  0.]  largest error 0.0000
policy [0 0] (0 fish, 1 rest) has values [7.778 1.667 0.   ]
policy [0 1] (0 fish, 1 rest) has values [12.  8.  0.]
```

**Why value iteration converges.** Take any two value tables $V$ and $U$ and update both. For one action, the two results differ by $\gamma$ times an average of $V - U$ over next states, and an average cannot exceed the largest gap. Taking the best action on each side cannot widen it either. So one update shrinks the largest gap between two tables by a factor of at least $\gamma$. This makes the update a **contraction**. Choose $`U = V^*`$, which the update leaves unchanged: the error after $k$ sweeps is at most $\gamma^k$ times the starting error. This needs $\gamma < 1$.

**Check yourself:** (1) The starting error is 12. What does the bound promise after 3 sweeps? (2) Why must policy iteration stop on a finite MDP?

<details><summary>Answers</summary>

(1) $0.8^3 \times 12 = 6.14$; the actual error, 4.8, is within it. (2) There are finitely many policies and each change is an improvement, so none repeats.
</details>

### 5. When the model is unknown

Usually nobody gives you $P$ and $R$. You can only act and watch. **Monte Carlo** estimation plays whole episodes under a policy and [averages](../../math/probability-and-statistics/markov-chains-and-sampling/README.md#5-monte-carlo-estimation) the returns that followed each state.

**TD(0)** (temporal difference) does not wait for the episode to end. After one step from $s$ to $s'$ it nudges $V(s)$ towards $r + \gamma V(s')$, using its own current estimate of the next state:

```math
V(s) \leftarrow V(s) + \alpha\, \delta, \qquad \delta = r + \gamma V(s') - V(s).
```

$\delta$ is the **TD error** and $\alpha$ is the step size, or learning rate (the [gradient descent topic](../../math/calculus-and-optimization/gradient-descent-and-its-variants/README.md#2-the-learning-rate-and-its-limit) writes $\eta$). Using an estimate to update an estimate is called **bootstrapping**.

*By hand,* with $\alpha = 0.5$, all values 0 and the policy "always fish". Step 1, plenty to scarce with reward 4: $\delta = 4$, so $`V_p = 2`$. Step 2, scarce stays scarce with reward 1: $\delta = 1 + 0.8 \times 0 - 0 = 1$, so $`V_s = 0.5`$. Step 3, scarce to empty with reward 1: $\delta = 1 + 0 - 0.5 = 0.5$, so $`V_s = 0.75`$.

Over thousands of episodes, TD(0) and Monte Carlo both approach $(7.78, 1.67)$ without ever reading the model. After 100 episodes of one run in the [notebook](notebook.ipynb), they were still 0.5 to 0.7 away for plenty: these are noisy estimates.

To act without a model you need action values, because $Q(s,a)$ tells you what to do without asking where an action leads. **Q-learning** applies the TD idea to the optimality equation:

```math
Q(s,a) \leftarrow Q(s,a) + \alpha \left[ r + \gamma \max_{a'} Q(s',a') - Q(s,a) \right].
```

If $s'$ is terminal, the $\max$ term is dropped. The test bed is a yard. A robot carries feed from the barn `S` to the goat shed `G`, around a hedge `#` and past a duck pond `~`. Each move costs 1, reaching the shed pays 20, falling into the pond pays $-50$, and both end the episode. A move into the hedge or a fence leaves the robot where it is.

```text
......
.####.
......
S~~~~G
```

*By hand, two updates with $\alpha = 0.5$, $\gamma = 0.95$, all values 0.* The robot is just above the shed and moves down: the target is 20, so $Q$ becomes $10$. Later it stands one cell to the left of that square and moves right: the target is $-1 + 0.95 \times 10 = 8.5$, so $Q$ becomes $4.25$. The reward has started to travel backwards from the goal.

The code numbers the cells 0 to 23 and builds three arrays indexed by cell and move: next cell, reward and end flag. `learn` is the whole of Q-learning, plus two options used later: `wind`, the chance that a move is replaced by a random one, and `method="sarsa"`.

```python
YARD = "......" ".####." "......" "S~~~~G"                 # four rows of six cells
START = 18                                              # row 3, column 0
FREE = [i for i, c in enumerate(YARD) if c not in "#~G"]


def build_yard():
    nxt = np.zeros((24, 4), dtype=int)                  # next cell for each cell and move
    for s in range(24):
        for a, (dr, dc) in enumerate([(-1, 0), (1, 0), (0, -1), (0, 1)]):     # up down left right
            r, c = s // 6 + dr, s % 6 + dc
            ok = 0 <= r < 4 and 0 <= c < 6 and YARD[r * 6 + c] != "#"
            nxt[s, a] = r * 6 + c if ok else s          # bump: stay where you are
    lands_on = np.array(list(YARD))[nxt]
    rew = np.where(lands_on == "G", 20, np.where(lands_on == "~", -50, -1))
    return nxt, rew, (lands_on == "G") | (lands_on == "~")


def pick(q, eps, rng):
    if rng.random() < eps:
        return int(rng.integers(4))
    best = np.flatnonzero(q == q.max())                 # break ties at random
    return int(best[rng.integers(len(best))])


def learn(env, method="q", episodes=1000, alpha=0.2, eps=0.1, wind=0.0, seed=0, random_start=False):
    nxt, rew, end = env
    rng = np.random.default_rng(seed)
    Q, returns = np.zeros(rew.shape), []
    for episode in range(episodes):
        explore = eps(episode) if callable(eps) else eps
        s = int(rng.choice(FREE)) if random_start else START
        a, total = pick(Q[s], explore, rng), 0.0
        for t in range(100):                            # step limit
            move = int(rng.integers(4)) if rng.random() < wind else a
            s2, r, done = nxt[s, move], rew[s, move], end[s, move]
            if method == "sarsa":
                a2 = pick(Q[s2], explore, rng)          # the action that will really be taken
                future = Q[s2, a2]
            else:
                future = Q[s2].max()                    # the best action, taken or not
            Q[s, a] += alpha * (r + 0.95 * future * (not done) - Q[s, a])
            if method == "q":
                a2 = pick(Q[s2], explore, rng)
            s, a, total = s2, a2, total + r
            if done:
                break
        returns.append(total)
    return Q, np.array(returns)


yard = build_yard()
nxt, rew, end = yard
P_yard = np.eye(24)[nxt] * ~end[:, :, None]             # the yard as a model; no future after an end
Q_star = np.zeros((24, 4))
for sweep in range(100):
    Q_star = rew + 0.95 * P_yard @ Q_star.max(axis=1)
Q, _ = learn(yard, episodes=2000, alpha=0.5, eps=0.3, random_start=True)
right = sum(int(Q_star[s, Q[s].argmax()] >= Q_star[s].max() - 1e-9) for s in FREE)
print(f"cells where the learned greedy action is optimal: {right} of {len(FREE)}")
print(f"largest |Q - Q*|: {np.abs(Q - Q_star)[FREE].max():.3f}")
print(f"best value at the start: learned {Q[START].max():.3f}, value iteration {Q_star[START].max():.3f}")
```

```text
cells where the learned greedy action is optimal: 15 of 15
largest |Q - Q*|: 0.173
best value at the start: learned 9.404, value iteration 9.404
```

Starting episodes in random cells (**exploring starts**) makes sure every cell gets tried. With a table, enough visits to every state and action and a suitable step size, Q-learning reaches $`Q^*`$.

**Check yourself:** (1) Q-learning explores with random moves, so why is there a $\max$ in the target? (2) Which can learn on a task that never ends, Monte Carlo or TD(0)?

<details><summary>Answers</summary>

(1) The target describes acting greedily from $s'$ onwards, whatever the robot does next. (2) TD(0). Plain Monte Carlo needs a finished return.
</details>

### 6. SARSA: learning about what you really do

**SARSA** replaces $`\max_{a'} Q(s',a')`$ by $Q(s',a')$ for the action $a'$ that the agent will really take next. The name lists the five things used: $s, a, r, s', a'$. This makes SARSA **on-policy**: it learns the value of the policy it follows, random exploring moves included. Q-learning is **off-policy**: it learns about the greedy policy while behaving in a different way. In the yard the difference is visible. The [notebook](notebook.ipynb) trains both from the barn with $\alpha = 0.2$ and $\varepsilon = 0.1$ for 1000 episodes, over 20 seeds:

| Method | Mean return over the last 200 training episodes | Seeds whose greedy path has 7 moves | 11 moves |
|---|---|---|---|
| Q-learning | 4.67 | 20 | 0 |
| SARSA | 7.17 | 1 | 19 |

![Left: the yard with two paths from the barn to the shed; Q-learning walks the row next to the pond, SARSA goes over the top of the hedge. Right: return per episode during training, with SARSA settling above Q-learning.](assets/yard-paths.png)

*Lines are means over 20 seeds, smoothed over 50 episodes.*

Q-learning finds the shortest path, 7 moves along the edge of the pond, which is optimal **if you never slip**. While it is still exploring, one random move in ten sometimes tips it in. SARSA's values include those accidents, so in 19 of 20 seeds it takes the long way over the hedge: 4 moves longer, and it earns more during training. Neither is wrong. If exploration goes to zero over time, both approach the optimal values. If the robot must keep exploring while doing real work, SARSA's caution matters.

**Check yourself:** (1) With $\varepsilon = 0$, do the two updates differ? (2) Which of the two can learn from a log of moves made by someone else's policy?

<details><summary>Answers</summary>

(1) Apart from tie-breaking, no: the action taken next is the maximising one. (2) Q-learning, since its target does not depend on who chose the actions. The log still has to cover the states and actions that matter.
</details>

### 7. Settings and honest evaluation

Now make the yard **gusty**: with probability 0.1 a move is replaced by a random one (`wind=0.1`). Three settings matter: the step size $\alpha$, the exploration rate $\varepsilon$ (often lowered over time, an **exploration schedule**) and the discount $\gamma$. Since we built the yard, we can compute the exact value of each learned greedy policy at the start. The best possible is 1.60. After 2000 episodes, over 10 seeds (code in the [notebook](notebook.ipynb)):

| Setting | Median value | Worst seed | Mean return while training |
|---|---|---|---|
| $\alpha = 0.02$ | 1.55 | 1.08 | -5.51 |
| $\alpha = 0.1$ | 1.09 | -13.80 | 0.49 |
| $\alpha = 0.5$ | 0.93 | -22.06 | -2.30 |
| $\alpha = 0.1$, $\varepsilon$ falling from 0.5 to 0.01 | 1.09 | 0.68 | -1.28 |

![Three panels of the value of the greedy policy during training, ten seeds each. With step size 0.02 the seeds start low and then stay near the best value. With 0.1 most stay near 1 but a few drop far below zero for a while. With 0.5 such drops happen throughout.](assets/step-size-curves.png)

*One line per seed, measured every 100 episodes. The dotted line is the best possible value.*

With noise, a large step size keeps chasing the last few outcomes, and some seeds end with a bad policy. A small one averages better but learns slowly, so it scores badly during training. Lowering $\varepsilon$ over time rescued the worst seed here. One seed alone would not have shown how often a setting fails.

The discount is different: it is part of the question, so changing it can change the right answer. On the pond with $\gamma = 0.3$, "always fish" is worth $`V_p = 4.91`$ and $`V_s = 1.18`$. Resting a scarce pond is then worth only $0.3 \times (0.5 \times 4.91 + 0.5 \times 1.18) = 0.91$, so the best policy keeps fishing and in time empties the pond for good.

For an **honest report** of a learned policy, stop learning and exploring, and score it on fresh episodes with their own seed, or exactly if you have the model. Train with several seeds, new ones if you chose settings with the old ones, and give the same numbers for a random policy and a simple hand-written rule. The [mini-project](#mini-project-the-charcoal-stall) and the notebook's gusty yard do this.

**Check yourself:** (1) Why evaluate with $\varepsilon = 0$? (2) Why give two policies the same random gusts when you compare them?

<details><summary>Answers</summary>

(1) You want the quality of the policy you will deploy, not of its exploring moves. (2) A lucky or unlucky run of gusts hits all of them, so less of the difference between them is luck.
</details>

### 8. Two traps: rewards and episode ends

#### A reward that gets farmed

An agent maximises the number you give it, which may differ from what you meant. Suppose you "help" the robot with a checkpoint on the short path: 3 points whenever a move ends on it.

The [notebook](notebook.ipynb) runs it. Trained with the true reward, the greedy robot walks to the shed in 7 moves. Trained with the bonus, it walks to the checkpoint and then bumps the hedge above it forever, collecting $3 - 1 = 2$ each step. Value iteration, which needs no learning, does the same, so the learner did its job and the reward was wrong. Reward what you want, and judge the result by that (deliveries), not by the training reward. If you must add hints, **potential-based shaping** adds $\gamma \Phi(s') - \Phi(s)$ for some score $\Phi$ of states, with $\Phi = 0$ at terminal states; [Ng, Harada and Russell](resources.md) showed that this leaves the optimal policies unchanged.

#### Terminated or truncated

Episodes can end for two reasons. A **terminated** episode reached a real end, and no reward can follow. A **truncated** one was only cut off, usually by a step limit, and the future still exists. So the target keeps its $\gamma \max Q$ term after truncation and drops it after termination. Treating both as "done" is a common bug. Picture a reward of 1 forever with $\gamma = 0.9$, worth 10. If one update in five wrongly drops the future, the value settles where $V = 1 + 0.8 \times 0.9 V$, at 3.57.

The notebook runs this bug on the pond, with episodes cut after a fixed number of steps. With a limit of 5, the learned value of fishing a plenty pond drops from about 12 to about 8. With a limit of 2, a scarce pond is only ever seen on the last step, so resting it looks worthless and the learned policy flips to fishing it. The [Gymnasium](https://gymnasium.farama.org/) library, a common interface to environments, returns `terminated` and `truncated` separately from `step` for this reason.

**Check yourself:** (1) A game ends because the player has lost. Terminated or truncated? (2) Why does the bug not show when $\gamma = 0$?

<details><summary>Answers</summary>

(1) Terminated. (2) The future term is multiplied by zero anyway.
</details>

### 9. Beyond tables

A table has one entry per state and action. A yard has 24 cells; ten measurements with ten levels each already make $`10^{10}`$ states, most of them never visited. **Function approximation** replaces the table by a formula with a few weights, so that similar states share what is learned. The simplest is linear: $V(s) \approx w \cdot \phi(s)$, with features $\phi(s)$, updated by $w \leftarrow w + \alpha \delta \phi(s)$. This is called a **semi-gradient** step, because it ignores that the target also depends on $w$.

For example, take a random walk on positions $x = 0$ to $999$ that starts at 500, jumps up to 100 places either way and earns 1 if it leaves on the right. A table needs 1000 entries. With $\phi(x) = (1, x/1000)$, TD(0) learns just two weights, and in the [notebook](notebook.ipynb) it gets $V \approx 0.11, 0.49, 0.87$ at positions 100, 500 and 900, against exact values of 0.12, 0.50 and 0.88.

Approximation can also break things. Give the pond one feature, "how scarce it is": 1 for plenty and 2 for scarce, so $`V_p = w`$ and $`V_s = 2w`$. Then learn only from the step "plenty, reward 4, scarce", with $\gamma = 0.8$ and $\alpha = 0.1$:

```math
w \leftarrow w + 0.1\,(4 + 0.8 \times 2w - w) = 1.06\,w + 0.4.
```

From 0 this gives $0.4, 0.82, 1.27, \dots$ and after 200 steps more than 700,000. A table fed the same step settles at 4. The weight runs away because raising $w$ raises the target $1.6$ times as fast as the estimate. Bootstrapping, off-policy data and function approximation together can diverge; Sutton and Barto call this the **deadly triad**. Deep reinforcement learning uses neural networks here and needs extra care to stay stable.

A second route skips values and adjusts the policy itself. A **policy gradient** method gives the policy parameters $\theta$, for bandits one preference per arm turned into probabilities by [softmax](../logistic-regression-and-naive-bayes/README.md#6-more-than-two-classes-softmax), and climbs the expected reward $J$:

```math
\nabla_\theta J = E\big[(r - b)\, \nabla_\theta \ln \pi_\theta(a)\big].
```

Rewards above the **baseline** $b$ make the chosen action more likely, rewards below it less likely. For softmax, $\nabla \ln \pi(a)$ is $1 - \pi(a)$ for the chosen arm and $-\pi(k)$ for every other arm $k$.

The notebook runs this on the flyer bandit with $\alpha = 0.4$, 10,000 pulls and 200 runs. With the average reward so far as the baseline, the mean regret is 45.8 and 2% of runs end preferring a wrong arm. With $b = 0$ it is 169.9, and 10% do.

**Check yourself:** (1) How many numbers would the yard's Q table need if the robot's state also held one of 100 battery levels? (2) With rewards 0 or 1 and no baseline, what happens after a reward of 0?

<details><summary>Answers</summary>

(1) $24 \times 100 \times 4 = 9600$. (2) Nothing changes: the update is multiplied by $r = 0$. With a baseline, a disappointing result also teaches.
</details>

## Mini-project: the charcoal stall

A roadside stall sells sacks of charcoal. Each evening the owner counts the shed (0 to 8 sacks, the state) and orders some more (the action), which arrive before opening. Demand is 0 to 4 sacks a day. A sack sells for 10 and costs 5, a delivery costs 8 whatever its size, and each sack left overnight costs 0.5. The discount is 0.95. Because we wrote the rules, value iteration gives the exact optimum, and the value of any policy can be computed exactly, with no exploration and no luck.

```python
demand = np.array([0.10, 0.20, 0.30, 0.25, 0.15])        # chance of 0, 1, 2, 3, 4 buyers
allowed = np.add.outer(np.arange(9), np.arange(9)) <= 8  # stock + order fits in the shed


def day(s, a, d):
    left = s + a - min(d, s + a)
    return left, 10 * (s + a - left) - 5 * a - 8 * (a > 0) - 0.5 * left


P_stall, R_stall = np.zeros((9, 9, 9)), np.zeros((9, 9))
for s, a in zip(*np.nonzero(allowed)):
    for d, p in enumerate(demand):
        left, profit = day(s, a, d)
        P_stall[s, a, left] += p
        R_stall[s, a] += p * profit

V = np.zeros(9)
for sweep in range(600):
    Q_exact = np.where(allowed, R_stall + 0.95 * P_stall @ V, -np.inf)
    V = Q_exact.max(axis=1)
optimal = Q_exact.argmax(axis=1)
print("optimal orders for stock 0..8:", optimal)
```

```text
optimal orders for stock 0..8: [7 6 0 0 0 0 0 0 0]
```

The optimum says: with 1 sack or none left, fill up to 7, and otherwise order nothing. The delivery fee makes rare, large orders pay. Now let an agent that never sees `demand` learn this by running the stall for 200,000 days, with a step size that shrinks as a state and action are visited more.

```python
def learn_stall(seed, days=200_000):
    rng = np.random.default_rng(seed)
    d = rng.choice(5, size=days, p=demand)
    explore, u = rng.random(days) < 0.2, rng.random(days)
    Q, N, s = np.where(allowed, 0.0, -np.inf), np.zeros((9, 9)), 0
    for t in range(days):
        options = 9 - s                                  # orders 0 .. 8 - s fit
        a = int(u[t] * options) if explore[t] else int(Q[s, :options].argmax())
        s2, profit = day(s, a, d[t])
        N[s, a] += 1
        Q[s, a] += N[s, a] ** -0.6 * (profit + 0.95 * Q[s2, :9 - s2].max() - Q[s, a])
        s = s2
    return Q.argmax(axis=1)


def stall_value(orders):                                 # exact, starting with an empty shed
    rows = np.arange(9)
    return np.linalg.solve(np.eye(9) - 0.95 * P_stall[rows, orders], R_stall[rows, orders])[0]


simple = np.array([6 - s if s <= 2 else 0 for s in range(9)])       # "2 or fewer? fill to 6"
learned = [learn_stall(seed) for seed in range(10)]
values = [stall_value(o) for o in learned]
P_rand = P_stall.sum(axis=1) / allowed.sum(axis=1)[:, None]                  # a random order each day
R_rand = R_stall.sum(axis=1) / allowed.sum(axis=1)
print(f"optimal {stall_value(optimal):.1f}   simple rule {stall_value(simple):.1f}   "
      f"random {np.linalg.solve(np.eye(9) - 0.95 * P_rand, R_rand)[0]:.1f}")
print(f"Q-learning, 10 seeds: mean {np.mean(values):.1f}, worst {min(values):.1f}, best {max(values):.1f}")
```

```text
optimal 108.8   simple rule 96.6   random 26.4
Q-learning, 10 seeds: mean 108.5, worst 107.4, best 108.8
```

Every learned policy beats the hand-written rule without being told the demand, and on average it is close to the optimum. The price is experience: 200,000 days is more than 500 years of trading. A real shop would estimate the demand from its sales book and compute the policy, or try threshold rules in a simulation. A rule of the right form with the right two numbers, fill to 7 when 1 or fewer remain, is exactly optimal here.

## Common mistakes

- **No exploration.** An agent that only exploits keeps whatever it happened to try first.
- **Reporting one seed,** or scoring with exploration on, or on the runs used to choose settings.
- **Bootstrapping past a terminal state,** or not bootstrapping at a time limit.
- **A state that hides what matters.** If yesterday's demand predicts today's, it belongs in the state, or the Markov property fails.
- **Trusting the training reward** instead of the outcome you care about.

## Why this matters for AI/ML

Games, robot control, scheduling and resource allocation are standard testing grounds, and bandit methods choose among versions of web pages or recommendations. In deep learning the same ideas return at larger scale, and [training language models from human preferences](../../deep-learning/alignment-and-responsible-ai/README.md) can build on policy gradients.

It is also hard to apply. Learning by trial needs a great many trials, as the charcoal stall showed. Trying bad actions on a real machine, patient or market can cause harm, so people train in a simulator, and then the policy inherits every error of that simulator. Rewards that capture the real goal are hard to write. Results can change a lot between seeds. Before choosing reinforcement learning, check whether supervised learning, a planning method or a tuned rule solves the problem.

## Summary

A reinforcement learning agent acts, sees a reward and a new state, and learns a policy that maximises the discounted return. With no state this is a bandit, where the question is how much to explore. An MDP adds states; values obey the Bellman equations, and with a known model policy or value iteration solves them. Without a model, TD methods learn from single steps: Q-learning about the greedy policy, SARSA about the policy it follows. The reward, the discount, the handling of episode ends and an evaluation over several seeds decide whether the result means anything.

## Further reading

Free books, papers and documentation are listed in [resources.md](resources.md).

## Practice

- [Notebook](notebook.ipynb): runs the experiments this page quotes, with things to change.

  | Lesson section | Notebook section |
  |---|---|
  | 2 to 4. Bandits and planning | 1. Bandits, 2. The pond as a model |
  | 5 and 6. TD, Q-learning, SARSA | 3. Learning values, 4. The yard |
  | 7 to 9. Settings, traps, beyond tables | 5. Settings, 6. Two traps, 7. Beyond tables |

- [Exercises](exercises/problems.md) (with [solutions](exercises/solutions.md)): ten problems, easy to harder.
- [Assignment](assignment.md): decide when to run, spare or service a snow machine, and pass a checker.

---

[← Previous: Clustering](../clustering/README.md) | [Next: Review and Project →](../review-and-project/README.md)
