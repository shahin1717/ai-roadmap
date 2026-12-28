# Exercises: Reinforcement Learning Intro

Ten problems, easy to harder. Do the first six on paper. Problem 7 needs a calculator, and 8 to 10 need NumPy. All the data is invented. Worked answers are in [solutions.md](solutions.md); give each problem a real attempt before you open them. Back to the [topic](../README.md).

## Warm up

**1. A running average.** One arm of a bandit pays 2, 5, 2 and 7, in that order. Starting at $Q = 0$, apply the incremental update after each reward and give the four estimates. What would the last estimate be with a fixed step size of $0.5$ in place of $1/N$?

**2. Returns.** An episode gives the rewards 2, 0, 4, 8 and then ends.

1. With $\gamma = 0.5$, compute the return from each of the four steps, working backwards.
2. A task never ends and pays 3 at every step. What is its return with $\gamma = 0.9$?

**3. Scrub or race.** A rowing club's boat has a `clean` or a `fouled` hull. Each week the club either races or scrubs.

| state | action | next state (probability) | reward |
|---|---|---|---|
| clean | race | clean (0.5), fouled (0.5) | 3 |
| fouled | race | fouled (1) | 1 |
| fouled | scrub | clean (1) | -1 |

The only choice is in the fouled state. With $\gamma = 0.5$, find the state values of "always race" and of "scrub when fouled". Which policy is better?

**4. Improve the policy.** Same boat, now with $\gamma = 0.9$. Start from "always race", compute its values, do one step of policy improvement, and compute the values of the new policy. Why does the answer differ from problem 3?

**5. Which arm?** After 100 pulls three arms stand as follows.

| Arm | Estimate $Q$ | Pulls $N$ |
|---|---|---|
| A | 0.60 | 70 |
| B | 0.55 | 25 |
| C | 0.30 | 5 |

Compute the UCB score $Q + c\sqrt{\ln t / N}$ with $t = 100$ for $c = 1$. Which arm is pulled next? Which would greedy pull? For which values of $c$ would UCB pick arm A?

**6. One step, three targets.** $\gamma = 0.9$, $\alpha = 0.5$. The table holds $Q(s, \text{left}) = 4$, $Q(s', \text{left}) = 2$ and $Q(s', \text{right}) = 10$. The agent takes `left` in $s$, gets reward 1, lands in $s'$, and its exploring rule then picks `left`.

1. Give the new $Q(s, \text{left})$ for Q-learning and for SARSA.
2. What would both give if $s'$ were terminal?
3. Using $V(s) = 4$ and $V(s') = 10$, what is the TD error for TD(0)?

## Core

**7. How many sweeps?** Value iteration starts with a largest error of at most 20, and $\gamma = 0.9$. Using the contraction bound, how many sweeps guarantee an error below 0.01? How many with $\gamma = 0.99$?

**8. When the world changes.** Two arms swap their rates halfway through. Run epsilon-greedy ($\varepsilon = 0.1$) with the sample average ($1/N$) and with a fixed step size $0.05$, over 200 runs. Report the average reward in the last 500 pulls for both, and explain the difference.

```python
import numpy as np


def rates_at(t):
    return np.array([0.7, 0.3]) if t < 2000 else np.array([0.3, 0.7])     # 4000 pulls in all
```

**9. The small coin and the big chest.** Eight rooms in a row. The agent starts in room 2. Moving left from room 1 leaves with a coin (reward 1). Moving right from room 8 leaves with a chest (reward 10). Other moves pay 0, and $\gamma = 0.9$.

```python
import numpy as np


def step(room, action):                      # rooms 1..8, action 0 = left, 1 = right
    new = room + (1 if action == 1 else -1)
    if new == 0:
        return room, 1.0, True               # state, reward, terminated
    if new == 9:
        return room, 10.0, True
    return new, 0.0, False
```

1. By hand, what are the values of walking left at once and of walking right all the way, seen from room 2?
2. Write Q-learning with $\alpha = 0.5$ and a limit of 200 steps per episode. Run 500 episodes with (a) $\varepsilon = 0$ and all values starting at 0, (b) $\varepsilon = 0.1$, starting at 0, (c) $\varepsilon = 0$ and all values starting at 10. Break ties at random. Over 20 seeds, how often does the final greedy policy go for the chest?
3. Why does (c) explore although $\varepsilon = 0$?

## Harder

**10. Learn the model, or learn the values?** `make_task` builds a random MDP with 10 states and 3 actions, and a log of 600 moves made by choosing actions at random.

```python
import numpy as np


def make_task(seed, moves=600):
    rng = np.random.default_rng(seed)
    P = rng.dirichlet(np.full(10, 0.2), size=(10, 3))      # P[s, a, s2]
    R = rng.random((10, 3))                                 # expected reward, between 0 and 1
    log, s = [], 0
    for i in range(moves):
        a = int(rng.integers(3))
        s2 = int(rng.choice(10, p=P[s, a]))
        log.append((s, a, R[s, a] + rng.normal(0, 0.5), s2))
        s = s2
    return P, R, log
```

With $\gamma = 0.9$, get a policy from a log in two ways, without using `P` or `R`:

1. **Model-based:** estimate the transition probabilities and mean rewards from counts, then run value iteration on the estimate.
2. **Q-learning:** go through the log with step size $N(s,a)^{-0.7}$, once, 5 times and 20 times.

Score every policy exactly, using the true `P` and `R`: the average value over the 10 states. Average over seeds 0 to 9 and compare with the optimal policy and a random one. What does replaying the log do?
