# Assignment: Look After the Snow Machine

A small ski slope makes its own snow with one machine. Running it hard earns more and wears it faster. A service costs money and a day of work. If the machine wears out, the season is over. Your job is to train a program that decides each morning what to do, using only what it can learn by trying. Plan on two to three hours. You need NumPy and Matplotlib. Back to the [topic](README.md).

## The environment

Everything here is invented. Save this as `snow.py`.

```python
"""A snow machine on a small ski slope. All numbers are invented."""
import random

N_STATES, N_ACTIONS = 12, 3                  # state = 2 * wear + cold; actions below
FULL, GENTLE, SERVICE = 0, 1, 2
BROKEN = 6                                   # the machine fails when wear reaches this
SEASON = 50                                  # days before a training season is cut off
BUDGET = 200_000                             # days of practice allowed per training run

INCOME = {FULL: (4.0, 10.0), GENTLE: (3.0, 6.0), SERVICE: (-4.0, -4.0)}   # (mild, cold)
WEAR = {FULL: ((1, 0.4), (2, 0.6)), GENTLE: ((0, 0.6), (1, 0.4))}          # (added wear, chance)
P_COLD = (0.4, 0.7)                          # chance of a cold day after a mild or a cold one
REPAIR = 10.0                                # paid on the day the machine breaks


class SnowMachine:
    def __init__(self, seed=0):
        self._rng = random.Random(seed)
        self.days_used = 0
        self._state, self._day = 1, 0

    def reset(self):
        """Start a season with a new machine. Returns the state."""
        self._state, self._day = int(self._rng.random() < 4 / 7), 0
        return self._state

    def step(self, action):
        """Live one day. Returns next_state, reward, terminated, truncated."""
        if self.days_used >= BUDGET:
            raise RuntimeError("practice budget used up")
        self.days_used += 1
        self._day += 1
        wear, cold = divmod(self._state, 2)
        reward = INCOME[action][cold]
        if action == SERVICE:
            wear = 0
        else:
            (low, chance), (high, _) = WEAR[action]
            wear += low if self._rng.random() < chance else high
        cold = int(self._rng.random() < P_COLD[cold])
        terminated = wear >= BROKEN
        if terminated:
            reward -= REPAIR
            # like many simulators, hand back the first state of a new season
            next_state = self.reset()
        else:
            self._state = next_state = 2 * wear + cold
        truncated = not terminated and self._day >= SEASON
        return next_state, reward, terminated, truncated
```

The state is a number from 0 to 11: `2 * wear + cold`, with wear from 0 to 5 and `cold` equal to 1 on a cold day. The actions are 0 (full power), 1 (gentle) and 2 (service). `reset()` returns a state, and `step(action)` returns four things: the next state, the reward, `terminated` and `truncated`.

Read the comment inside `step`. When the machine breaks, the state that comes back belongs to a **new** season, as in many real simulators.

The goal is the largest expected return with a discount of $\gamma = 0.97$, starting with a new machine. The day of a breakdown counts (its income minus the repair), and nothing after it. A season of 50 days is only a practice limit; the machine does not stop existing on day 51.

## Tasks

1. **By hand.** For a machine with wear 4 on a cold day, list what can happen under each of the three actions, with probabilities and rewards. Which of them can end the season?
2. **Baselines.** Write a function that scores a policy (a list of 12 actions) by simulation on an environment of its own, with no exploration. Score a random policy and this rule of thumb: service when wear is 3 or more, otherwise full power on cold days and gentle on mild ones.
3. **Train.** Write `train(env, seed)`. It may only call `env.reset()` and `env.step()`, at most 200,000 steps in all, and returns a list of 12 actions. Decide what your update does when `terminated` is true and when `truncated` is true.
4. **Spread.** Train with at least five seeds. Every 10,000 steps, score the current greedy policy. Plot the mean and the range over seeds.
5. **Compare.** Write down the model from the code (probabilities and expected rewards), run value iteration and compare your policy with the optimal one, state by state.
6. **Break it.** Change your update so that it keeps the future term after `terminated`. Train again, look at the policy and explain what it learned to do.
7. **Explain.** In a few sentences: why does the best policy treat cold and mild days differently at some wear levels?

## The checker

Put your `train` function in a file and save it as `agent.py`, next to `snow.py`. Save this as `check.py` in the same folder and run `python check.py`.

```python
import numpy as np

import snow
from agent import train

P, R = np.zeros((12, 3, 12)), np.zeros((12, 3))             # the true model
for s in range(12):
    wear, cold = divmod(s, 2)
    for a in range(3):
        R[s, a] = snow.INCOME[a][cold]
        outcomes = ((-wear, 1.0),) if a == snow.SERVICE else snow.WEAR[a]
        for added, chance in outcomes:
            if wear + added >= snow.BROKEN:
                R[s, a] -= chance * snow.REPAIR             # the season ends: no next state
                continue
            P[s, a, 2 * (wear + added)] += chance * (1 - snow.P_COLD[cold])
            P[s, a, 2 * (wear + added) + 1] += chance * snow.P_COLD[cold]


def value(policy):
    """Exact value of a policy, starting with a new machine."""
    rows = np.arange(12)
    V = np.linalg.solve(np.eye(12) - 0.97 * P[rows, policy], R[rows, policy])
    return 3 / 7 * V[0] + 4 / 7 * V[1]                      # mild or cold first day


V = np.zeros(12)
for sweep in range(2000):
    Q = R + 0.97 * P @ V
    V = Q.max(axis=1)
best = value(Q.argmax(axis=1))
rule = value(np.array([2 if s // 2 >= 3 else (0 if s % 2 else 1) for s in range(12)])) / best

shares = []
for seed in range(5):
    policy = np.asarray(train(snow.SnowMachine(seed=1000 + seed), seed))
    if policy.shape != (12,) or not np.isin(policy, [0, 1, 2]).all():
        raise SystemExit("train must return 12 actions, each 0, 1 or 2")
    shares.append(value(policy.astype(int)) / best)
    print(f"seed {seed}: {shares[-1]:.1%} of the optimal value")

mean = np.mean(shares)
print(f"rule of thumb {rule:.1%}, your mean {mean:.1%}")
if mean >= 0.98:
    print("sharp: close to the best that can be done")
elif mean > rule:
    print("pass: your program beats the rule of thumb")
else:
    print("not yet: compare your policy with task 5, state by state")
```

The bar to **pass** is to beat the rule of thumb, at about 88% of the optimal value, on the average of five training runs. **Sharp** means 98% or more. The checker takes well under a minute with a plain Python learner.

If you are stuck below the bar, look at the states with high wear. A good policy avoids them, so late in training they are rarely visited and their values may still date from the random early days.

## What to hand in

`agent.py`, the checker's output, and a short notebook or report with your baseline scores, the plot from task 4, the comparison from task 5 and your answers to tasks 1, 6 and 7.

## Stretch (optional)

- Estimate the model from your own practice days and run value iteration on it. How many days do you need to match your best model-free result?
- Lower the budget to 20,000 days. Which of your methods holds up?
- Add a fourth action, "inspect", that costs 1 and does nothing. Does a learner ever choose it? Why?
