# Solutions: Reinforcement Learning Intro

Worked answers to the [problems](problems.md). Back to the [topic](../README.md). Each code block runs on its own after the data block of its problem, and other correct solutions exist.

## 1. A running average

With $N$ rewards counted, $Q \leftarrow Q + (r - Q)/N$:

$0 + (2 - 0)/1 = 2$, then $2 + (5 - 2)/2 = 3.5$, then $3.5 + (2 - 3.5)/3 = 3$, then $3 + (7 - 3)/4 = 4$.

The last value is the plain mean of the four rewards. With a fixed step of $0.5$ the estimates are $1$, $3$, $2.5$ and $4.75$. It leans towards recent rewards, and still carries some of the starting value 0.

## 2. Returns

1. $G_3 = 8$, $G_2 = 4 + 0.5 \times 8 = 8$, $G_1 = 0 + 0.5 \times 8 = 4$, $G_0 = 2 + 0.5 \times 4 = 4$.
2. $3 / (1 - 0.9) = 30$.

## 3. Scrub or race

Write $`V_c`$ and $`V_f`$ for the two states. For both policies $`V_c = 3 + 0.5\,(0.5 V_c + 0.5 V_f)`$.

Always race: $`V_f = 1 + 0.5 V_f`$, so $`V_f = 2`$. Then $`V_c = 3.5 + 0.25 V_c`$ gives $`V_c = 4.667`$.

Scrub when fouled: $`V_f = -1 + 0.5 V_c`$. Then $`V_c = 3 + 0.25 V_c + 0.25\,(-1 + 0.5 V_c) = 2.75 + 0.375 V_c`$, so $`V_c = 4.4`$ and $`V_f = 1.2`$.

"Always race" is better in both states. With this discount, the cost of scrubbing now outweighs the better races later.

## 4. Improve the policy

Always race, $\gamma = 0.9$: $`V_f = 1/(1 - 0.9) = 10`$ and $`V_c = (3 + 0.45 \times 10)/0.55 = 13.64`$.

Improvement in the fouled state: racing is worth $1 + 0.9 \times 10 = 10$, scrubbing $-1 + 0.9 \times 13.64 = 11.27$. So switch to scrubbing.

New values: $`V_c = 3 + 0.45 V_c + 0.45\,(-1 + 0.9 V_c) = 2.55 + 0.855 V_c`$, so $`V_c = 17.59`$ and $`V_f = -1 + 0.9 \times 17.59 = 14.83`$.

The boat is the same as in problem 3, and the answer flips. With $\gamma = 0.9$ the later races count for much more, so paying 1 now is worth it.

## 5. Which arm?

$\ln 100 = 4.605$. The bonuses are $\sqrt{4.605/70} = 0.256$, $\sqrt{4.605/25} = 0.429$ and $\sqrt{4.605/5} = 0.960$, so the scores are $0.856$, $0.979$ and $1.260$. UCB pulls C, the arm it knows least. Greedy pulls A.

A beats B when $0.60 + 0.256c > 0.55 + 0.429c$, that is $c < 0.29$. A beats C when $c < 0.43$. So UCB picks A only if $c < 0.29$.

## 6. One step, three targets

1. Q-learning uses the best value in $s'$: target $1 + 0.9 \times 10 = 10$, new value $4 + 0.5(10 - 4) = 7$. SARSA uses the action picked: target $1 + 0.9 \times 2 = 2.8$, new value $4 + 0.5(2.8 - 4) = 3.4$.
2. Both targets are just the reward, 1, so both give $4 + 0.5(1 - 4) = 2.5$.
3. $\delta = 1 + 0.9 \times 10 - 4 = 6$.

## 7. How many sweeps?

The error after $k$ sweeps is at most $20\gamma^k$. We need $\gamma^k < 0.0005$, so $k > \ln 0.0005 / \ln \gamma$. For $\gamma = 0.9$ that is $72.1$, so **73 sweeps**. For $\gamma = 0.99$ it is $756.3$, so **757**. A discount close to 1 makes the guarantee much slower. The bound is a worst case, and a particular problem may converge sooner.

## 8. When the world changes

```python
import numpy as np


def rates_at(t):
    return np.array([0.7, 0.3]) if t < 2000 else np.array([0.3, 0.7])


def run(step_size, eps=0.1, pulls=4000, runs=200, seed=0):
    rng = np.random.default_rng(seed)
    Q, N = np.zeros((runs, 2)), np.zeros((runs, 2))
    rows, got = np.arange(runs), np.zeros(pulls)
    for t in range(pulls):
        explore = rng.random(runs) < eps
        a = np.where(explore, rng.integers(0, 2, runs), Q.argmax(axis=1))
        r = rng.random(runs) < rates_at(t)[a]
        N[rows, a] += 1
        alpha = 1 / N[rows, a] if step_size is None else step_size
        Q[rows, a] += alpha * (r - Q[rows, a])
        got[t] = r.mean()
    return got


for name, step_size in [("sample average", None), ("step size 0.05", 0.05)]:
    got = run(step_size)
    print(f"{name:15s} pulls 1500 to 2000: {got[1500:2000].mean():.3f}   last 500 pulls: {got[-500:].mean():.3f}")
```

```text
sample average  pulls 1500 to 2000: 0.680   last 500 pulls: 0.393
step size 0.05  pulls 1500 to 2000: 0.680   last 500 pulls: 0.680
```

Before the switch the two are equally good. Afterwards the sample average is stuck: after 2000 pulls each new reward moves the estimate by a tiny step, so the old good arm keeps looking good for a long time. A fixed step size forgets old rewards geometrically and follows the change. The price is an estimate that never stops jittering.

## 9. The small coin and the big chest

1. Left at once: from room 2 you reach room 1, then collect the coin on the second move: $0.9 \times 1 = 0.9$. Right all the way: the chest comes on the seventh move: $0.9^6 \times 10 = 5.31$. The chest is much better.
2. The code:

```python
import numpy as np


def q_learning(eps, start_value, seed, episodes=500):
    rng = np.random.default_rng(seed)
    Q = np.full((9, 2), float(start_value))          # row 0 unused, so rooms are 1..8
    for episode in range(episodes):
        room = 2
        for t in range(200):
            if rng.random() < eps:
                a = int(rng.integers(2))
            else:
                a = int(rng.choice(np.flatnonzero(Q[room] == Q[room].max())))
            new, r, done = step(room, a)
            target = r if done else r + 0.9 * Q[new].max()
            Q[room, a] += 0.5 * (target - Q[room, a])
            room = new
            if done:
                break
    return Q


def reaches_chest(Q):
    room = 2
    for t in range(20):
        room, r, done = step(room, int(Q[room].argmax()))
        if done:
            return r == 10.0
    return False


for name, eps, start in [("(a) eps 0, start 0", 0.0, 0), ("(b) eps 0.1, start 0", 0.1, 0),
                         ("(c) eps 0, start 10", 0.0, 10)]:
    wins = sum(reaches_chest(q_learning(eps, start, seed)) for seed in range(20))
    print(f"{name:22s} chest in {wins:2d} of 20 seeds")
```

```text
(a) eps 0, start 0     chest in  0 of 20 seeds
(b) eps 0.1, start 0   chest in  2 of 20 seeds
(c) eps 0, start 10    chest in 20 of 20 seeds
```

Without exploration the agent finds the coin, which is next door, and never learns anything else. With $\varepsilon = 0.1$ and values starting at 0 it is hardly better: once "left" has value, reaching the chest needs a long run of moves to the right, which random exploration rarely produces.

3. Every untried action starts at 10, at least as high as anything it can really earn. Trying an action pulls its value down towards the truth, so the untried ones look better and get tried. This is **optimistic initialization**: it explores on purpose instead of by chance.

## 10. Learn the model, or learn the values?

```python
import numpy as np


def value_iteration(P, R):
    V = np.zeros(10)
    for sweep in range(200):
        Q = R + 0.9 * P @ V
        V = Q.max(axis=1)
    return Q.argmax(axis=1)


def score(P, R, policy):                             # exact average value over the states
    rows = np.arange(10)
    return np.linalg.solve(np.eye(10) - 0.9 * P[rows, policy], R[rows, policy]).mean()


def model_based(log):
    counts, total = np.zeros((10, 3, 10)), np.zeros((10, 3))
    for s, a, r, s2 in log:
        counts[s, a, s2] += 1
        total[s, a] += r
    visits = counts.sum(axis=2)
    return value_iteration(counts / visits[:, :, None], total / visits)


def q_from_log(log, passes):
    Q, N = np.zeros((10, 3)), np.zeros((10, 3))
    for i in range(passes):
        for s, a, r, s2 in log:
            N[s, a] += 1
            Q[s, a] += N[s, a] ** -0.7 * (r + 0.9 * Q[s2].max() - Q[s, a])
    return Q.argmax(axis=1)


results = []
for seed in range(10):
    P, R, log = make_task(seed)
    random_value = np.linalg.solve(np.eye(10) - 0.9 * P.mean(axis=1), R.mean(axis=1)).mean()
    policies = [value_iteration(P, R), model_based(log)] + [q_from_log(log, k) for k in (1, 5, 20)]
    results.append([score(P, R, p) for p in policies] + [random_value])
names = ["optimal", "model-based", "Q-learning, 1 pass", "Q-learning, 5 passes", "Q-learning, 20 passes", "random"]
for name, value in zip(names, np.mean(results, axis=0)):
    print(f"{name:22s} {value:.3f}")
```

```text
optimal                7.503
model-based            7.289
Q-learning, 1 pass     7.202
Q-learning, 5 passes   7.242
Q-learning, 20 passes  7.260
random                 4.799
```

Both beat the random policy by a wide margin. One pass of Q-learning does a bit worse than the model-based method from the same 600 moves. Replaying the log closes part of the gap, because each pass carries later rewards further back through the table and averages over more updates. The model-based method uses every transition at once, at the price of storing a table of 300 probabilities here. Neither reaches the optimum, since each estimate rests on little data: in these ten logs, the rarest state and action pair was seen between 3 and 11 times.
