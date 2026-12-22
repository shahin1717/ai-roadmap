# Assignment: What a Message Log Can Tell You

You will take a small table of invented message counts, compute joint, marginal, and conditional probabilities from it, test which features are independent, predict what happens when the traffic mix changes, and confirm two answers by simulation. It takes about 60 to 90 minutes and needs NumPy. Back to the [topic](README.md).

## The data

A mail system logged $2000$ messages. For each one it recorded whether it was spam ($S$), whether it contained a link ($L$), and whether its subject line said "urgent" ($U$). The numbers are invented for this exercise, and they are tidier than real data: some equalities hold exactly here that would only hold roughly in practice.

```python
import numpy as np

# counts[s, l, u], where 1 means "yes" and 0 means "no"
counts = np.zeros((2, 2, 2), dtype=int)
counts[1, 1, 1], counts[1, 1, 0], counts[1, 0, 1], counts[1, 0, 0] = 140, 140, 60, 60       # spam
counts[0, 1, 1], counts[0, 1, 0], counts[0, 0, 1], counts[0, 0, 0] = 32, 288, 128, 1152     # not spam
```

Every probability below refers to one message picked at random from the log, except in task 5.

## Tasks

1. **Joint and marginal.** Turn the counts into a table of joint probabilities `p` and check that it sums to $1$. Using sums over axes, find $P(S)$, $P(L)$, $P(U)$, and the $2 \times 2$ table for $L$ and $U$ with spam and non-spam combined.
2. **Conditional.** Find $P(L \mid S)$, $P(L \mid S^c)$, $P(S \mid L)$, and $P(S \mid L \cap U)$. In two sentences, say what $P(L \mid S)$ and $P(S \mid L)$ each answer, and why they differ.
3. **Chain rule and total probability.** Show that $`P(S)\,P(L \mid S)\,P(U \mid S \cap L)`$ equals $P(S \cap L \cap U)$. Rebuild $P(L)$ from $P(L \mid S)$, $P(L \mid S^c)$, and $P(S)$.
4. **Independence.** Using `np.isclose`, test whether these are independent: (a) $L$ and $S$; (b) $L$ and $U$ overall; (c) $L$ and $U$ given $S$; (d) $L$ and $U$ given $S^c$. Explain in three or four sentences how your answers to (b), (c), and (d) can all be true at once.
5. **A new mix.** Next month 40% of messages are spam, while the behaviour within spam and within non-spam stays the same. Find the new $P(L)$, $P(L \cap U)$, and $P(U \mid L)$.
6. **Simulate.** With `np.random.default_rng(0)`, generate $`500\,000`$ messages from the original log's probabilities: first decide spam or not, then $L$, then $U$. Say why it is legitimate here to draw $U$ without looking at $L$. Estimate $P(U \mid L)$ and $P(S \mid L \cap U)$ by filtering, and compare them with your exact values with `np.isclose` and `atol=0.01`.
7. **A wrong shortcut.** A colleague computes $P(L \cap U)$ as $`P(L)\,P(U)`$. By what factor is this off? Then explain, using the idea from [Logs and underflow](README.md#multiply-many-probabilities-and-you-need-logs), how you would store the product of $1000$ such probabilities.

## What to hand in

A notebook or script that runs top to bottom, with your sentences for tasks 2, 4, 6, and 7.

## Stretch (optional)

Change one count pair so that $L$ and $U$ are no longer conditionally independent given spam, while the number of spam messages stays $400$ (for example, move some messages from $L \cap U^c$ to $L \cap U$ and the same number from $L^c \cap U$ to $L^c \cap U^c$). Which of your answers in task 4 change? Why is the simulation recipe in task 6 now wrong, and how would you fix it?
