# Solutions: Probability Basics

Worked answers to the [problems](problems.md). The code output was produced by running the code. Back to the [topic](../README.md).

## 1. Parcel lockers

(a) Pair each size with each result: $`\Omega = \{\text{Sy}, \text{Sn}, \text{My}, \text{Mn}, \text{Ly}, \text{Ln}\}`$, which has $3 \times 2 = 6$ outcomes.

(b) $`A = \{\text{My, Mn, Ly, Ln}\}`$ and $`B = \{\text{Sy, My, Ly}\}`$. So $`A \cap B^c = \{\text{Mn, Ln}\}`$ (medium or large and still waiting), and $`A \cup B = \{\text{Sy, My, Mn, Ly, Ln}\}`$, everything except $\text{Sn}$.

(c) Split by size: $`\{\text{Sy, Sn}\}`$, $`\{\text{My, Mn}\}`$, $`\{\text{Ly, Ln}\}`$. They do not overlap and they cover $\Omega$.

## 2. Phone and web

(a) Inclusion-exclusion: $0.55 + 0.40 - 0.15 = 0.80$. (b) The complement: $1 - 0.80 = 0.20$. (c) At least one, minus both: $0.80 - 0.15 = 0.65$.

## 3. Is this possible?

(a) The first axiom says no event has negative probability.

(b) The intersection is inside both events, so it is at most $\min(0.7, 0.6) = 0.6$, reached when $B$ is inside $A$. For the lower end, $P(A \cup B) = 0.7 + 0.6 - P(A \cap B)$ cannot exceed $1$, so $P(A \cap B) \ge 0.3$.

## 4. Jobs on GPUs

(a) The jobs are different, so order matters, and a GPU is not reused: $8 \times 7 \times 6 = 336$. (b) Order is ignored: $\binom{8}{3} = 336/3! = 56$. (c) Ordered, with repeats: $8^5 = 32768$. (d) The number of assignments without sharing is $8 \times 7 \times 6 \times 5 \times 4 = 6720$, so the probability is $6720/32768 \approx 0.205$. Sharing happens about four times out of five.

## 5. A random batch

All $\binom{20}{5} = 15504$ batches are equally likely.

(a) Take all $5$ from the $14$ negatives: $\binom{14}{5}/15504 = 2002/15504 \approx 0.129$.
(b) Complement: $1 - 0.129 = 0.871$.
(c) Take $2$ positives and $3$ negatives: $\binom{6}{2}\binom{14}{3} = 15 \times 364 = 5460$, giving $5460/15504 \approx 0.352$.

## 6. Exercise and sleep

(a) $P(\text{well}) = 162/300 = 0.54$, $P(\text{well} \mid \text{exercised}) = 72/120 = 0.60$, and $P(\text{exercised} \mid \text{well}) = 72/162 \approx 0.444$.

(b) No. $P(\text{exercised} \cap \text{well}) = 72/300 = 0.24$, while $P(\text{exercised})P(\text{well}) = 0.4 \times 0.54 = 0.216$.

(c) No. The table shows that the two go together on these days. Something else could drive both, for example free weekends, or a good night could be what makes the person exercise. A controlled experiment would be needed to tell these apart.

## 7. Signing in

Use the chain rule with $W$ = password correct, $D$ = code delivered, $T$ = entered in time.

(a) $0.92 \times 0.97 \times 0.90 = 0.80316$.
(b) $0.92 \times (1 - 0.97) = 0.0276$.
(c) $0.92 \times 0.97 \times (1 - 0.90) = 0.08924$.

## 8. An unknown mix

Let $q$ be the English share. English and other languages form a partition, so total probability gives $0.10q + 0.25(1 - q) = 0.25 - 0.15q$.

(a) $0.25 - 0.15q = 0.13$ gives $q = 0.8$.
(b) $0.25 - 0.15q = 0.20$ gives $q = 1/3$.

## 9. Smoke detectors

(a) All $n$ miss with probability $0.3^n$ by independence, so we need $1 - 0.3^n \ge 0.99$, that is $0.3^n \le 0.01$. Now $0.3^3 = 0.027$ and $0.3^4 = 0.0081$, so $n = 4$.

(b) Split on the supply: $`P(\text{notice}) = 0.98\,(1 - 0.3^n) + 0.02 \times 0`$. This is always below $0.98$, so it never reaches $0.99$. Adding detectors cannot fix a shared cause of failure.

(c) $`P(\text{miss}_1) = 0.02 + 0.98 \times 0.3 = 0.314`$, and $P(\text{both miss}) = 0.02 + 0.98 \times 0.09 = 0.1082$. Since $0.314^2 \approx 0.0986$, they are not independent. They are conditionally independent given the state of the supply.

## 10. A product that misleads

$P(A) = 1/2$, $P(B) = 1/2$, and $P(C) = 1/3$, so the product is $1/12$. $`A \cap B \cap C = \{1\}`$ also has probability $1/12$. The pairs fail:

- $`A \cap B = \{1,2,3,4\}`$ has probability $1/3$, but $P(A)P(B) = 1/4$.
- $`A \cap C = \{1\}`$ has probability $1/12$, but $P(A)P(C) = 1/6$.
- $`B \cap C = \{1\}`$ has probability $1/12$, but $P(B)P(C) = 1/6$.

So the events are not mutually independent, and no pair is independent. Mutual independence needs the product rule for every pair and for the triple.

## 11. ID collisions

(a) Give out the IDs one at a time. The first object cannot collide. Given no collision so far, object number $i+1$ must avoid the $i$ IDs already used, which has probability $(N - i)/N$. By the chain rule,

$$P(\text{no collision}) = \prod_{i=0}^{k-1}\left(1 - \frac{i}{N}\right).$$

(d) Let $A_{j}$ be the event that pair $j$ collides. A collision is the union of all the $A_j$. Inclusion-exclusion shows $P(A \cup B) \le P(A) + P(B)$, and applying this repeatedly gives $P(\text{union}) \le \sum_j P(A_j) = \binom{k}{2}/N$. This is called the **union bound**.

```python
from math import comb

import numpy as np

def p_collision(k, N):
    return 1 - np.prod(1 - np.arange(k) / N)

N = 10_000
k = 1
while p_collision(k, N) <= 0.5:
    k += 1
print("smallest k:", k, "  p(k-1) =", round(p_collision(k - 1, N), 4), "  p(k) =", round(p_collision(k, N), 4))

rng = np.random.default_rng(1)
ids = rng.integers(N, size=(20_000, k))                   # one batch per row
ids.sort(axis=1)
collided = (np.diff(ids, axis=1) == 0).any(axis=1)        # equal neighbours after sorting
print("simulated:", collided.mean())

print("k = 50  exact:", round(p_collision(50, N), 4), "  union bound:", comb(50, 2) / N)
```

```text
smallest k: 119   p(k-1) = 0.4999   p(k) = 0.5058
simulated: 0.50455
k = 50  exact: 0.1155   union bound: 0.1225
```

With $`10\,000`$ possible IDs, just $119$ objects already make a collision more likely than not. The number of pairs grows roughly like $k^2/2$, so it becomes comparable to $N$ while $k$ is still small.
