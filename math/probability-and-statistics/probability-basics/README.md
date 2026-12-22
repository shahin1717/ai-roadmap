# Probability Basics

**Course:** [Probability and Statistics](../README.md) · **Hands-on:** [notebook.ipynb](notebook.ipynb) · **Practice:** [exercises](exercises/problems.md), [assignment](assignment.md)

A spam filter says an email is 92% likely to be junk, and a weather app gives a 30% chance of rain. Probability is the set of rules that keeps statements like these consistent with each other. This topic starts by listing what can happen, then shows how a probability changes when you find something out. You will also check the answers by simulating them.

## Learning goals

By the end of this topic you can:

- describe a random experiment with a sample space and events, and combine events with union, intersection, and complement;
- apply the three axioms and the rules that follow from them;
- count equally likely outcomes with the multiplication rule, permutations, and combinations;
- compute conditional probabilities from a table or a tree, using the product rule, the chain rule, and the law of total probability;
- decide whether events are independent, pairwise independent, or conditionally independent;
- estimate a probability by simulation and judge how far off the estimate is likely to be.

## Prerequisites

- High-school math: fractions, percentages, powers, and logarithms.
- Basic Python and NumPy from [Python Basics](../../../getting-started/python-basics/README.md), for the code blocks and the notebook.
- No earlier probability. The [calculus topics](../../calculus-and-optimization/integrals/README.md) previewed probability as area under a curve; you do not need that here.

## Outline

- [Notation at a glance](#notation-at-a-glance)
- [1. Outcomes, events, and sets](#1-outcomes-events-and-sets)
- [2. The three rules every probability obeys](#2-the-three-rules-every-probability-obeys)
- [3. Equally likely outcomes and counting](#3-equally-likely-outcomes-and-counting)
- [4. Conditional probability](#4-conditional-probability)
- [5. The product rule, the chain rule, and trees](#5-the-product-rule-the-chain-rule-and-trees)
- [6. The law of total probability](#6-the-law-of-total-probability)
- [7. Independence](#7-independence)
- [8. Estimating probabilities by simulation](#8-estimating-probabilities-by-simulation)
- [The same ideas in Python](#the-same-ideas-in-python)
- [Common mistakes](#common-mistakes)
- [Why this matters for AI/ML](#why-this-matters-for-aiml)

> [!NOTE]
> **Concept ownership.** This topic teaches sample spaces, events, the axioms, counting, conditional probability, the product and chain rules, total probability, and independence of events in full. Later topics recap them and link back (see the [ownership map](../../../docs/design-notes.md)).

**What this topic leaves for later.**

| Question | Where it is answered |
|---|---|
| How do you attach numbers to outcomes (random variables, PMF, PDF, CDF)? | [Random variables](../random-variables/README.md) |
| Which standard models come up again and again (Bernoulli, binomial, Gaussian)? | [Probability distributions](../probability-distributions/README.md) |
| How do you turn a conditional probability around (Bayes' theorem)? | [Bayesian probability](../bayesian-probability/README.md) |

## Key intuition

### Notation at a glance

| You see | It means |
|---|---|
| $\Omega$, $\omega$ | the sample space (all possible outcomes) and one outcome in it |
| $A \cup B$, $A \cap B$ | "A or B (or both)", "A and B" |
| $A^c$, $\varnothing$ | "not A", and the empty event with no outcomes |
| $\lvert A\rvert$ | the number of outcomes in $A$ |
| $P(A)$, $P(A \mid B)$ | the probability of $A$, and the probability of $A$ given that $B$ happened |
| $n!$, $\binom{n}{k}$ | "n factorial" and "n choose k" (section 3) |
| $\hat p$ | "p hat": an estimate of a probability $p$ from data |

### 1. Outcomes, events, and sets

A **random experiment** is anything whose result you cannot know in advance, such as shuffling a playlist or sending a request to a server. One possible result is an **outcome**, and the set of all possible outcomes is the **sample space** $\Omega$. A good sample space leaves nothing out, and exactly one of its outcomes happens each time.

An **event** is a set of outcomes, usually one you can describe in words. The event **happens** if the actual outcome is one of its members.

*Example.* A player picks one of 12 songs, so $`\Omega = \{1, 2, \dots, 12\}`$. Let $A$ be "the song is instrumental", $`A = \{2, 3, 5, 8, 11\}`$, and let $B$ be "the song is longer than four minutes", $`B = \{3, 6, 8, 9\}`$. The **Venn diagram** below draws the sample space as a rectangle and each event as a circle.

![A rectangle with two overlapping circles. Songs 2, 5 and 11 are only in A, songs 3 and 8 are in both, songs 6 and 9 are only in B, and songs 1, 4, 7, 10 and 12 are outside both.](assets/venn.png)
*Every song sits in exactly one of four regions: only A, only B, both, or neither.*

| Operation | Read it as | Here |
|---|---|---|
| Union $A \cup B$ | at least one of them happens | $`\{2,3,5,6,8,9,11\}`$ |
| Intersection $A \cap B$ | both happen | $`\{3, 8\}`$ |
| Complement $A^c$ | $A$ does not happen | $`\{1,4,6,7,9,10,12\}`$ |

Two events are **disjoint** (or mutually exclusive) if they cannot happen together: $A \cap B = \varnothing$. The "live recordings" $`C = \{1, 4\}`$ are disjoint from $A$. A **partition** of $\Omega$ is a collection of disjoint events that together cover all of it, so exactly one of them happens. Genre gives one: rock $`\{1,\dots,5\}`$, pop $`\{6,\dots,9\}`$, jazz $`\{10, 11, 12\}`$. Any event and its complement form a partition too.

Sample spaces need not be small or finite. The number of tries until a message gets through has $`\Omega = \{1, 2, 3, \dots\}`$, and a delivery time in hours can be any number from $0$ upwards.

**Check yourself**

1. With the playlist above, list $A^c \cap B$ and say it in words.
2. You note whether each of two servers is up (u) or down (d). Write $\Omega$, and the event "exactly one is down".

<details>
<summary>Answers</summary>

1. $`\{6, 9\}`$: long songs that are not instrumental.
2. $`\Omega = \{\text{uu}, \text{ud}, \text{du}, \text{dd}\}`$, and the event is $`\{\text{ud}, \text{du}\}`$.

</details>

### 2. The three rules every probability obeys

A **probability** $P$ gives each event a number that says how likely it is. Whatever the number means to you, it has to satisfy three **axioms** (rules taken as the starting point):

1. **Non-negative:** $P(A) \ge 0$ for every event $A$.
2. **Something happens:** $P(\Omega) = 1$.
3. **Additivity:** if $A_1, A_2, \dots$ are disjoint (a finite or endless list), then $P(A_1 \cup A_2 \cup \cdots) = P(A_1) + P(A_2) + \cdots$.

Think of one kilogram of clay spread over the sample space: an event's probability is the weight of clay lying on it. (For very large sample spaces, mathematicians allow only "well-behaved" sets as events. You will not meet the other kind here.)

Several useful rules follow from these three.

- **Complement rule:** $A$ and $A^c$ are disjoint and make up $\Omega$, so $P(A) + P(A^c) = 1$. Hence $P(A^c) = 1 - P(A)$, and $P(\varnothing) = 0$.
- **Monotonicity:** if every outcome of $A$ is also in $B$ (written $A \subseteq B$), then $P(A) \le P(B)$, because $B$ is $A$ plus a disjoint leftover with non-negative probability. So every probability lies between $0$ and $1$.
- **Inclusion-exclusion:** adding $P(A) + P(B)$ counts the overlap twice, so subtract it once.

$$P(A \cup B) = P(A) + P(B) - P(A \cap B).$$

*Example.* A server log shows that a request is slow with probability $0.08$, fails with probability $0.03$, and does both with probability $0.02$. At least one problem occurs with probability $0.08 + 0.03 - 0.02 = 0.09$, so a request is fine with probability $1 - 0.09 = 0.91$.

**What does the number mean?** In the **frequency** reading, $P(A) = 0.03$ says that over very many repetitions, about 3% of them give $A$. In the **degree of belief** reading, it measures how strongly someone expects $A$, which also covers one-off events such as "this release has a serious bug". The axioms and every rule above hold in both.

**Check yourself**

1. For the server log, what is the probability that a request fails but is not slow?
2. Someone reports $P(A) = 0.4$ and $P(A \cap B) = 0.5$. What is wrong?

<details>
<summary>Answers</summary>

1. "Fails" splits into "fails and slow" and "fails and not slow", so the answer is $0.03 - 0.02 = 0.01$.
2. $A \cap B$ is part of $A$, so monotonicity requires $P(A \cap B) \le P(A) = 0.4$.

</details>

### 3. Equally likely outcomes and counting

Suppose a finite sample space has no reason to favour any outcome, so each gets the same probability. There are $\lvert\Omega\rvert$ of them and they must add to $1$, so each gets $1/\lvert\Omega\rvert$. Adding up the outcomes in an event:

$$P(A) = \frac{\lvert A\rvert}{\lvert\Omega\rvert} \qquad \text{(only when all outcomes are equally likely).}$$

With a fair shuffle, $P(A) = 5/12$ for instrumental songs.

**Multiplication rule.** If a choice is made in stages, with $n_1$ options at the first, then $n_2$ at the second whatever happened before, and so on, there are $n_1 \times n_2 \times \cdots$ results. A search over $3$ model sizes, $4$ learning rates, and $2$ optimisers has $3 \times 4 \times 2 = 24$ training runs.

**Picking $k$ items out of $n$.** Ask two questions. Can the same item be picked again (**with replacement**)? Does the order of the picks matter? A **permutation** is an ordered pick without repeats, and a **combination** is an unordered one. The symbol $n!$ means $n \times (n-1) \times \cdots \times 1$, with $0! = 1$.

| | Order matters | Order ignored |
|---|---|---|
| With replacement | $n^k$ | $\binom{n+k-1}{k}$ |
| Without replacement | $\dfrac{n!}{(n-k)!}$ | $`\binom{n}{k} = \dfrac{n!}{k!\,(n-k)!}`$ |

The last entry comes from the one to its left: each unordered group of $k$ items can be lined up in $k!$ orders, so divide by $k!$. For $n = 10$ and $k = 4$ the four counts are $10000$, $715$, $5040$, and $210$. Drawing items one at a time at random makes the outcomes in the other three cells equally likely, but not the $715$ unordered groups with repeats.

*Example.* You have $10$ test prompts, $3$ of them hard, and pick $4$ at random without replacement to review by hand. What is the probability of getting exactly one hard prompt? There are $\binom{10}{4} = 210$ equally likely groups. A favourable group takes $1$ of the $3$ hard prompts and $3$ of the $7$ easy ones: $\binom{3}{1}\binom{7}{3} = 3 \times 35 = 105$. So the probability is $105/210 = 0.5$.

**Check yourself**

1. How many 3-letter codes can be made from the letters A to E with no letter repeated?
2. In the prompt example, what is the probability that no hard prompt is picked? Use it to find the probability of at least one.

<details>
<summary>Answers</summary>

1. $5 \times 4 \times 3 = 60$.
2. $\binom{7}{4}/\binom{10}{4} = 35/210 = 1/6$, so at least one has probability $5/6$. "At least one" is often easiest through the complement.

</details>

### 4. Conditional probability

Finding something out can change a probability. You hear the first bars of the shuffled song and there is no singing: it is instrumental. What is the chance that it is long? The outcomes outside $A$ are now ruled out, so $A$ becomes your new sample space. Of its $5$ songs, $2$ are long, giving $2/5 = 0.4$. Before the news it was $4/12 \approx 0.33$.

**Definition.** The **conditional probability** of $A$ given $B$, for $P(B) > 0$, is

$$P(A \mid B) = \frac{P(A \cap B)}{P(B)}.$$

Read the bar as "given". The top keeps the part of $A$ that survives the news, and dividing by $P(B)$ rescales so that $B$ itself has probability $1$. For the songs, $P(B \mid A) = (2/12)/(5/12) = 2/5$, as counted.

*Example: a two-way table.* Here are $500$ support tickets, split by how they arrived and whether they were solved the same day. Pick one ticket at random.

| | Solved same day | Not solved | Total |
|---|---|---|---|
| Chat | 180 | 60 | 240 |
| Email | 110 | 150 | 260 |
| Total | 290 | 210 | 500 |

- **Joint** probability (both at once): $P(\text{chat} \cap \text{solved}) = 180/500 = 0.36$.
- **Marginal** probability (one feature alone, read from the totals in the margin): $P(\text{solved}) = 290/500 = 0.58$.
- **Conditional** probability (look only at one row or column): $P(\text{solved} \mid \text{chat}) = 180/240 = 0.75$, and $P(\text{chat} \mid \text{solved}) = 180/290 \approx 0.62$.

The last two answer different questions, one about chat tickets and one about solved tickets. In general $P(A \mid B) \ne P(B \mid A)$. [Bayes' theorem](../bayesian-probability/README.md) is the rule that connects them.

For a fixed $B$, the numbers $P(\cdot \mid B)$ obey the three axioms, so the earlier rules still work with "given $`B`$" added everywhere: $P(A^c \mid B) = 1 - P(A \mid B)$. Changing what comes after the bar has no such rule.

**Check yourself**

1. Find $P(\text{solved} \mid \text{email})$.
2. Is $P(\text{solved} \mid \text{chat}) + P(\text{solved} \mid \text{email})$ equal to $1$? Should it be?

<details>
<summary>Answers</summary>

1. $110/260 \approx 0.42$.
2. It is about $1.17$. It need not be $1$: the two numbers condition on different events. The pair that does add to $1$ is solved and not solved given the same channel.

</details>

### 5. The product rule, the chain rule, and trees

Multiply the definition of conditional probability by $P(B)$ and you get the **product rule**:

```math
P(A \cap B) = P(B)\,P(A \mid B) \qquad (P(B) > 0).
```

"Both happen" means $B$ happens, and then $A$ happens in the world where $B$ did. Applying it again and again gives the **chain rule** for several events. For three:

```math
P(A_1 \cap A_2 \cap A_3) = P(A_1)\,P(A_2 \mid A_1)\,P(A_3 \mid A_1 \cap A_2).
```

With $n$ events, each new factor is conditional on all the events before it, and we need $P(A_1 \cap \cdots \cap A_{n-1}) > 0$ so that every factor is defined.

*Example.* It rains on a delivery day with probability $0.3$. A parcel is late with probability $0.4$ if it rains and $0.1$ if it is dry. A **tree diagram** draws one branching per stage. The numbers on the first branches are plain probabilities, and every later number is conditional on the path leading to it.

```mermaid
graph LR
  S((start)) -->|0.3| R[rain]
  S -->|0.7| D[dry]
  R -->|0.4| RL["late: 0.3 × 0.4 = 0.12"]
  R -->|0.6| RT["on time: 0.3 × 0.6 = 0.18"]
  D -->|0.1| DL["late: 0.7 × 0.1 = 0.07"]
  D -->|0.9| DT["on time: 0.7 × 0.9 = 0.63"]
```

To get the probability of a path, multiply along it. The four paths are disjoint and cover everything, so they add to $1$.

Extend the chain by one step. If a customer complains with probability $0.25$ given rain and a late parcel, then $P(\text{rain} \cap \text{late} \cap \text{complaint}) = 0.3 \times 0.4 \times 0.25 = 0.03$.

**Check yourself**

1. A folder has $10$ photos, $4$ of them blurry. You open two different ones at random. What is the probability both are blurry?
2. In the tree, what is $P(\text{dry} \cap \text{on time})$, and which conditional probability did you use?

<details>
<summary>Answers</summary>

1. $\frac{4}{10} \times \frac{3}{9} = \frac{2}{15}$. After one blurry photo is gone, $3$ of the remaining $9$ are blurry.
2. $0.7 \times 0.9 = 0.63$, using $P(\text{on time} \mid \text{dry}) = 0.9$.

</details>

### 6. The law of total probability

How likely is a late parcel overall? There are two disjoint routes to "late", through rain and through a dry day, so add the two paths: $0.12 + 0.07 = 0.19$.

In general, let $B_1, \dots, B_n$ be a partition of $\Omega$ with every $P(B_i) > 0$. The pieces $A \cap B_i$ are disjoint and together make up $A$. Additivity and then the product rule give the **law of total probability**:

```math
P(A) = \sum_{i=1}^{n} P(A \mid B_i)\,P(B_i).
```

It is a weighted average of the conditional probabilities, with the group sizes as weights.

*Example.* A text reader receives 60% of its images from phones, 30% from scanners, and 10% as screenshots. It makes a mistake on 5%, 2%, and 20% of them respectively. The overall error rate is

$$0.6 \times 0.05 + 0.3 \times 0.02 + 0.1 \times 0.20 = 0.030 + 0.006 + 0.020 = 0.056.$$

![Three adjacent strips of widths 0.6, 0.3 and 0.1 for phone, scanner and screenshot images. Each is shaded up to its error rate 0.05, 0.02 and 0.20.](assets/total-probability.png)
*Width is how common a group is, height is its error rate, and the shaded area is the overall error.*

Screenshots are only a tenth of the traffic but supply over a third of the errors.

**Check yourself**

1. The mix changes to 20% phone, 30% scanner, 50% screenshot, with the same error rate in each group. What is the overall error now?
2. Why must the groups be a partition?

<details>
<summary>Answers</summary>

1. $0.2 \times 0.05 + 0.3 \times 0.02 + 0.5 \times 0.20 = 0.116$. The reader did not get worse at any kind of image, yet its overall error roughly doubled.
2. Overlapping groups would count some cases twice, and missing groups would leave some out.

</details>

### 7. Independence

Two events are independent when learning that one happened tells you nothing about the other: $P(A \mid B) = P(A)$. Putting this into the product rule gives the **definition**, which treats both events alike and also covers probability $0$:

```math
A \text{ and } B \text{ are independent} \quad\Longleftrightarrow\quad P(A \cap B) = P(A)\,P(B).
```

*Example.* Of $400$ app users, $100$ pay, $160$ use dark mode, and $40$ do both. For a random user, $P(\text{paid}) \times P(\text{dark}) = 0.25 \times 0.4 = 0.1$ and $P(\text{both}) = 40/400 = 0.1$, so the two are independent: a quarter of users pay, among dark-mode users too. The support tickets fail the test, since $P(\text{solved} \mid \text{chat}) = 0.75$ but $P(\text{solved}) = 0.58$.

Sometimes you **check** independence from known numbers, as here. Often you **assume** it because of how things work (two sensors with no shared parts), and then multiply. If $A$ and $B$ are independent, so are $A$ and $B^c$, because $`P(A \cap B^c) = P(A) - P(A)P(B) = P(A)\,P(B^c)`$.

> [!WARNING]
> **Disjoint is not independent.** A request cannot both succeed and time out. If each has positive probability, then $P(A \cap B) = 0$ while $P(A)P(B) > 0$. Such events are dependent, because seeing one rules the other out.

**Pairwise and mutual independence.** Three or more events are **mutually independent** if the product rule holds for every group of them: every pair, every triple, and so on. Checking pairs only (**pairwise independence**) is weaker. Send two independent random bits, each $0$ or $1$ with equal chance, plus a **parity bit** that is $1$ exactly when the two differ. The four equally likely messages are $000$, $011$, $101$, $110$. Let $E_k$ be "bit $k$ is 1". Each $P(E_k) = 1/2$, and each pair happens together in one message of four, $1/4 = 1/2 \times 1/2$. But all three never happen together: $0 \ne 1/8$. Any two bits tell you the third.

**Conditional independence.** $A$ and $B$ are **conditionally independent given $C$**, where $P(C) > 0$, if

```math
P(A \cap B \mid C) = P(A \mid C)\,P(B \mid C).
```

*Example.* A system is overloaded with probability $0.2$. Under overload, each of two services is slow with probability $0.5$; otherwise with probability $0.1$. Once you know the load, the services behave independently (we assume this, both with and without overload). Without knowing it, use total probability:

- $P(\text{service 1 slow}) = 0.2 \times 0.5 + 0.8 \times 0.1 = 0.18$, and the same for service 2.
- $P(\text{both slow}) = 0.2 \times 0.5^2 + 0.8 \times 0.1^2 = 0.058$.

Since $0.18^2 = 0.0324 \ne 0.058$, the two are dependent. A slow service 1 hints at overload, which raises $P(\text{service 2 slow})$ to $0.058/0.18 \approx 0.32$. It can also go the other way: the two message bits are independent, but given the parity bit, one determines the other.

**Check yourself**

1. $P(A) = 0.5$, $P(B) = 0.4$, and $A$, $B$ are independent. Find $P(A \cup B)$.
2. Each of three independent backups works with probability $0.9$. What is the probability that at least one works?

<details>
<summary>Answers</summary>

1. $0.5 + 0.4 - 0.5 \times 0.4 = 0.7$.
2. $1 - 0.1^3 = 0.999$ (complement of "all three fail"; mutual independence lets us multiply).

</details>

### 8. Estimating probabilities by simulation

When a probability is hard to work out, let the computer run the experiment many times. If $A$ happens in $m$ of $n$ independent trials, the estimate is $\hat p = m/n$, the **relative frequency**. The **law of large numbers** says that $\hat p$ settles towards $P(A)$ as $n$ grows.

To simulate an event of probability $0.3$, draw a uniform random number between $0$ and $1$ and check whether it is below $0.3$. For a conditional probability, simulate everything, keep only the trials where the condition holds, and take the fraction among those.

![Five coloured curves of the fraction of late deliveries against the number of simulated deliveries. They jump widely at first and close in on the dashed line at 0.19.](assets/running-frequency.png)
*Five random seeds give five different paths, and all of them narrow towards the exact value.*

How close can you expect to be? For independent trials with $P(A) = p$, the typical size of the gap $\hat p - p$ is about $\sqrt{p(1-p)/n}$ (the reason is a variance calculation, covered in [expectation, variance, and covariance](../expectation-variance-and-covariance/README.md)). For $p = 0.19$ that is about $0.039$ with $100$ trials and $0.0039$ with $10000$. To shrink the gap tenfold you need a hundred times more trials.

**Check yourself**

1. You want the typical gap to be half as large. How many times more trials do you need?
2. An event has probability $0.001$. Why is $1000$ trials a poor choice for estimating it?

<details>
<summary>Answers</summary>

1. Four times, since the gap shrinks like $1/\sqrt{n}$.
2. You expect only about one success, and seeing none at all is quite likely (about 37%, from $0.999^{1000}$). The typical gap, about $0.001$, is as large as the quantity itself.

</details>

## The same ideas in Python

Events are Python sets, and `Fraction` keeps the arithmetic exact.

```python
from fractions import Fraction

omega = set(range(1, 13))                      # the 12 songs
A = {2, 3, 5, 8, 11}                           # instrumental
B = {3, 6, 8, 9}                               # long
P = lambda event: Fraction(len(event), len(omega))

print("union:", sorted(A | B), "  intersection:", sorted(A & B), "  not A:", sorted(omega - A))
print("P(A or B) =", P(A | B), "=", P(A) + P(B) - P(A & B))
print("P(B | A) =", P(A & B) / P(A), "  P(A | B) =", P(A & B) / P(B))
```

```text
union: [2, 3, 5, 6, 8, 9, 11]   intersection: [3, 8]   not A: [1, 4, 6, 7, 9, 10, 12]
P(A or B) = 7/12 = 7/12
P(B | A) = 2/5   P(A | B) = 1/2
```

Next, the delivery tree is simulated. Indexing with `rain[late]` keeps only the late trials.

```python
import numpy as np

rng = np.random.default_rng(0)
for n in [100, 10_000, 1_000_000]:
    rain = rng.random(n) < 0.3
    late = rng.random(n) < np.where(rain, 0.4, 0.1)
    print(f"n = {n:>9,}   P(late) ~ {late.mean():.4f}   P(rain | late) ~ {rain[late].mean():.4f}")
print(f"exact         P(late) = {0.19:.4f}   P(rain | late) = {0.12 / 0.19:.4f}")
```

```text
n =       100   P(late) ~ 0.1500   P(rain | late) ~ 0.6000
n =    10,000   P(late) ~ 0.1845   P(rain | late) ~ 0.6238
n = 1,000,000   P(late) ~ 0.1898   P(rain | late) ~ 0.6316
exact         P(late) = 0.1900   P(rain | late) = 0.6316
```

## Common mistakes

- **Treating $P(A \mid B)$ as $P(B \mid A)$.** The share of beginners who fail is a different number from the share of failures who are beginners.
- **Using $\lvert A\rvert / \lvert\Omega\rvert$ when outcomes are not equally likely.** A parcel is either late or on time, two outcomes, yet neither has probability $1/2$.
- **Adding probabilities of events that overlap.** Subtract the intersection.
- **Confusing disjoint with independent.** Disjoint events with positive probability are always dependent.
- **Multiplying without a reason.** $P(A \cap B) = P(A)P(B)$ needs independence. Otherwise the second factor must be conditional.
- **Mixing up ordered and unordered counts.** The top and bottom of $\lvert A\rvert / \lvert\Omega\rvert$ must be counted the same way.

## Why this matters for AI/ML

### A classifier's output is a conditional probability

When a spam filter outputs $0.92$, it is estimating $P(\text{spam} \mid \text{this email's content})$. The estimate can be wrong. A model is **well calibrated** if, among all emails it scores near $0.9$, about 90% really are spam, which you can check by filtering and counting as in section 4.

### A language model is the chain rule

A language model scores a sentence by building it one piece at a time:

```math
P(\text{please restart the router}) = P(\text{please})\,P(\text{restart} \mid \text{please})\,P(\text{the} \mid \text{please restart})\,P(\text{router} \mid \text{please restart the}).
```

This is exact, by section 5. With invented factors $0.02$, $0.1$, $0.5$, and $0.08$, the product is $0.00008$. The modelling work lies in estimating each factor. A **bigram** model keeps only the previous word, which assumes that the earlier words do not matter once you know it. In contrast, [transformers](../../../deep-learning/transformers/README.md) let each prediction look at a long stretch of earlier text. (Real models work with word pieces called tokens.) The notebook builds a toy bigram model.

### Naive Bayes assumes conditional independence

A [naive Bayes classifier](../../../machine-learning/logistic-regression-and-naive-bayes/README.md) assumes that, given the class, the words of an email appear independently of each other. Then $P(\text{words} \mid \text{spam})$ is a product of one small probability per word, each easy to estimate by counting. The assumption is rarely true (words come in phrases), but the classifier is often useful anyway. Section 7 shows why "given the class" matters: words that are independent within each class can still be dependent overall.

### Multiply many probabilities and you need logs

A long product of numbers below $1$ soon becomes too small for the computer to store, and turns into exactly $0$. This is called **underflow**. Since $\log(ab) = \log a + \log b$, programs add logarithms instead. The logarithm is increasing, so comparing log-probabilities gives the same winner as comparing probabilities.

```python
probs_a = np.full(500, 0.10)          # 500 words, each with probability 0.10
probs_b = np.full(500, 0.11)
print("products:", np.prod(probs_a), np.prod(probs_b))
print("log sums:", np.log(probs_a).sum().round(1), np.log(probs_b).sum().round(1))
```

```text
products: 0.0 0.0
log sums: -1151.3 -1103.6
```

### Random splits assume independent examples

A test set estimates how a model does on new data, which works when test examples are independent of the training examples. Suppose $1000$ photos come in $500$ near-identical pairs and you put a random $800$ in training. For any test photo, its twin is equally likely to be any of the other $999$, so it is in the training set with probability $800/999 \approx 0.80$. The model can then score well by remembering twins. Split by group (all photos of one object, patient, or user on the same side). Splitting and cross-validation are taught in [kNN and model evaluation](../../../machine-learning/knn-and-model-evaluation/README.md).

## Summary

- An experiment has a sample space; events are subsets of it, combined with union, intersection, and complement.
- Probability is non-negative, totals $1$, and adds over disjoint events. The complement rule and inclusion-exclusion follow.
- With equally likely outcomes, probability is counting: decide whether order matters and whether items repeat.
- $P(A \mid B) = P(A \cap B)/P(B)$ shrinks the sample space to $B$. Rearranged, it gives the product and chain rules, and summed over a partition it gives total probability.
- Independence means $P(A \cap B) = P(A)P(B)$. It differs from disjointness, pairwise is weaker than mutual, and it can appear or vanish when you condition.
- Simulation estimates any of these, with a typical gap that shrinks like $1/\sqrt{n}$.

The next topic, [random variables](../random-variables/README.md), attaches numbers to outcomes so that you can talk about averages and spread.

## Further reading

Chapter pointers and free links are in [resources.md](resources.md).

## Practice

- [Notebook](notebook.ipynb): runnable versions of every idea above. It follows the lesson:

  | Lesson section | Notebook section |
  |---|---|
  | 1. Events; 2. Axioms | 1. Sample spaces as sets, 2. Checking the rules |
  | 8. Simulation (used from here on) | 3. Running frequencies |
  | 3. Counting | 4. Counting by enumeration, 7. ID collisions |
  | 4. Conditional probability | 5. Filtering simulated rows |
  | 5. Product and chain rules; 6. Total probability | 6. Trees and total probability |
  | 7. Independence | 8. Pairwise, mutual, and conditional independence |
  | Why this matters for AI/ML | 9. A toy bigram model, 10. Logs and underflow |

- [Exercises](exercises/problems.md) (with [solutions](exercises/solutions.md)): eleven problems, easy to harder.
- [Assignment](assignment.md): take a table of $2000$ invented messages, compute joint, marginal, and conditional probabilities, test independence, and confirm a result by simulation.

---

[← Previous: Applications and Project](../../calculus-and-optimization/applications-and-project/README.md) | [Next: Random Variables →](../random-variables/README.md)
