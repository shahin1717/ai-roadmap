# Exercises: Probability Basics

Eleven problems, easy to harder. Do the first ten on paper (use a calculator or the [notebook](../notebook.ipynb) only to check), then do the last one in code. Worked answers are in [solutions.md](solutions.md). Give each problem a real attempt before you open them.

Back to the [topic](../README.md).

## Events and the axioms

**1. Parcel lockers.** A parcel goes into a small (S), medium (M), or large (L) locker, and it is either collected today (y) or not (n).

(a) Write the sample space. (b) Let $A$ be "medium or large locker" and $B$ be "collected today". List $A \cap B^c$ and $A \cup B$. (c) Give a partition of $\Omega$ with three events.

**2. Phone and web.** In a given week a user opens an app on the phone with probability $0.55$, on the web with probability $0.40$, and on both with probability $0.15$. Find the probability of (a) at least one of the two, (b) neither, (c) exactly one.

**3. Is this possible?**

(a) A load monitor reports "low", "medium", "high" with probabilities $0.5$, $0.6$, and $-0.1$. These add to $1$. Why is it still not a probability?

(b) $P(A) = 0.7$ and $P(B) = 0.6$. What are the smallest and largest possible values of $P(A \cap B)$?

## Counting

**4. Jobs on GPUs.** A team has $8$ identical GPUs, numbered $1$ to $8$.

(a) In how many ways can three different jobs (train, evaluate, export) be given to three different GPUs? (b) In how many ways can a set of $3$ GPUs be reserved? (c) Five jobs each pick a GPU on their own, and several may pick the same one. How many assignments are there? (d) If every GPU is equally likely for every job, what is the probability that no two of the five jobs share a GPU?

**5. A random batch.** A small dataset has $20$ examples, $6$ of them positive. A batch of $5$ is drawn at random without replacement. Find the probability that the batch contains (a) no positive example, (b) at least one, (c) exactly two.

## Conditional probability, products, and totals

**6. Exercise and sleep.** A tracker recorded $300$ days.

| | Slept well | Slept badly | Total |
|---|---|---|---|
| Exercised | 72 | 48 | 120 |
| Did not exercise | 90 | 90 | 180 |
| Total | 162 | 138 | 300 |

A day is picked at random. (a) Find $P(\text{well})$, $P(\text{well} \mid \text{exercised})$, and $P(\text{exercised} \mid \text{well})$. (b) Are exercising and sleeping well independent? (c) Does the table show that exercise makes this person sleep better?

**7. Signing in.** A password is typed correctly with probability $0.92$. If it is correct, a one-time code arrives with probability $0.97$. If the code arrives, it is entered in time with probability $0.90$. Signing in needs all three steps. Find the probability that (a) signing in succeeds, (b) the password is correct but the code never arrives, (c) the code arrives but is entered too late.

**8. An unknown mix.** A translation model makes an error on 10% of English requests and on 25% of requests in other languages. Its overall error rate is 13%. (a) What share of the requests is in English? (b) What English share would give an overall error rate of 20%?

## Independence

**9. Smoke detectors.** Each detector notices a fire with probability $0.7$, and the detectors work independently of each other.

(a) How many detectors are needed so that at least one notices with probability at least $0.99$?

(b) Now all detectors share a power supply, which is down with probability $0.02$. If it is down, none of them notices. If it is up, they behave as in (a). What is the probability that at least one of $n$ detectors notices? Can it reach $0.99$?

(c) With two detectors and the shared supply, are the events "detector 1 misses" and "detector 2 misses" independent?

**10. A product that misleads.** Return to the playlist of $12$ songs, each equally likely. Let $`A = \{1,2,3,4,5,6\}`$, $`B = \{1,2,3,4,7,8\}`$, and $`C = \{1,9,10,11\}`$. Show that $P(A \cap B \cap C) = P(A)P(B)P(C)$. Then check every pair. Are the three events mutually independent?

## Code

**11. ID collisions.** A service gives each new object a random ID, chosen uniformly from $`N = 10\,000`$ values, without checking whether it is taken. A **collision** means that at least two objects got the same ID.

(a) Derive the probability of no collision among $k$ objects, and write `p_collision(k, N)`.
(b) Find the smallest $k$ for which a collision is more likely than not.
(c) Check your answer to (b) by simulating $`20\,000`$ batches with `np.random.default_rng`.
(d) There are $\binom{k}{2}$ pairs of objects, and each pair collides with probability $1/N$. Explain why $\binom{k}{2}/N$ can never be smaller than the true collision probability, and compare the two at $k = 50$.
