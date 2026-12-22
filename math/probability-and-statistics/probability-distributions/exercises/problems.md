# Exercises: Probability Distributions

Ten problems, easy to harder. Do the first nine on paper (a calculator is fine, and `scipy.stats` or the [notebook](../notebook.ipynb) only to check), then do the last one in code. Worked answers are in [solutions.md](solutions.md). Give each problem a real attempt before you open them.

Back to the [topic](../README.md).

## One variable

**1. Name the family.** For each quantity, name a family and give its parameters where the story fixes them.

- (a) Whether one login attempt succeeds, with success probability $0.97$.
- (b) The number of blurry photos among $20$ uploads, each blurry with probability $0.1$, independently.
- (c) The number of support tickets opened in an hour, at an average of $6$ per hour, independently.
- (d) The time in hours until the next ticket in (c).
- (e) The time in hours until the fourth ticket in (c).
- (f) An unknown fraction of visitors who click a button, before you have seen any data.

**2. Binomial.** A script sends $12$ requests. Each times out with probability $0.05$, independently. Find the probability that (a) none time out, (b) at least two time out. (c) Give one realistic reason why the binomial model could fail here.

**3. Poisson.** Print jobs reach a shared printer at $4$ per hour, one at a time and independently.

- (a) Find the probability of no job in $30$ minutes.
- (b) Find the probability of at least $3$ jobs in one hour.
- (c) A newsletter goes to $500$ addresses and each bounces with probability $0.004$, independently. Use a Poisson approximation to find the probability of at most one bounce, and compare with the exact binomial value.

**4. Exponential.** The wait for a reply in a chat is exponential with mean wait $5$ minutes. (a) What is the rate? (b) Find $P(T > 10)$. (c) Find $P(T > 15 \mid T > 10)$. (d) Find the median wait, the time $m$ with $P(T \le m) = 0.5$.

**5. Normal.** A model's response time in milliseconds is $N(120, 15^2)$. Find (a) $P(X \lt 90)$, (b) $P(105 \lt X \lt 150)$, (c) the time that $`99\%`$ of responses beat. (d) Give the `scipy.stats` call for this distribution.

**6. Gamma and beta.**

- (a) Backups of a database start at random moments, at a rate of $2$ per day (a Poisson process). Find the probability that the second backup from now takes more than $2$ days.
- (b) $X \sim \text{Beta}(3, 1)$. Write its density, check that it has area $1$, and find $P(X > 0.8)$.

## Two variables

**7. A joint table.** For a delivery, $X$ is the time of day and $Y$ is whether it was late ($1$) or on time ($0$).

| | $Y=0$ | $Y=1$ |
|---|---|---|
| morning | $0.27$ | $0.03$ |
| afternoon | $0.32$ | $0.08$ |
| evening | $0.21$ | $c$ |

(a) Find $c$. (b) Find both marginals. (c) Find $P(Y=1 \mid X=x)$ for each time of day, and $P(X = \text{evening} \mid Y = 1)$. (d) Are $X$ and $Y$ independent? Look at the afternoon and late cell before you answer.

**8. A joint density.** Let $f(x, y) = 8xy$ on $0 \lt x \lt y \lt 1$, and $0$ elsewhere.

- (a) Check that the total probability is $1$. (b) Find both marginal densities. (c) Find the conditional density of $X$ given $Y = y$. (d) Are $X$ and $Y$ independent? (e) Find $P(X + Y \lt 1)$.

**9. The first reply wins.** Two servers are asked the same question. Their reply times $T_1 \sim \text{Exp}(2)$ and $T_2 \sim \text{Exp}(3)$ (rates per second) are independent. Let $M = \min(T_1, T_2)$.

- (a) Show that $M$ is exponential and give its rate. (Hint: $M > t$ exactly when both exceed $t$.)
- (b) Find $P(M > 0.5)$.
- (c) Find the probability that server 1 replies first, using the joint density.

## Code

**10. Build a bivariate normal.** Let $Z_1, Z_2$ be independent $N(0, 1)$ and set $U = Z_1$, $`V = \rho Z_1 + \sqrt{1 - \rho^2}\,Z_2`$. This pair is bivariate normal with tilt $\rho$. Take $\rho = 0.6$ and draw $10^6$ pairs with a seeded generator.

- (a) Check that $V$ on its own looks like $N(0, 1)$, by comparing $P(V \le 1)$ with $\Phi(1)$.
- (b) Estimate $P(V > 1 \mid U \approx 1)$ from the pairs with $|U - 1| \lt 0.02$, and compare with the value from the slice formula in the [lesson](../README.md#11-the-bivariate-normal).
- (c) Estimate $P(U > 0, V > 0)$. What would it be if $U$ and $V$ were independent?
