# Exercises: Random Variables

Ten problems, easy to harder. Do the first nine on paper (use a calculator or the [notebook](../notebook.ipynb) only to check), then do the last one in code. Worked answers are in [solutions.md](solutions.md). Give each problem a real attempt before you open them.

Back to the [topic](../README.md).

## Outcomes, PMFs and CDFs

**1. From outcomes to a PMF.** An app sends a reminder twice, as a push notification (arrives with probability $0.9$) and as a text message (arrives with probability $0.7$), independently. Let $Y$ be a delivery score: $3$ points if the push arrives plus $1$ point if the text arrives.

(a) List the four outcomes with their probabilities and values of $Y$. (b) Write the PMF of $Y$ and its support. (c) Find $P(Y \ge 3)$.

**2. An unknown constant.** The number of adverts $K$ on a page has $p(k) = c k^2$ for $k = 1, 2, 3$. (a) Find $c$. (b) Find $P(K \le 2)$ and $P(K > 1)$. (c) What is $F(2.7)$?

**3. Reading a staircase.** A variable $X$ has this CDF.

| $x$ | below $0$ | $[0, 2)$ | $[2, 5)$ | $[5, 6)$ | $6$ and above |
|---|---|---|---|---|---|
| $F(x)$ | 0 | 0.15 | 0.55 | 0.85 | 1 |

(a) Find the PMF. (b) Find $P(X \le 2)$, $P(X < 2)$, $P(2 < X \le 5)$ and $P(2 \le X \le 5)$. (c) What is the median? (d) A sampler draws $u = 0.7$ from $\text{Uniform}(0, 1)$. Which value of $X$ does it return?

**4. Valid or not?** For each, say whether it is what it claims to be, and why.

(a) A PMF: $p(k) = (k - 2)/5$ for $k = 1, 2, 3, 4, 5$. (b) A density: $f(x) = 3$ on $[0, \tfrac13]$, else $0$. (c) A CDF: $0$ for $x < 0$, then $x/2$ for $0 \le x < 1$, then $1$ for $x \ge 1$. (d) A CDF: $0$ for $x < 0$, then $1 - x$ for $0 \le x \le 1$, then $1$. (e) A density: $f(x) = x$ on $[-1, 1]$, else $0$.

## Densities and quantiles

**5. Normalise, integrate, invert.** A variable has $f(x) = c(1 + x)$ on $[0, 3]$ and $0$ elsewhere. (a) Find $c$. (b) Find the CDF for all $x$. (c) Find $P(1 < X \le 2)$. (d) Find the median.

**6. Units.** A delay $X$ is uniform on $0.05$ to $0.25$ seconds. (a) What is its density, with units? (b) Find $P(X = 0.1)$ and $P(0.1 \le X \le 0.15)$. (c) Let $Y = 1000X$, the delay in milliseconds. Find $f_Y$. (d) A program reports the natural log of the density at an observed delay. By how much do the values in seconds and milliseconds differ?

**7. Latency percentiles.** A response time $T$, in units of $100$ milliseconds, has $F(t) = t^2/(t^2 + 9)$ for $t \ge 0$ and $0$ for $t < 0$. (a) Check that $F$ starts at $0$, increases and tends to $1$. (b) Find the density. (c) Find $Q(q)$. (d) Report the p50, p90 and p99 in milliseconds. (e) Find $P(3 < T \le 9)$.

## Transformations

**8. A monotonic function.** $X \sim \text{Uniform}(0, 2)$ and $Y = e^X$. (a) Find the CDF of $Y$. (b) Find the density with the change-of-variables formula and check that it has area $1$. (c) Find the median of $Y$ and $P(Y \le 3)$.

**9. A function that is not monotonic.** $X \sim \text{Uniform}(-1, 2)$ and $Y = \lvert X \rvert$. (a) Why can you not apply the change-of-variables formula directly? (b) Find the CDF of $Y$, treating $0 \le y \le 1$ and $1 < y \le 2$ separately. (c) Find the density and the median of $Y$.

## Code

**10. A zero-inflated sampler.** A user's GPU hours $H$ on a day are $0$ with probability $0.4$. Otherwise they follow the density $h/32$ on $(0, 8]$.

(a) Write the CDF of $H$ for all $h$. (b) Work out the quantile function by hand. (c) Code a function `sample(n)` that uses only `rng.random`. (d) Draw $200000$ values and compare the empirical CDF with the true CDF at $h = 0, 2, 4, 6, 8$. (e) Report the fraction of zeros, the median and the $0.9$ quantile, both exact and from the samples.
