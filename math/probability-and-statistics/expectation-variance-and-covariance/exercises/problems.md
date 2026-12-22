# Exercises: Expectation Variance and Covariance

Eleven problems, easy to harder. Do the first ten on paper (a calculator is fine, and the [notebook](../notebook.ipynb) only to check), then do the last one in code. Worked answers are in [solutions.md](solutions.md). Give each problem a real attempt before you open them.

Back to the [topic](../README.md).

## One variable

**1. A smart lock.** The number $X$ of failed fingerprint reads before a lock opens takes the values $0, 1, 2, 3$ with probabilities $0.5, 0.25, 0.15, 0.1$.

- (a) Find the mean, variance and standard deviation of $X$.
- (b) Opening takes $T = 4X + 1$ seconds. Find the mean and standard deviation of $T$.
- (c) Compute $`E[1/(1+X)]`$ and compare it with $`1/(1+E[X])`$.

**2. A late bus.** The lateness $X$ of a bus, in minutes, has density $f(x) = (10 - x)/50$ on $[0, 10]$ and $0$ elsewhere. Check that it is a density, then find its mean, variance, standard deviation and $P(X > E[X])$. Why is that probability not $`0.5`$?

**3. Traffic.** A courier drives $30$ km. On half of the days the average speed is $20$ km/h, on the other half $60$ km/h. Find the travel time at the average speed, and the average travel time in minutes. Which inequality from the lesson explains the order?

**4. Sensor spikes.** A sensor takes $20$ readings. Each is a spike with probability $0.1$, independently.

- (a) Find the mean and variance of the number of spikes.
- (b) Let $B$ count the pairs of neighbouring readings that are both spikes. Find $E[B]$ using indicators. Are your indicators independent?
- (c) Harder: find $\mathrm{Var}(B)$.

**5. Skewed costs.** A request costs $1$ credit with probability $0.9$ and $11$ credits with probability $0.1$. Find the mean, variance, skewness and kurtosis.

**6. Moment generating functions.**

- (a) A variable has $M(t) = 0.5 + 0.3e^{2t} + 0.2e^{-t}$. Find its mean and variance by differentiating. Which distribution is it?
- (b) Find the MGF of a $\text{Bernoulli}(p)$ variable. Use it to write down the MGF of $\text{Binomial}(n, p)$, and get the mean from it.
- (c) Is the sum of independent $\text{Binomial}(3, 0.2)$ and $\text{Binomial}(5, 0.2)$ variables binomial? What changes if the second has $`p = 0.5`$?

## Several variables

**7. Notifications.** For a random user of an app, $X$ says whether notifications are on ($`1`$) or off ($`0`$), and $Y$ is the number of visits today.

| | $Y=0$ | $Y=1$ | $Y=2$ |
|---|---|---|---|
| $X=0$ | $0.20$ | $0.15$ | $0.05$ |
| $X=1$ | $0.10$ | $0.25$ | $0.25$ |

- (a) Find $\mathrm{Cov}(X, Y)$ and the correlation. (b) Find $\mathrm{Var}(X + Y)$ from the formula, and again from the distribution of $X + Y$. (c) Does the result show that turning notifications on causes more visits?
- (d) Now let $X$ be uniform on $`\{1, 2, 3\}`$ and let $Y = 1$ if $X = 2$, else $0$. Show that $\mathrm{Cov}(X, Y) = 0$ although $Y$ is a function of $X$.

**8. A covariance matrix.** Two features have variances $9$ and $4$ and covariance $-3$.

- (a) Find the correlation. (b) Find the variance of the score $2X_1 + 3X_2$. (c) Find the covariance matrix of $(X_1 + X_2, X_1 - X_2)$. (d) Find the eigenvalues of $\Sigma$. (e) Which weight $w$ gives $wX_1 + (1-w)X_2$ the smallest variance, and what is it?

**9. Three kinds of user.** Sessions come from free users ($`70\%`$, mean length $4$ minutes, standard deviation $`2`$), paying users ($`25\%`$, mean $12$, standard deviation $`4`$) and staff ($`5\%`$, mean $30$, standard deviation $`10`$). Find the mean and variance of the length of a random session. Which group contributes most to the between-groups part?

**10. Downloads.** Download sizes have mean $8$ MB and standard deviation $12$ MB. Take $144$ independent downloads.

- (a) Find the mean and standard deviation of the total. (b) Approximate $P(\text{total} > 1400 \text{ MB})$. (c) What does Chebyshev say about the total missing its mean by $248$ MB or more? (d) How many downloads make the standard deviation of the average at most $0.5$ MB? (e) Could a single download size be normal?

## Code

**11. Averaging correlated models.** Eight models predict a number. Each error is $`0.5 + \sqrt{\rho}\,Z_0 + \sqrt{1-\rho}\,Z_i`$, where $Z_0, Z_1, \dots, Z_8$ are independent standard normals and $Z_0$ is shared.

- (a) Show that each error has mean $0.5$ and variance $1$, and that two errors have correlation $\rho$.
- (b) Simulate $200000$ cases for $\rho = 0, 0.3, 0.8$. Compare the variance of the averaged error with $\rho + (1-\rho)/8$.
- (c) Also report the mean and the mean squared error of the average. What can averaging not remove?
