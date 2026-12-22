# Exercises: Bayesian Probability

Eleven problems, roughly from easier to harder. Show your steps, then compare with the [solutions](solutions.md). All numbers are invented.

## 1. Which room?

A voice assistant receives 70% of its commands in the kitchen and 30% in the car. It mishears 4% of kitchen commands and 15% of car commands. A command was misheard. What is the probability it came from the car? And if a command was understood correctly?

## 2. Duplicate listings

On a marketplace, 3% of new listings are duplicates. A detector flags 90% of duplicates and 4% of original listings.

1. Fill in a table of counts for 10,000 listings.
2. Find the precision, the probability that a flagged listing is a duplicate.
3. Find the probability that a listing that was not flagged is a duplicate.

## 3. How specific must it be?

Keep the base rate of 3% and the sensitivity of 90% from problem 2. What specificity is needed for the precision to reach 80%?

## 4. Two clues about a leak

On a given night the prior probability of a water leak in a building is 0.02. A humidity alarm sounds on 90% of nights with a leak and 10% of nights without. The water meter shows flow at 3 a.m. on 70% of leak nights and 5% of other nights. Assume the two clues are conditionally independent given whether there is a leak.

1. The alarm sounds and the meter shows flow. Find the probability of a leak using odds.
2. The alarm sounds but the meter shows no flow. Find the probability now.
3. Name one way the independence assumption could fail.

## 5. A grid for a chatbot

You think the share of chatbot answers that get a thumbs up is 0.4, 0.6 or 0.8, each equally likely. Of 6 answers, 5 get a thumbs up. Find the posterior over the three values and the probability that the next answer gets a thumbs up.

## 6. A likelihood is not a density

Both of 2 test devices pass an update. Let $\theta$ be the pass rate.

1. Write the likelihood and integrate it over $\theta$ from 0 to 1.
2. With a flat prior, find the posterior density.
3. Find the posterior mean, the MAP and $P(\theta > 0.5)$.

## 7. On-time deliveries

Your prior for the on-time rate of a courier is $\text{Beta}(8, 2)$. Of the next 20 deliveries, 13 are on time.

1. What is the posterior?
2. Find its mean and MAP.
3. Write the mean as a weighted average of the prior mean and the observed proportion.
4. Find the probability that the next two deliveries are both late.

## 8. A sensor offset

A temperature sensor may read too high or too low by a fixed offset $\mu$. Your prior is $\mu \sim N(0, 2^2)$ degrees. Each comparison with a reference thermometer gives the offset plus noise from $N(0, 3^2)$. Nine comparisons average 1.5 degrees.

1. Find the posterior and a 95% credible interval.
2. How many comparisons in total would bring the posterior standard deviation down to 0.5 or less?

## 9. Bug reports per day

The number of bug reports per day is Poisson with unknown rate $\lambda$. The prior is gamma with shape 2 and rate 1. Three days bring 3, 5 and 4 reports.

1. What is the posterior, and its mean?
2. Find the probability of no reports tomorrow. You may use this fact: for a gamma variable with shape $\alpha$ and rate $\beta$, the average of $e^{-\lambda}$ is $(\beta/(\beta+1))^\alpha$.

## 10. Why is the phone offline?

A phone is offline ($`O`$) possibly because its battery is flat ($`F`$) or because there is no signal ($`N`$). The network is $F \to O \leftarrow N$, with $P(F=1) = 0.05$, $P(N=1) = 0.2$ and:

| $F$, $N$ | 0, 0 | 1, 0 | 0, 1 | 1, 1 |
|---|---|---|---|---|
| $P(O=1 \mid F, N)$ | 0.01 | 0.9 | 0.7 | 0.95 |

1. Write the factorisation and count the parameters. How many would a full joint table need?
2. Find $P(F=1 \mid O=1)$.
3. Find $P(F=1 \mid O=1, N=1)$ and $P(F=1 \mid O=1, N=0)$. Explain the difference in one or two sentences.

## 11. Coding: a prior with no formula

A grid can handle any prior. Let $\theta$ be a success rate, with 9 successes in 20 trials. Use a prior shaped like a triangle: it rises in a straight line from 0 at $\theta = 0$ to its peak at $\theta = 0.2$, then falls in a straight line to 0 at $\theta = 1$.

1. Compute the posterior on a fine grid with NumPy.
2. Report the posterior mean, a 95% equal-tailed interval and $P(\theta > 0.5)$.
3. Repeat with a flat prior and check your code against the exact beta posterior from `scipy.stats`.
