# Assignment: should the app change its reminder?

A habit-tracking app sends one reminder a day. The team wrote a new wording, variant B, and tested it against the current one, variant A. Each user saw one variant, and users act independently. The invented results:

| Variant | Users who got the reminder | Users who opened the app |
|---|---|---|
| A (current) | 400 | 47 |
| B (new) | 410 | 66 |

Before the test the team agreed to switch to B if the probability that B has the higher open rate is at least 0.95. Your job is to work out that probability, check how much it depends on your assumptions and say what the team should do.

Use NumPy, SciPy and Matplotlib. Write $\theta_A$ and $\theta_B$ for the two open rates.

## Part 1: by hand

A tiny pilot showed B to 8 users and 3 opened the app. Suppose $\theta_B$ can only be 0.1, 0.2 or 0.3, with prior probabilities 0.5, 0.3 and 0.2.

1. Make a table with columns prior, likelihood, prior × likelihood and posterior. Use a calculator, not code.
2. Find the probability that the next user opens the app.

## Part 2: on a grid

Now use the full results and let each rate take any value from 0 to 1, with a flat prior.

1. Compute both posteriors on a grid of at least 1,000 points.
2. Plot them on one set of axes.
3. Find each posterior mean from the grid.

## Part 3: with the beta formula

1. Write down both posteriors as beta distributions.
2. Add the exact densities to your plot from part 2 and confirm that they agree. Compare the means with `np.isclose`.
3. Report the mean, the MAP and a 95% equal-tailed credible interval for each variant.

## Part 4: a second prior

Past reminders in this app were opened about 12% of the time. A colleague suggests a $\text{Beta}(12, 88)$ prior for both variants.

1. In one sentence, say what this prior claims and how many users it is worth.
2. Repeat part 3 with it, and put the two sets of results in one table.
3. Explain the direction in which each mean moved.

## Part 5: comparing the variants

For each of the two priors:

1. Draw at least 1,000,000 samples from each posterior with a seeded generator. Estimate $P(\theta_B > \theta_A)$.
2. Estimate $P(\theta_B - \theta_A > 0.02)$, the chance that the gain is at least 2 percentage points.
3. Give a 95% interval for the difference $\theta_B - \theta_A$ from the samples.
4. Predict the chance that at least 70 of the next 500 users who get B open the app. `scipy.stats.betabinom` helps.

## Part 6: your conclusion

Write at most 150 words for a teammate who does not know Bayesian statistics. Say what you found, whether the team's rule tells them to switch under each prior, how big the gain may be and what you would do next. Do not use the words "prior", "posterior" or "likelihood".

## Check your work

- Each posterior in your tables and plots has total probability 1.
- Grid and formula agree to at least three decimal places.
- Running your code twice gives the same numbers.
- Your conclusion states the uncertainty and does not turn "probably better" into "better".
