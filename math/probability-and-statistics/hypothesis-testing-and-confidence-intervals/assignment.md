# Assignment: Ship It or Not?

Your team wants to ship two changes: a new signup screen in an app, and a new spam filter. You have the results of an A/B test and of both filters scored on the same emails. Decide what the data support and explain it to someone who does not know statistics. It takes about 90 minutes and needs NumPy and SciPy. Back to the [topic](README.md).

## The data

The data are invented. This function creates them. Run it and work from the arrays it returns. The numbers inside the function are the "truth", so try not to study them until you have finished.

```python
import numpy as np


def make_data(seed=8):
    rng = np.random.default_rng(seed)
    # experiment: 8000 new users, each assigned to one screen by a coin flip
    arm = rng.integers(0, 2, 8000)                                  # 0 old, 1 new
    platform = rng.choice(4, size=8000, p=[0.40, 0.30, 0.20, 0.10])  # android, ios, web, tablet
    base = np.array([0.11, 0.14, 0.09, 0.12])[platform]
    lift = np.array([0.030, 0.012, 0.010, 0.0])[platform]
    signed_up = (rng.random(8000) < base + lift * arm).astype(int)
    minutes = rng.gamma(2.0, 3.0, 8000) * np.where(arm == 1, 1.02, 1.0)
    # two spam filters scored on the same 1500 emails
    hard = rng.random(1500)
    a_ok = (hard + rng.normal(0, 0.15, 1500) < 0.93).astype(int)
    b_ok = (hard + rng.normal(0, 0.15, 1500) < 0.955).astype(int)
    return arm, platform, signed_up, minutes, a_ok, b_ok


arm, platform, signed_up, minutes, a_ok, b_ok = make_data()
```

Per user you have the screen shown (`arm`), the platform, whether the user signed up and the minutes spent in the first session. Per email, `a_ok` and `b_ok` say whether filter A (current) and filter B (new) classified it correctly.

The plan written before the experiment: the main metric is the sign-up rate, the sample is $8000$ users, and the screen ships only if there is good evidence that sign-ups go up.

## Part 1: the signup screen

1. **Before computing anything,** write $H_0$ and $H_1$ for the main metric, your $\alpha$, and whether the test is one-sided or two-sided. Justify the choice in a sentence.
2. **Check the split.** Users were meant to be assigned half and half. Use a chi-square goodness-of-fit test on the two group sizes. What would a tiny p-value here tell you about the whole experiment?
3. **Main test by hand.** Compute the two sign-up rates, the pooled proportion, the standard error and $z$ on paper or with plain arithmetic. Get the p-value from `stats.norm`. Then check it against `stats.chi2_contingency(table, correction=False)` and explain how its statistic relates to your $z$.
4. **Size of the effect.** Give the lift in percentage points with a 95% interval, and as a relative change. State the assumptions behind the test and the interval.
5. **A second metric.** Compare session minutes between the screens. Say which test you chose and why, given that session times are skewed. Give an interval for the difference and Cohen's d.
6. **Power.** With about $4000$ users per screen and the pooled rate, which lift could this test detect with 80% power? Compare that with the lift you observed.

## Part 2: subgroups

7. Run the main test separately for each of the four platforms and report each lift with its interval. Which p-values are below $`0.05`$? Which survive a Bonferroni correction for four tests?
8. A colleague says: "It works on Android and iOS but hurts web, so ship it on phones only." Reply in three or four sentences, using your intervals.
9. Check with a chi-square test of independence that the platform mix is similar in the two arms. Why would a large imbalance matter?

## Part 3: the spam filter

10. Build the $2 \times 2$ table (A right or wrong against B right or wrong). Report each accuracy with a Wilson interval.
11. Choose a test for "are A and B equally accurate?" and justify it. Run it.
12. Give a 95% paired bootstrap interval for the accuracy of B minus A.

## Part 4: the decision

13. Write at most $150$ words for your manager, with no formulas and without the word "significant". Say for each change whether to ship it, what gain to expect and how sure you are, and what you would do next.

## What to hand in

A script or notebook that runs top to bottom, your written hypotheses, the hand calculation, and short answers to each task.

## Stretch (optional)

Imagine someone had checked the main test after every $1000$ users, in the order of the arrays. Compute those eight p-values. When would they have stopped with a rule "stop at $`p < 0.05`$"? Then set the four values in `lift` to zero in a copy of the function, run it with many seeds, and estimate how often that stopping rule finds an effect that is not there.
