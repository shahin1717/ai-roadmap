# Exercises: Data Visualization

Ten problems, easy to harder. Do the first six on paper. For the rest you need Python with NumPy, pandas and Matplotlib. All the data is invented. Worked answers are in [solutions.md](solutions.md); give each problem a real attempt before you open them. Back to the [topic](../README.md).

## Warm up

**1. Pick the chart.** A community swimming pool keeps records. For each question, name a chart and one thing to watch for.

1. How long do visits last?
2. Which of the 9 swimming classes has the most members?
3. Do warmer days bring more swimmers?
4. How did monthly visits change over five years?
5. What share of visits use the small pool, the main pool and the sauna, if each visit counts once?
6. Is the pattern of visits over a day the same on all seven weekdays?

**2. A cut axis.** Two lanes were used by 52 and 55 swimmers. A chart draws them as bars on an axis that starts at 50.

1. How long is each bar, in axis units, and what ratio does a reader see?
2. What is the true ratio?
3. Give two honest ways to make the difference of 3 visible.

**3. Circles.** A map shows each pool's visitors as a circle: 40 thousand for one pool, 90 thousand for another. The designer makes the **radius** proportional to the visitors.

1. What is the ratio of the two areas?
2. What should the ratio of the radii be so that the areas are honest?

**4. Error bars by hand.** Nine swimmers took these minutes to finish a set: 4, 6, 5, 7, 3, 5, 6, 4, 5. Find the mean, the standard deviation (divide by $n - 1$), the standard error and a 95% confidence interval for the mean. The $t$ multiplier for 8 degrees of freedom is 2.306. Which of SD and SE answers "how different are swimmers from each other?"

**5. Log scales.** A chart has a log y axis with equally spaced ticks at 1, 10, 100 and 1000.

1. Where between the ticks does 316 fall, roughly?
2. A quantity doubles every month. What shape is it on this axis?
3. One month has a value of 0. What happens?

**6. Two instructors.** Pass counts in a swimming test:

| Level | Instructor Ana: passed / taken | Instructor Ben: passed / taken |
|---|---|---|
| beginner | 81 / 90 | 19 / 20 |
| advanced | 2 / 10 | 24 / 80 |

Compute the pass rates per level and overall. Who would you say does better, and why does the overall figure disagree with the two levels?

## Core

**7. Bin width.** Run this to make the length in minutes of 600 visits.

```python
import numpy as np

rng = np.random.default_rng(12)
minutes = np.concatenate([rng.normal(35, 4, 350), rng.normal(62, 6, 250)]).round()
```

1. Before plotting, compute the mean. Does any swimmer stay about that long?
2. Draw histograms with 3, 20 and 300 bins. Say what each one shows and hides.
3. Draw the ECDF. How do the two groups show up in it?

**8. A grid of counts.** 3000 swimmers rate the water and the changing rooms from 1 to 5.

```python
rng = np.random.default_rng(4)
water = rng.integers(1, 6, 3000)
rooms = np.clip(water + rng.integers(-2, 3, 3000), 1, 5)
```

1. Draw a scatter plot. How many different positions can you see?
2. Build the 5 by 5 table of counts with `pd.crosstab` and draw it as a heatmap with the count written in each cell. Choose a sequential colour map and make the text readable on dark cells.

**9. Two axes, one repair.** Here are monthly ticket sales and café sales.

```python
tickets = np.array([820, 860, 905, 930, 1010, 1060])
cafe = np.array([150, 171, 186, 204, 219, 240])
```

A colleague draws them with two y axes. Replace that chart with one axis that shows both as an **index**: each series divided by its first value, times 100. Label the lines directly. Which grew faster, and by how much?

## Harder

**10. A fifth dataset.** Use `standardize` and `same_summaries` from section 1 of the [topic](../README.md).

1. Make a set of 60 points whose shape is a ring, with `r=0.0`. Check the five summaries.
2. Repeat with `r=0.6`. What happens to the ring, and why?
3. Make a set that has `r=0.6` although **every one** of five groups has a downward trend inside it. Plot it with one colour and marker per group.
