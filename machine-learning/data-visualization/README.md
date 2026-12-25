# Data Visualization

**Course:** [Machine Learning](../README.md) · **Hands-on:** [notebook.ipynb](notebook.ipynb) · **Practice:** [exercises](exercises/problems.md), [assignment](assignment.md)

A town library sees that two of its branches serve reserved books in six days on average. At one of them almost everyone waits about six days. At the other, most people wait three days and the rest wait eleven. A plot of the waiting times shows the difference at a glance. Here you learn to draw pictures that show what is in the data, and to recognise the choices that make a picture mislead.

## Learning goals

By the end of this topic you can:

- show why means, variances and correlations are not enough to describe data;
- choose a chart from the question you are asking, for distributions, comparisons, relationships, time, parts of a whole and many groups;
- use position, length, colour and log scales for the jobs they do well;
- say what an error bar stands for and compute it;
- spot and repair a misleading chart, including one that hides a Simpson's paradox;
- build, label and save a figure with Matplotlib.

## Prerequisites

- First Matplotlib plots in [Python Basics](../../getting-started/python-basics/README.md#8-matplotlib-seeing-your-data) and first exploratory plots in [Data Science Stack](../data-science-stack/README.md#5-looking-before-modelling).
- [Quantiles and the median](../../math/probability-and-statistics/random-variables/README.md#6-quantiles-and-the-median), [correlation](../../math/probability-and-statistics/expectation-variance-and-covariance/README.md#6-covariance-and-correlation) and [confidence intervals](../../math/probability-and-statistics/hypothesis-testing-and-confidence-intervals/README.md#6-confidence-intervals).
- Residual plots from [Linear Regression](../linear-regression/README.md#7-residual-plots-a-log-target-and-the-assumptions).
- Python 3.10 or newer with NumPy, pandas, Matplotlib and SciPy.

## Outline

Why and what: [summaries](#1-same-numbers-different-pictures), [the question first](#2-start-with-the-question), [perception](#3-what-eyes-read-accurately). Charts by question: [distributions](#4-distributions), [comparisons](#5-comparisons), [relationships](#6-relationships), [time, parts and many groups](#7-time-parts-of-a-whole-and-many-groups). Craft: [colour](#8-colour), [log scales and uncertainty](#9-log-scales-and-uncertainty), [misleading charts](#10-charts-that-mislead), [finishing a figure](#11-finishing-a-figure). Then a [mini-project](#mini-project-one-chart-for-the-library-board).

> [!NOTE]
> **Concept ownership.** This topic teaches how to choose and judge charts. The plotting calls you met earlier are recapped and linked (see the [ownership map](../../docs/design-notes.md)).

| Left for later | Where |
|---|---|
| Missing values, outliers and duplicates | [Data cleaning](../data-cleaning/README.md) |
| Metrics for rare classes | [Imbalanced data](../imbalanced-data/README.md) |
| Plots that explain a model | [Explainability and error analysis](../explainability-and-error-analysis/README.md) |
| Projecting many features to two | [Dimensionality reduction](../dimensionality-reduction/README.md) |

## Key intuition

| Word | Meaning |
|---|---|
| figure, axes | the whole image, and one plot area inside it |
| encoding | how a value becomes something visible: position, length, colour |
| distribution | which values occur, and how often |
| overplotting | marks drawn on top of each other, so you cannot count them |
| small multiples | many small panels with the same axes, one per group |

All the data on this page is invented and describes a small town library. The figures come from the [notebook](notebook.ipynb), which has their complete code. Run the code blocks below in order in one Python session.

### 1. Same numbers, different pictures

In 1973 the statistician F. J. Anscombe published four small datasets, now called **Anscombe's quartet**. They share their means, variances, correlation and fitted line, yet their scatter plots look completely different. You can build your own such sets.

Start with any x values and any pattern of y values. Fit a straight line to the pattern and keep only what is left over. The leftover has zero correlation with x, so mixing it with x in chosen amounts gives exactly the correlation $r$ you want:

```math
z_y = r\, z_x + \sqrt{1 - r^2}\; z_e .
```

Here $z_x$ is x shifted and scaled to mean 0 and standard deviation 1, and $z_e$ is the leftover scaled the same way. Shifting and scaling $z_x$ and $z_y$ at the end sets the means and variances.

```python
import numpy as np


def standardize(v):
    return (v - v.mean()) / v.std()


def same_summaries(x_shape, pattern, r=0.6):
    zx = standardize(x_shape)
    left = pattern - pattern.mean()
    left = left - (left @ zx) / (zx @ zx) * zx          # nothing linear remains
    zy = r * zx + np.sqrt(1 - r**2) * standardize(left)
    return 20 + 4 * zx, 50 + 10 * zy                    # mean 20, sd 4; mean 50, sd 10


rng = np.random.default_rng(1)
n = 40
even = rng.uniform(0, 1, n)
groups = np.repeat([0.0, 1.0], n // 2)
lonely = np.append(rng.normal(0, 0.4, n - 1), 6.0)      # 39 close together, 1 far away
sets = {
    "line": same_summaries(even, rng.normal(0, 1, n)),
    "curve": same_summaries(even, -(even - 0.62) ** 2 + rng.normal(0, 0.008, n)),
    "groups": same_summaries(groups + rng.normal(0, 0.12, n), -2.5 * groups + rng.normal(0, 0.5, n)),
    "one point": same_summaries(lonely, rng.normal(0, 1, n)),
}
for name, (x, y) in sets.items():
    slope, intercept = np.polyfit(x, y, 1)
    print(f"{name:10s} means {x.mean():.1f} {y.mean():.1f}  variances {x.var():.1f} {y.var():.1f}  "
          f"r {np.corrcoef(x, y)[0, 1]:.2f}  line {slope:.2f}x + {intercept:.1f}")
```

```text
line       means 20.0 50.0  variances 16.0 100.0  r 0.60  line 1.50x + 20.0
curve      means 20.0 50.0  variances 16.0 100.0  r 0.60  line 1.50x + 20.0
groups     means 20.0 50.0  variances 16.0 100.0  r 0.60  line 1.50x + 20.0
one point  means 20.0 50.0  variances 16.0 100.0  r 0.60  line 1.50x + 20.0
```

![Four scatter plots with the same fitted line: a noisy straight trend, a smooth curve that rises then falls, two separate clusters, and a tight cluster with one distant point.](assets/same-summaries.png)

*Identical summaries. Only the first set is described well by its fitted line.*

In set B a curve is needed. Set C is two clusters, each with a far steeper trend of its own than the line through both. In set D the slope depends on one point.

**Check yourself:** (1) You remove the far point in set D. What would you expect of the correlation? (2) Why does the construction give an exact correlation and not an approximate one?

<details><summary>Answers</summary>

(1) It falls to near zero, because the other 39 points show no trend of their own. (2) The leftover has exactly zero correlation with $z_x$ in this sample, so the only linear part of $z_y$ is $r z_x$.
</details>

### 2. Start with the question

You draw charts for two different reasons. **Exploring** means looking for things you do not know yet. You draw many rough plots quickly, and nobody else sees them. **Explaining** means showing someone one thing you have found. You draw few charts and remove whatever does not serve that point.

In both cases, write the question down first. "Plot the loans" is not a question. "Which branch lent least last year?" is, and it points to a chart:

| Your question | Start with | Watch for |
|---|---|---|
| What values does one number take? | histogram or ECDF | bin width |
| How does that differ between groups? | box plot with points, violin | hidden humps |
| Which is bigger? | sorted bars or dots | a cut axis |
| Do two numbers move together? | scatter plot | overplotting |
| How does it change over time? | line | chosen time range |
| What makes up the whole? | sorted bars, or one stacked bar | too many slices |
| The same question for many groups? | small multiples | different axes per panel |

The answer is sometimes not a chart. One number ("loans rose 4%") belongs in a sentence, and exact values that people look up belong in a table.

**Check yourself:** (1) You have just loaded a new file. Are you exploring or explaining? (2) The director wants each branch's exact 2025 total for a budget form. Chart or table?

<details><summary>Answers</summary>

(1) Exploring. (2) A table, because the exact values will be copied into the form.
</details>

### 3. What eyes read accurately

The same numbers can be shown as positions, lengths, angles, areas or colours, and people do not read these equally well. William Cleveland and Robert McGill tested this in 1984 by asking people to judge what percentage one marked value was of another. Judgements from positions along a common scale were more accurate than judgements from lengths, and more accurate than judgements from angles.

They also proposed a fuller ranking. The lower part of it was a prediction that those experiments did not test:

| From most to least accurate | Where you see it |
|---|---|
| position on a common scale | dot plot, scatter plot, ends of bars |
| position on identical but separate scales | small multiples |
| length, direction, angle | stacked segments, line slopes, pie slices |
| area | bubble charts |
| volume, curvature | 3D shapes |
| shade and strength of colour | heatmaps |

Jeffrey Heer and Michael Bostock repeated part of the study online in 2010. Position again beat length, and area judgements were clearly worse than position. In their test, though, angle did not come out worse than length, so treat the middle of the list as approximate. The practical rule is to give your most important comparison a common scale, and to use colour where a rough reading is enough.

**Check yourself:** (1) Why is a segment in the middle of a stacked bar hard to compare across bars? (2) Which encoding would you choose to compare 12 branch totals?

<details><summary>Answers</summary>

(1) It starts at a different height in every bar, so you must judge its length without a shared baseline. (2) Position on a common scale: sorted dots, or bars that start at zero.
</details>

### 4. Distributions

A bar showing a mean throws away everything else about a group. The waiting days for reserved books show what gets lost. This block also makes the rest of the library data. Save this as `library.py`:

```python
import numpy as np
import pandas as pd

BRANCHES = ["Harbour", "Hill", "Market", "Station", "Park", "Mill", "Bridge", "Orchard"]


def make_waits(seed=3):
    """Days a reader waited for a reserved book, 200 requests per branch."""
    rng = np.random.default_rng(seed)
    harbour = rng.gamma(12, 0.5, 200)
    shelf = rng.normal(2.5, 0.7, 120)        # the book was in the building
    van = rng.normal(11.3, 1.1, 80)          # it came from another branch
    waits = np.concatenate([harbour, shelf, van]).clip(0.5).round(1)
    return pd.DataFrame({"branch": ["Harbour"] * 200 + ["Hill"] * 200, "days": waits})


def make_members(n=5000, seed=8):
    """Visits and items borrowed in one year for n members."""
    rng = np.random.default_rng(seed)
    visits = 1 + rng.poisson(rng.gamma(3, 6, n))
    studies = rng.random(n) < 0.35           # comes to sit and study
    loans = rng.poisson(visits * np.where(studies, 0.3, 2.2) * rng.gamma(20, 0.05, n))
    return pd.DataFrame({"visits": visits, "loans": loans})


def make_loans(seed=5):
    """Monthly loans per branch, January 2023 to December 2025."""
    rng = np.random.default_rng(seed)
    months = pd.date_range("2023-01-01", periods=36, freq="MS")
    base = [2500, 2150, 1900, 2350, 1600, 1750, 2050, 1450]
    growth = [0.001, 0.006, -0.004, 0.002, 0.008, -0.002, 0.000, 0.005]
    season = 1 + 0.12 * np.sin(2 * np.pi * (np.arange(36) - 3) / 12)
    table = {name: (b * season * (1 + g) ** np.arange(36) * rng.normal(1, 0.03, 36)).round()
             for name, b, g in zip(BRANCHES, base, growth)}
    return pd.DataFrame(table, index=months).astype(int)
```

```python
import matplotlib.pyplot as plt
import pandas as pd
from library import make_loans, make_members, make_waits

waits = make_waits()
harbour = waits.loc[waits["branch"] == "Harbour", "days"].to_numpy()
hill = waits.loc[waits["branch"] == "Hill", "days"].to_numpy()

for name, days in [("Harbour", harbour), ("Hill", hill)]:
    print(f"{name:8s} mean {days.mean():.2f}  median {np.median(days):.1f}  "
          f"90th percentile {np.quantile(days, 0.9):.1f}  within 7 days {np.mean(days <= 7):.0%}")
print("2 bins:", np.histogram(hill, bins=[0, 8, 16])[0])
print("4 bins:", np.histogram(hill, bins=[0, 4, 8, 12, 16])[0])
```

```text
Harbour  mean 6.16  median 6.0  90th percentile 8.5  within 7 days 71%
Hill     mean 6.12  median 3.2  90th percentile 12.2  within 7 days 60%
2 bins: [121  79]
4 bins: [119   2  55  24]
```

A **histogram** cuts the number line into intervals called bins and counts the values in each. With two wide bins Hill has 121 short waits and 79 long ones, and the empty stretch between them cannot be seen. Four bins reveal it. Very narrow bins go wrong the other way and show a jagged comb of chance bumps. Try several widths, and believe what survives all of them.

The **empirical cumulative distribution function** (ECDF) needs no bins. At each x it shows the share of values that are at most x. Read the median where the curve crosses 0.5. A flat stretch means no values fall there. The calls are `ax.hist(hill, bins=range(0, 17))` and, from Matplotlib 3.8, `ax.ecdf(hill)`.

For comparing groups, a **box plot** draws the median, a box from the first to the third quartile (the 0.25 and 0.75 quantiles) and whiskers. By default Matplotlib's whiskers reach the furthest value within 1.5 box lengths of the box. A box has no way to show two humps. Plot the points beside it with a little sideways jitter (a **strip plot**), or draw a **violin**, which shows a smoothed density. The smoothing can suggest values where none exist, so for small groups show the points.

![Six panels. Two equal bars of means; box plots with points showing Hill split into a low and a high cluster; violins with one bulge for Harbour and two for Hill; a two-bin histogram of Hill; a one-day-bin histogram with two humps; and two ECDF curves, Hill's with a long flat middle.](assets/distributions.png)

*The bars of means and the two-bin histogram hide the split at Hill. The other four panels show it.*

**Check yourself:** (1) Hill's median is 3.2 and its mean is 6.12. Why so far apart? (2) How do you read "share waiting more than 7 days" from an ECDF?

<details><summary>Answers</summary>

(1) About 60% of the waits are short, so the median sits in the short hump, while the long waits pull the mean up. (2) Read the height at 7 and subtract it from 1.
</details>

### 5. Comparisons

To compare amounts across categories, use bars or dots and **sort them by value** unless the categories have their own order. Horizontal bars leave room for names.

A bar encodes a value by its length, so its axis must start at zero. Start it elsewhere and a small difference looks huge. A dot or a line encodes by position, so its axis may start higher if the labels say so.

```python
loans = make_loans()
totals = loans.loc["2025"].sum().sort_values()

fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
bars = ax.barh(totals.index, totals)
ax.bar_label(bars, fmt="%d", padding=2)
ax.set_xlim(0, totals.max() * 1.15)
ax.set_xlabel("loans in 2025")
plt.show()
```

In the "before" panel below, the axis starts near 19,500, so Hill's bar towers many times over Orchard's, although Hill lends only about one and a half times as much.

![Four panels. Top: unsorted multicoloured bars on an axis that starts near 19,500, then sorted horizontal bars from zero. Bottom: 36 grouped bars by month and year, then one line over 36 months with a peak each summer.](assets/comparison-and-time.png)

*Top: the repair for a comparison. Bottom: the repair for change over time (section 7).*

**Check yourself:** (1) Sales of 98 and 100 are drawn as bars on an axis starting at 97. How long are they relative to each other? (2) When is sorting by value wrong?

<details><summary>Answers</summary>

(1) 1 and 3 units, so one looks three times the other although they differ by 2%. (2) When the categories are ordered already, such as months or age bands.
</details>

### 6. Relationships

A **scatter plot** puts one number on each axis, one mark per example. With thousands of examples the marks pile up into a solid blob, where a spot holding 10 points looks the same as one holding 1000. There are three fixes: make marks small and **transparent** (`alpha`, between 0 and 1), count points in hexagonal cells (`hexbin`), or plot a random **sample**.

```python
members = make_members()

fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
cells = ax.hexbin(members["visits"], members["loans"], gridsize=40, bins="log", cmap="Blues")
fig.colorbar(cells, ax=ax, label="members per cell")
ax.set(xlabel="visits in one year", ylabel="items borrowed")
plt.show()
```

The transparent version is one call, `ax.scatter(x, y, s=6, alpha=0.08)`.

![Three scatter views of 5000 members. Solid dots form one blob; transparent dots and hexagonal bins show two separate arms, one rising steeply and one nearly flat.](assets/relationship.png)

*Two kinds of member: those who borrow a few items per visit, and those who mostly come to sit and read.*

The `bins="log"` option colours cells on a log scale, so rare cells stay visible beside crowded ones. A sample of a few hundred keeps the main shape but may lose rare cases, so do not use it to hunt for outliers. Whatever the plot shows, a pattern between two columns does not say that one causes the other.

**Check yourself:** (1) Your scatter of 100,000 points is a solid square. Name two fixes. (2) Both axes are whole numbers from 1 to 5. Why does transparency help less here?

<details><summary>Answers</summary>

(1) Hexagonal bins, transparency or a sample. (2) There are only 25 positions. Use a table of counts shown as a heatmap, or add a little jitter.
</details>

### 7. Time, parts of a whole and many groups

To show change over time, put time on the x axis, evenly spaced by date, and join the points with a line. The eye reads the slope as the rate of change. Do not join across a long gap with no data. Grouped bars by month and year, as in the figure in section 5, make the reader jump between colours to follow time.

For parts of a whole, the familiar choice is a pie, which asks people to compare angles. It works for "about half" or "about a quarter" with two or three slices. To compare similar parts, sorted bars are better. A single stacked bar also shows that the parts add to the total, but only its first segment has a clean baseline.

With many groups, ten coloured lines on one plot cross and tangle, and the reader keeps returning to the legend. **Small multiples** give each group its own panel with the same axes. Drawing the others in pale grey behind keeps the context.

```python
fig, panels = plt.subplots(2, 4, figsize=(9, 4), sharex=True, sharey=True, layout="constrained")
for ax, branch in zip(panels.flat, loans.columns):
    ax.plot(loans.index, loans, color="lightgrey", linewidth=0.6)
    ax.plot(loans.index, loans[branch], linewidth=1.6)
    ax.set_title(branch)
    ax.set_xticks(pd.to_datetime(["2023-01-01", "2025-01-01"]), ["2023", "2025"])
fig.supylabel("loans per month")
plt.show()
```

![Top: a pie of six loan types beside sorted bars with percentages. Bottom: eight tangled coloured lines beside eight small panels, one per branch, with the other branches in grey.](assets/whole-and-groups.png)

*The bars make "fiction beats children's by 1.8 points" readable. The panels let you follow one branch at a time.*

**Check yourself:** (1) Why must small multiples share their y axis? (2) Monthly data is missing for March to August. What should the line do?

<details><summary>Answers</summary>

(1) With separate scales a small branch can look as large as a big one. (2) Break. Joining February to September invents six months.
</details>

### 8. Colour

Choose colour by the job it does.

| Job | Palette | Example |
|---|---|---|
| tell groups apart (no order) | **categorical**: a few distinct hues | branches |
| show low to high | **sequential**: one direction from light to dark | visits per hour |
| show below and above a middle | **diverging**: two hues, pale centre | change since last year |

About 1 in 12 men have a colour vision deficiency, according to the US National Eye Institute, and red against green is the pair that most often fails. Blue against orange is safer. Better still, do not let colour carry the meaning alone: add line styles or marker shapes, and write names next to the lines (**direct labels**) in place of a separate legend. Keep one colour per group across all your charts.

The **greyscale test** is quick: would the chart survive a black and white printer? **Relative luminance**, from 0 for black to 1 for white, estimates how light a colour looks:

```python
def luminance(rgb):
    """Relative luminance of sRGB colours with channels from 0 to 1."""
    rgb = np.asarray(rgb)[..., :3]
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return linear @ np.array([0.2126, 0.7152, 0.0722])


for name in ["viridis", "jet", "RdBu"]:
    print(f"{name:8s}", luminance(plt.get_cmap(name)(np.linspace(0, 1, 9))).round(2))
```

```text
viridis  [0.02 0.05 0.09 0.15 0.22 0.32 0.45 0.6  0.78]
jet      [0.02 0.07 0.23 0.77 0.77 0.88 0.43 0.22 0.05]
RdBu     [0.03 0.13 0.34 0.68 0.93 0.68 0.36 0.15 0.03]
```

`viridis`, Matplotlib's default, gets lighter all the way. The rainbow map `jet` goes up and then down, so two very different values can have the same grey, and its sharp colour changes suggest edges that are not in the data. A diverging map like `RdBu` is meant to be pale in the middle and dark at both ends, so in greyscale it loses the sign. If that matters in print, write the values in the cells.

![Three heatmaps of visits by weekday and hour, each repeated in greyscale. In greyscale the rainbow map's busiest cells turn as dark as quiet ones; viridis keeps the order; the red and blue map loses the difference between rises and falls.](assets/colour.png)

*Compare each colour panel with the grey one under it.*

**Check yourself:** (1) Which palette type suits temperature difference from the yearly average? (2) Why not use a sequential palette for eight branches?

<details><summary>Answers</summary>

(1) Diverging, centred on zero. (2) It suggests an order and a size that the branches do not have.
</details>

### 9. Log scales and uncertainty

On a **log scale** equal steps mean equal ratios: 10 to 100 is as far as 100 to 1000. Use it when values span several orders of magnitude, or when you care about percentage change. Steady percentage growth becomes a straight line. It needs positive values, and the axis label should say "log scale". In Matplotlib it is one call, `ax.set_yscale("log")`. The first two panels below show invented e-book loans growing about 9% a month.

**Error bars** have no fixed meaning, so always say what yours show. Three common choices for a mean of $n$ values:

- The **standard deviation** (SD) describes how spread out the individual values are.
- The **standard error** (SE), SD divided by $\sqrt n$, describes how much the mean would vary from sample to sample.
- A 95% [**confidence interval**](../../math/probability-and-statistics/hypothesis-testing-and-confidence-intervals/README.md#6-confidence-intervals) (CI) for the mean is, for this kind of data, the mean plus or minus about 2 SE. The exact multiplier comes from the $t$ distribution.

```python
from scipy import stats

sample = harbour[:25]
n, mean, sd = len(sample), sample.mean(), sample.std(ddof=1)
se = sd / np.sqrt(n)
half = stats.t.ppf(0.975, n - 1) * se
print(f"mean {mean:.2f}  SD {sd:.2f}  SE {se:.2f}  95% CI {mean - half:.2f} to {mean + half:.2f}")
print(np.isclose(se, stats.sem(sample)))
```

```text
mean 5.97  SD 1.84  SE 0.37  95% CI 5.21 to 6.73
True
```

![Three panels: e-book loans on a linear axis, curving steeply upward; the same on a log axis, close to straight; and one mean with SD, SE and 95% CI error bars of very different lengths.](assets/scales-and-uncertainty.png)

*The same 25 waits give bars of 1.84, 0.37 or 0.76 days on each side.*

SE bars are the shortest, so an unlabelled chart with SE bars looks the most certain. Overlapping bars are not a test of whether two means differ.

**Check yourself:** (1) You collect four times as much data. What happens to SD and SE? (2) On a log axis, is the gap from 2 to 4 wider than from 50 to 100?

<details><summary>Answers</summary>

(1) SD stays about the same and SE roughly halves. (2) No, they are equal, since both double.
</details>

### 10. Charts that mislead

A chart can use correct numbers and still give a wrong impression.

| Trick | Why it misleads | Repair |
|---|---|---|
| bar axis not at zero | lengths no longer match values | start at zero, or use dots |
| two y axes | you can slide either scale until the lines agree or disagree | two panels, or index both to 100 at the start |
| cherry-picked range | a seasonal fall looks like a collapse | show the full period |
| circle radius set to the value | doubling the value gives four times the area | make area proportional to value |
| heavy smoothing | short events are spread thin | show the raw data behind the curve |

In Matplotlib the `s` argument of `scatter` is already an area, so pass values to `s`, not their squares.

Grouping can mislead too. The library sends return reminders by text or by email:

```python
reminders = pd.DataFrame(
    [("text", "DVDs", 800, 560), ("email", "DVDs", 200, 130),
     ("text", "Books", 200, 190), ("email", "Books", 800, 720)],
    columns=["reminder", "item", "loans", "on_time"])


def on_time_rate(columns):
    sums = reminders.groupby(columns)[["on_time", "loans"]].sum()
    return (sums["on_time"] / sums["loans"]).round(2)


print(on_time_rate("reminder"))
print(on_time_rate(["item", "reminder"]).unstack())
```

```text
reminder
email    0.85
text     0.75
dtype: float64
reminder  email  text
item                 
Books      0.90  0.95
DVDs       0.65  0.70
```

Email wins overall (85% against 75%), yet text wins for books **and** for DVDs. This reversal is **Simpson's paradox**, described by Edward Simpson in 1951. DVDs come back late more often, and most text reminders went out for DVDs, which drags the overall text rate down. Always ask whether a hidden third variable differs between the groups you compare. To decide which view answers your question, you need to know how the data came about.

![Six panels: two dual-axis charts of the same data that look opposite; circles with radius or area doubled; a highlighted falling half year inside a seasonal series; daily visits with a three-week closure that a 90-day average softens; and dots showing text reminders ahead for books and DVDs but behind overall.](assets/misleading.png)

*None of the panels changes a data value.*

**Check yourself:** (1) A dashboard shows loans "since May". What do you ask? (2) Does Simpson's paradox mean the overall rate was computed wrongly?

<details><summary>Answers</summary>

(1) Why May, and what did earlier years look like? (2) No. It is correct, but it compares two different mixes of items.
</details>

### 11. Finishing a figure

A chart that others will see needs a few more things.

- A title that states the finding ("Waits at Hill are split in two"), not the variables. While exploring, a plain description is fine.
- Axis labels with units, and a note saying where the data came from and for what period.
- **Alt text**: a sentence or two for people who cannot see the image, saying what kind of chart it is and what it shows.

Matplotlib's object interface gives you the handles for all this. `plt.subplots` returns a **figure** and one or more **axes**, and you call methods on them:

| Method | What it does |
|---|---|
| `ax.set_title`, `ax.set_xlabel`, `ax.set_xlim`, `ax.set_xticks` | text, range and tick labels of one panel |
| `ax.annotate(text, xy, xytext=..., arrowprops=...)` | a note attached to a data point |
| `fig.suptitle`, `fig.supxlabel` | text shared by all panels |
| `fig.savefig(path, dpi=..., bbox_inches="tight")` | write the file |

`dpi` (dots per inch) sets the pixel density of PNG files. SVG and PDF files are **vector** formats that stay sharp at any size, which suits print. `bbox_inches="tight"` crops the file to what is drawn, so labels are not cut off.

For your own quick looks, seaborn gets there in one line, for example `sns.ecdfplot(waits, x="days", hue="branch")`. It draws on Matplotlib axes, so the methods above still apply.

**Check yourself:** (1) Rewrite the title "Loans and months" for a chart with a summer peak. (2) Why save SVG for a poster?

<details><summary>Answers</summary>

(1) Something like "Loans peak every summer". (2) It can be enlarged without becoming blurry.
</details>

## Mini-project: one chart for the library board

The board asks whether readers get reserved books within a week. The answer is a share of requests at or below 7 days, so an ECDF with a line at 7 fits.

```python
import tempfile
from pathlib import Path

rate = waits.assign(within=waits["days"] <= 7).groupby("branch")["within"].mean()

fig, ax = plt.subplots(figsize=(6, 3.4), layout="constrained")
for name, days, style in [("Harbour", harbour, "-"), ("Hill", hill, "--")]:
    share = 100 * np.arange(1, len(days) + 1) / len(days)
    ax.step(np.sort(days), share, where="post", linestyle=style)
    ax.annotate(f"{name}: {rate[name]:.0%} in a week", (7, 100 * rate[name]),
                xytext=(8, -12 if name == "Hill" else 4), textcoords="offset points")
ax.axvline(7, color="grey", linewidth=0.8)
ax.set_title("Within a week, Harbour serves more reservations than Hill", loc="left")
ax.set_xlabel("waiting time (days)")
ax.set_ylabel("reservations served (%)")

with tempfile.TemporaryDirectory() as folder:
    for name in ["waits.png", "waits.svg"]:
        path = Path(folder) / name
        fig.savefig(path, dpi=200, bbox_inches="tight")
        print(name, path.stat().st_size > 0)
plt.show()
```

```text
waits.png True
waits.svg True
```

Alt text for it could be: "Cumulative share of reservations served by waiting time. By day 7, Harbour has served 71% and Hill 60%. Hill's curve is nearly flat from about day 4 to day 9." In this invented town the second rise at Hill is the books fetched from other branches, which tells the board where to look.

## Common mistakes

- **Plotting only the mean.** Look at the spread and shape first.
- **Accepting the default bin count.** Try several.
- **Unlabelled error bars.** Say SD, SE or CI, and give $n$.
- **Cutting a bar axis to "show the difference".** Plot the difference itself if that is the point.
- **Too many colours.** Use small multiples, or highlight one group and grey the rest.

## Why this matters for AI/ML

Charts are how you check data before training and behaviour after it. A histogram finds an impossible age, and a scatter plot finds a curve that a linear model would miss.

### Curves over training

A loss curve shows the cost against gradient descent steps, and shows a learning rate that is [too large or too small](../../math/calculus-and-optimization/gradient-descent-and-its-variants/README.md). A learning curve shows training and validation scores against the number of examples; see [regularization and tuning](../regularization-and-hyperparameter-tuning/README.md). Say what each line is, and compare runs on the same axes.

### Residuals and confusion matrices

[Residual plots](../linear-regression/README.md#7-residual-plots-a-log-target-and-the-assumptions) show where a regression is wrong. A [confusion matrix](../knn-and-model-evaluation/README.md#8-the-confusion-matrix-precision-and-recall) is a small heatmap of true against predicted classes. Write the counts in the cells, because colour alone is read roughly. With rare classes, also show rates per row; see [imbalanced data](../imbalanced-data/README.md). scikit-learn draws it with `ConfusionMatrixDisplay.from_predictions(y_true, y_pred)`.

## Summary

Summaries can be identical while the data differ, so plot first. Pick the chart from the question. Give the key comparison a common scale, start bar axes at zero, and use colour by its job with a second cue beside it. Say what error bars mean. Before you publish, check the range, the scales and any hidden grouping, then write a title that states the finding.

## Further reading

Free books, articles and documentation pages are listed in [resources.md](resources.md).

## Practice

- [Notebook](notebook.ipynb): the complete code for every figure, with things to change.

  | Lesson section | Notebook section |
  |---|---|
  | 1, 4 and 6 | 1. Same summaries, 2. Distributions, 4. Relationships |
  | 5 and 7 | 3. Comparisons and time, 5. Parts and many groups |
  | 8 to 10 | 6. Colour, 7. Log scales and uncertainty, 8. Six ways to mislead |
  | 11 and mini-project | 9. A finished figure, 10. Quick looks with seaborn |

- [Exercises](exercises/problems.md) (with [solutions](exercises/solutions.md)): ten problems, easy to harder.
- [Assignment](assignment.md): repair a beekeeping club's bad charts, pass a checker and write a one-page report.

---

[← Previous: Feature Engineering and Scaling](../feature-engineering-and-scaling/README.md) | [Next: Imbalanced Data →](../imbalanced-data/README.md)
