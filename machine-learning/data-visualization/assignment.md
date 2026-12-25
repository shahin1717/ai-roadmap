# Assignment: Repair the Beekeepers' Charts

A beekeeping club keeps records of its hives. Before the yearly meeting, someone drew four charts of them, and each one hides or distorts what the records say. You redraw them, check your work with a script and write a one-page visual report. Plan on two to three hours. You need NumPy, pandas, Matplotlib and SciPy. Back to the [topic](README.md).

## The data

The data are invented and say nothing about real bees. Save this as `bees.py`:

```python
import numpy as np
import pandas as pd

APIARIES = ["Willow", "Quarry", "Chapel", "Meadow", "Railway", "Allotment"]


def make_harvest(seed=31):
    """One row per hive: apiary, hive type, mites per 100 bees, honey in 2025."""
    rng = np.random.default_rng(seed)
    n = 180
    apiary = rng.integers(0, 6, n)
    kind = np.where(rng.random(n) < 0.5, "wooden", "foam")
    foam = kind == "foam"
    mites = np.clip(rng.normal(np.where(foam, 6.5, 3.0), 1.2), 0.2, None).round(1)
    local = np.array([0.0, 2.5, -1.5, 3.5, -3.0, 1.0])[apiary]
    honey = np.where(foam, 38, 22) - 1.8 * mites + local + rng.normal(0, 2.5, n)
    return pd.DataFrame({"apiary": np.array(APIARIES)[apiary], "hive_type": kind,
                         "mites": mites, "honey_kg": honey.clip(1).round(1)})


def make_weights(seed=32):
    """Weight of eight hives at the end of each week of 2025, one column per hive."""
    rng = np.random.default_rng(seed)
    week = np.arange(1, 53)
    summer = np.exp(-((week - 27) / 8.0) ** 2)
    table = {}
    for k in range(8):
        weights = 32 + rng.normal(0, 2) + (18 + rng.normal(0, 4)) * summer + rng.normal(0, 0.8, 52)
        if k == 5:
            weights[30:] -= 9.0          # something happened to this hive
        table[f"H{k + 1}"] = weights.round(1)
    return pd.DataFrame(table, index=pd.Index(week, name="week"))


def make_trial(seed=33):
    """Mites per 100 bees after three treatments."""
    rng = np.random.default_rng(seed)
    groups = [("none", 10, 6.0), ("powder", 14, 4.6), ("strips", 12, 3.9)]
    rows = [(name, value) for name, n, mean in groups
            for value in rng.normal(mean, 1.6, n).clip(0.2).round(1)]
    return pd.DataFrame(rows, columns=["treatment", "mites"])
```

`make_harvest` gives one row per hive: its apiary (the place where it stands), `hive_type` (`wooden` or `foam`), `mites` (parasites counted per 100 bees) and `honey_kg`. `make_weights` gives one column of weekly weights per hive, for eight hives. `make_trial` gives one row per hive with its treatment and its mite count afterwards.

## The bad charts

Save this as `bad_charts.py` and run `python bad_charts.py`. It writes four PNG files to the current folder.

```python
import matplotlib.pyplot as plt
import numpy as np

from bees import make_harvest, make_trial, make_weights

harvest, weights, trial = make_harvest(), make_weights(), make_trial()

means = harvest.groupby("apiary")["honey_kg"].mean()
fig, ax = plt.subplots()
ax.bar(means.index, means, color=plt.cm.rainbow(np.linspace(0, 1, 6)))
ax.set_ylim(means.min() - 0.3, means.max() + 0.3)
ax.set_title("data")
fig.savefig("bad_1.png")

fig, ax = plt.subplots()
ax.plot(weights.index, weights, label=weights.columns)
ax.legend(ncols=4)
ax.set_title("Hive weights")
fig.savefig("bad_2.png")

slope, intercept = np.polyfit(harvest["mites"], harvest["honey_kg"], 1)
fig, ax = plt.subplots()
ax.scatter(harvest["mites"], harvest["honey_kg"])
ax.plot([0, 9], [intercept, intercept + 9 * slope], color="red")
ax.set_title("More mites, more honey!")
fig.savefig("bad_3.png")

means = trial.groupby("treatment")["mites"].mean()
sem = trial.groupby("treatment")["mites"].sem()
fig, ax = plt.subplots()
ax.bar(means.index, means, yerr=sem)
ax.set_ylim(3, None)
ax.set_title("Treatments work")
fig.savefig("bad_4.png")
plt.close("all")
```

## Tasks

1. **Diagnose.** For each chart, write down the question it should answer and every problem you see.
2. **Repair.** Save your code as `charts.py` with the four functions below. Each takes a DataFrame and returns a Matplotlib figure.

| Function | Gets | Draws |
|---|---|---|
| `apiary_chart(harvest)` | `make_harvest()` | mean honey per apiary as bars, vertical or horizontal |
| `weight_chart(weights)` | `make_weights()` | weight over the year, one panel per hive, titled with the hive name |
| `mite_chart(harvest)` | `make_harvest()` | honey against mites with the two hive types told apart |
| `trial_chart(trial)` | `make_trial()` | mean mites per treatment with error bars, drawn with `ax.errorbar` |

The checker reads your figures, so follow these rules:

- Every figure has a title, and value axes are labelled with their unit: `kg` for honey and weight, `mites` for mite counts.
- Bars start at zero, are sorted by value and use one colour (a second colour to highlight one bar is fine).
- The hive types differ by marker shape with a legend, or sit in two panels with the same limits and the type in each panel title. Plot the raw values.
- The error bars say what they are (`SD`, `SE` or `95% CI`) in the title or an axis label, and each group's size appears as `n=...` in the tick labels or title.

3. **Check.** Run `python check.py` until every line says `ok`.
4. **Report.** Write `report.md`, at most one page: your four figures as images (save them with `fig.savefig` and `bbox_inches="tight"`), and under each one sentence with the finding, its alt text, and what was wrong with the original. Finish with one thing the data cannot tell the club.

## The checker

Save this as `check.py` in the same folder:

```python
import re

import matplotlib
import numpy as np
from scipy import stats

matplotlib.use("Agg")
from matplotlib.container import BarContainer, ErrorbarContainer

from bees import make_harvest, make_trial, make_weights
import charts


def report(name, problems):
    print(f"{name:13s}", "ok" if not problems else "; ".join(problems))


def all_text(fig):
    fig.canvas.draw()
    return " ".join(t.get_text() for t in fig.findobj(matplotlib.text.Text))


def has_title(fig):
    return bool(fig.get_suptitle() or any(ax.get_title() or ax.get_title("left") for ax in fig.axes))


def value_labels(fig, axis):
    shared = fig.get_supxlabel() if axis == "x" else fig.get_supylabel()
    return shared + " ".join(getattr(ax, f"get_{axis}label")() for ax in fig.axes)


def check_apiary(harvest):
    fig = charts.apiary_chart(harvest.copy())
    fig.canvas.draw()
    bars = [(ax, c) for ax in fig.axes for c in ax.containers if isinstance(c, BarContainer)]
    if not bars or len({ax for ax, _ in bars}) != 1:
        return ["draw the bars with ax.bar or ax.barh on one axes"]
    ax = bars[0][0]
    patches = [p for _, c in bars for p in c]
    flat = bars[0][1].orientation == "horizontal"
    value, place = ("x", "y") if flat else ("y", "x")
    lengths = [p.get_width() if flat else p.get_height() for p in patches]
    middles = [p.get_y() + p.get_height() / 2 if flat else p.get_x() + p.get_width() / 2 for p in patches]
    ticks = {round(float(t), 3): lab.get_text()
             for t, lab in zip(getattr(ax, f"get_{place}ticks")(), getattr(ax, f"get_{place}ticklabels")())}
    names = [ticks.get(round(float(m), 3), "?") for m in middles]
    want = harvest.groupby("apiary")["honey_kg"].mean()
    problems = []
    if len(patches) != 6 or any(n not in want.index or not np.isclose(v, want[n], atol=0.05)
                                for n, v in zip(names, lengths)):
        problems.append("need one bar per apiary, with its mean and its name")
    steps = np.diff([v for _, v in sorted(zip(middles, lengths))])
    if not (np.all(steps >= 0) or np.all(steps <= 0)):
        problems.append("bars are not sorted by value")
    if min(getattr(ax, f"get_{value}lim")()) != 0 or getattr(ax, f"get_{value}scale")() != "linear":
        problems.append("the value axis must be linear and start at zero")
    if len({p.get_facecolor() for p in patches}) > 2:
        problems.append("too many colours")
    if "kg" not in value_labels(fig, value):
        problems.append("value axis label needs the unit kg")
    if not has_title(fig):
        problems.append("no title")
    return problems


def check_weights(weights):
    fig = charts.weight_chart(weights.copy())
    fig.canvas.draw()
    problems, panels = [], []
    for hive in weights.columns:
        match = [ax for ax in fig.axes
                 if hive in re.findall(r"H\d", ax.get_title() + ax.get_title("left"))
                 and any(len(line.get_ydata()) == 52 and np.allclose(line.get_ydata(), weights[hive])
                         for line in ax.lines)]
        if len(match) != 1:
            problems.append(f"no single panel titled {hive} showing its weights")
        panels += match[:1]
    if panels and len({tuple(np.round(ax.get_ylim(), 3)) for ax in panels}) != 1:
        problems.append("panels have different y ranges")
    if "kg" not in value_labels(fig, "y"):
        problems.append("y label needs the unit kg")
    return problems[:3]


def point_groups(ax):
    for c in ax.collections:
        offsets = np.asarray(c.get_offsets(), dtype=float)
        if len(offsets) > 10 and c.get_paths():
            yield offsets, np.round(c.get_paths()[0].vertices, 3).tobytes()
    for line in ax.lines:
        if line.get_linestyle() == "None" and len(line.get_xdata()) > 10:
            yield np.column_stack([line.get_xdata(), line.get_ydata()]).astype(float), line.get_marker()


def check_mites(harvest):
    fig = charts.mite_chart(harvest.copy())
    fig.canvas.draw()
    found, problems = {}, []
    for kind, part in harvest.groupby("hive_type"):
        want = np.array(sorted(zip(part["mites"], part["honey_kg"])))
        for ax in fig.axes:
            for points, marker in point_groups(ax):
                if len(points) == len(want) and np.allclose(sorted(map(tuple, points)), want):
                    found[kind] = (ax, marker)
    if len(found) != 2:
        return ["plot each hive type as its own set of raw points"]
    (ax_a, marker_a), (ax_b, marker_b) = found["foam"], found["wooden"]
    if ax_a is ax_b:
        legend = ax_a.get_legend() or (fig.legends[0] if fig.legends else None)
        names = " ".join(t.get_text() for t in legend.get_texts()).lower() if legend else ""
        if marker_a == marker_b:
            problems.append("use two marker shapes, colour alone is not enough")
        if "foam" not in names or "wooden" not in names:
            problems.append("add a legend naming both types")
    else:
        for kind, (ax, _) in found.items():
            if kind not in (ax.get_title() + ax.get_title("left")).lower():
                problems.append(f"name the type in the {kind} panel title")
        if not (np.allclose(ax_a.get_xlim(), ax_b.get_xlim()) and np.allclose(ax_a.get_ylim(), ax_b.get_ylim())):
            problems.append("the two panels need the same limits")
    if "mites" not in value_labels(fig, "x") or "kg" not in value_labels(fig, "y"):
        problems.append("label x with mites and y with kg")
    if not has_title(fig):
        problems.append("no title")
    return problems


def check_trial(trial):
    fig = charts.trial_chart(trial.copy())
    text = all_text(fig)
    drawn = []
    for ax in fig.axes:
        for c in ax.containers:
            if isinstance(c, ErrorbarContainer) and c.lines[0] is not None and c.has_yerr:
                for y, segment in zip(c.lines[0].get_ydata(), c.lines[2][-1].get_segments()):
                    drawn.append((float(y), float(segment[1][1] - segment[0][1]) / 2))
    g = trial.groupby("treatment")["mites"]
    mean, n = g.mean(), g.count()
    lengths = {"SD": g.std(), "SE": g.sem(), "95% CI": g.sem() * stats.t.ppf(0.975, n - 1)}
    patterns = {"SD": r"\bSD\b|[Ss]tandard deviation", "SE": r"\bSEM?\b|[Ss]tandard error",
                "95% CI": r"95 ?% (CI|[Cc]onfidence)"}
    named = [k for k, pattern in patterns.items() if re.search(pattern, text)]
    problems = []
    if len(drawn) != 3 or not np.allclose(sorted(y for y, _ in drawn), sorted(mean), atol=0.01):
        return ["need three group means drawn with ax.errorbar"]
    if len(named) != 1:
        problems.append("name exactly one of SD, SE or 95% CI")
    else:
        want = sorted(zip(mean, lengths[named[0]]))
        if not np.allclose(sorted(drawn), want, atol=0.01):
            problems.append(f"the bars are not {named[0]} long")
    if any(f"n={k}" not in text.replace(" ", "") for k in n):
        problems.append("show each group size as n=...")
    if "mites" not in value_labels(fig, "y"):
        problems.append("y label needs mites")
    if not has_title(fig):
        problems.append("no title")
    return problems


for name, check, make in [("apiary_chart", check_apiary, make_harvest),
                          ("weight_chart", check_weights, make_weights),
                          ("mite_chart", check_mites, make_harvest),
                          ("trial_chart", check_trial, make_trial)]:
    try:
        problems = check(make())
    except Exception as error:          # show the error and go on to the next chart
        problems = [f"{type(error).__name__}: {error}"]
    report(name, problems)
```

## Self-review

The checker cannot judge these. Tick them yourself.

- [ ] Each title states a finding that the chart really shows.
- [ ] I could read every chart in greyscale.
- [ ] No labels, legend or data overlap at the size in my report.
- [ ] Something unusual in one hive is visible, and I mention it without inventing a cause.
- [ ] For the mite chart I say what happens within each hive type and in the pooled data, and why they differ.
- [ ] For the trial chart I give the group sizes and claim no more than 10 to 14 hives per group can support.
- [ ] A friend who has not seen the data can tell me the point of each chart.

## What to hand in

`charts.py`, the checker's output and `report.md` with its four images.

## Stretch (optional)

- Draw the trial data as points with the mean marked, with no error bars at all. Which version would you show the club, and why?
- Index each hive's weight to its value in week 1 and see whether the odd hive stands out more or less.
