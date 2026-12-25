# Solutions: Data Visualization

Back to the [problems](problems.md) or the [topic](../README.md). Run the code blocks in order in one Python session, after the data blocks in the problems.

**1. Pick the chart.** (1) A histogram or ECDF of visit length; try several bin widths. (2) Sorted horizontal bars from zero. (3) A scatter plot of daily visits against temperature; holidays are warm too, so a pattern does not show cause. (4) A line; do not pick a flattering start month. (5) Sorted bars, or one stacked bar. (6) Small multiples, seven panels with the same axes.

**2. A cut axis.** (1) 2 and 5 units, so the second bar looks 2.5 times the first. (2) $55/52 = 1.06$. (3) Plot the difference itself as one bar from zero, or draw two dots on a labelled axis that does not start at zero.

**3. Circles.** (1) The radii are in ratio $90/40 = 2.25$ and area goes with radius squared, so the areas are in ratio $2.25^2 = 5.06$. (2) Areas should be in ratio 2.25, so the radii should be in ratio $\sqrt{2.25} = 1.5$.

**4. Error bars.** The sum is 45, so the mean is 5. The squared differences from 5 are 1, 1, 0, 4, 4, 0, 1, 1, 0, which add to 12. So $`s^2 = 12/8 = 1.5`$ and SD $= 1.22$. SE $= 1.22/\sqrt 9 = 0.41$. The interval is $5 \pm 2.306 \times 0.41$, that is 4.06 to 5.94 minutes. The SD describes differences between swimmers. The SE describes how precisely the mean is known.

**5. Log scales.** (1) Halfway between 100 and 1000, because $\log_{10} 316 = 2.5$. (2) A straight line, since each month adds the same height. (3) Zero has no logarithm, so the point has no place on the axis. By default Matplotlib draws the line plunging off the bottom of the chart and raises no error, so check for zeros yourself.

**6. Two instructors.** Beginners: Ana 81/90 = 90%, Ben 19/20 = 95%. Advanced: Ana 2/10 = 20%, Ben 24/80 = 30%. Overall: Ana 83/100 = 83%, Ben 43/100 = 43%. Ben does better at both levels, yet Ana looks far better overall. This is Simpson's paradox. 90 of her 100 swimmers took the easy beginner test, while 80 of his 100 took the hard advanced one, so compare within levels.

**7. Bin width.**

```python
import matplotlib.pyplot as plt

print(f"mean {minutes.mean():.1f}, share within 3 minutes of it {np.mean(np.abs(minutes - minutes.mean()) <= 3):.1%}")
fig, axes = plt.subplots(1, 4, figsize=(12, 2.8), layout="constrained")
for ax, bins in zip(axes, [3, 20, 300]):
    ax.hist(minutes, bins=bins)
    ax.set_title(f"{bins} bins")
    ax.set_xlabel("minutes")
axes[3].step(np.sort(minutes), np.arange(1, 601) / 600, where="post")
axes[3].set_title("ECDF")
axes[3].set_xlabel("minutes")
plt.show()
```

```text
mean 46.3, share within 3 minutes of it 1.8%
```

(1) Few do: the mean falls in the gap between the two groups. (2) Three bins show a rough shape with no gap. Twenty show two humps. Three hundred, far more than the number of distinct whole minutes, give a comb with empty slots. (3) Two steep climbs with a nearly flat stretch between them.

**8. A grid of counts.**

```python
import pandas as pd

table = pd.crosstab(rooms, water)
fig, (left, right) = plt.subplots(1, 2, figsize=(8, 3.2), layout="constrained")
left.scatter(water, rooms)
image = right.imshow(table, cmap="Blues", origin="lower")
for i in range(5):
    for j in range(5):
        count = table.iloc[i, j]
        right.text(j, i, count, ha="center", va="center",
                   color="white" if count > table.to_numpy().max() / 2 else "black")
right.set_xticks(range(5), table.columns)
right.set_yticks(range(5), table.index)
right.set_xlabel("water rating")
right.set_ylabel("changing room rating")
fig.colorbar(image, ax=right, label="swimmers")
plt.show()
print("positions:", int((table > 0).sum().sum()), "of 25; most in one cell:", int(table.to_numpy().max()))
```

```text
positions: 19 of 25; most in one cell: 376
```

(1) The 3000 points sit on 19 positions, so the scatter shows where values occur and says nothing about how often. (2) The corners of the diagonal hold many more swimmers, because clipping pushes values that would fall outside 1 to 5 back to the edge.

**9. Two axes, one repair.**

```python
tickets = np.array([820, 860, 905, 930, 1010, 1060])
cafe = np.array([150, 171, 186, 204, 219, 240])
month = np.arange(1, 7)

fig, ax = plt.subplots(figsize=(6, 3), layout="constrained")
for name, series, style in [("tickets", tickets, "-"), ("café", cafe, "--")]:
    index = 100 * series / series[0]
    ax.plot(month, index, linestyle=style, marker="o")
    ax.annotate(f"{name} {index[-1]:.0f}", (month[-1], index[-1]), xytext=(6, 0),
                textcoords="offset points", va="center")
    print(f"{name}: {index[-1] - 100:.0f}% growth")
ax.set_xlim(1, 7)
ax.set_xlabel("month")
ax.set_ylabel("index (month 1 = 100)")
plt.show()
```

```text
tickets: 29% growth
café: 60% growth
```

Café sales grew about twice as fast in percentage terms. Tickets grew more in units (240 against 90), so say which you mean.

**10. A fifth dataset.**

```python
def standardize(v):
    return (v - v.mean()) / v.std()


def same_summaries(x_shape, pattern, r=0.6):
    zx = standardize(x_shape)
    left = pattern - pattern.mean()
    left = left - (left @ zx) / (zx @ zx) * zx
    zy = r * zx + np.sqrt(1 - r**2) * standardize(left)
    return 20 + 4 * zx, 50 + 10 * zy


angle = np.linspace(0, 2 * np.pi, 60, endpoint=False)
group = np.repeat(np.arange(5), 12)
step = np.tile(np.linspace(-1, 1, 12), 5)
sets = {"ring r=0.0": same_summaries(np.cos(angle), np.sin(angle), r=0.0),
        "ring r=0.6": same_summaries(np.cos(angle), np.sin(angle), r=0.6),
        "five groups": same_summaries(3 * group + step, 3 * group - 0.8 * step, r=0.6)}

fig, axes = plt.subplots(1, 3, figsize=(10, 3), layout="constrained")
for ax, (name, (x, y)) in zip(axes, sets.items()):
    print(f"{name:12s} means {x.mean():.1f} {y.mean():.1f}  variances {x.var():.1f} {y.var():.1f}  "
          f"r {np.corrcoef(x, y)[0, 1]:.2f}")
    ax.set_title(name)
    if name == "five groups":
        for g, marker in enumerate("os^Dv"):
            ax.scatter(x[group == g], y[group == g], s=14, marker=marker)
    else:
        ax.scatter(x, y, s=14)
plt.show()

x, y = sets["five groups"]
print("slopes inside groups:", [float(np.polyfit(x[group == g], y[group == g], 1)[0].round(2)) for g in range(5)])
```

```text
ring r=0.0   means 20.0 50.0  variances 16.0 100.0  r 0.00
ring r=0.6   means 20.0 50.0  variances 16.0 100.0  r 0.60
five groups  means 20.0 50.0  variances 16.0 100.0  r 0.60
slopes inside groups: [-12.02, -12.02, -12.02, -12.02, -12.02]
```

(2) The ring becomes a tilted oval, because $r z_x$ is added to every point. (3) The groups rise from one to the next while each falls inside itself. The pooled correlation of 0.6 comes from the steps between groups, so the pooled line says the opposite of every group. That is Simpson's paradox with numbers on both axes.
