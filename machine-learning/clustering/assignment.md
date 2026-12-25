# Assignment: Which Soil Is This?

A farm advisory service receives soil samples from many fields. Writing a separate liming and fertiliser plan for each one takes too long, so the adviser wants to sort samples into a few soil types and write one plan per type. The laboratory also makes mistakes: a broken probe, a number typed in the wrong unit, a lump of fertiliser in the bag. Those samples must go back to the laboratory and must not be given any plan. Plan on two to three hours. You need NumPy, pandas, scikit-learn 1.6 or newer and Matplotlib. Back to the [topic](README.md).

## The data

The data are invented and say nothing about real soils or real farming advice. Save this as `soil_data.py`. It contains the rules that made the data, so try not to study it until you have finished.

```python
import numpy as np
import pandas as pd

COLUMNS = ["ph", "organic_pct", "clay_pct", "phosphorus_mg_kg", "potassium_mg_kg"]


def make_samples(seed, n=600, with_truth=False):
    rng = np.random.default_rng(seed)
    n_bad = n // 30
    kind = rng.choice(4, n - n_bad, p=[0.34, 0.28, 0.22, 0.16])
    centre = np.array([[6.3, 2.5, 9.0, 45, 110],
                       [6.6, 5.0, 38.0, 45, 230],
                       [7.7, 4.0, 20.0, 45, 160],
                       [5.2, 11.0, 17.0, 45, 130]])
    spread = np.array([[0.30, 0.7, 3.0, 16, 30],
                       [0.30, 1.0, 5.0, 16, 45],
                       [0.25, 0.9, 4.0, 16, 35],
                       [0.35, 2.0, 4.0, 16, 30]])
    good = centre[kind] + spread[kind] * rng.normal(size=(n - n_bad, 5))
    bad = centre[rng.choice(4, n_bad)] + spread.mean(axis=0) * rng.normal(size=(n_bad, 5))
    for row in bad:
        fault = rng.integers(4)
        if fault == 0:
            row[3] *= 10                     # phosphorus typed in the wrong unit
        elif fault == 1:
            row[0] = rng.choice([2.5, 10.5]) + rng.normal(0, 0.3)   # broken pH probe
        elif fault == 2:
            row[4] *= 6                      # fertiliser granule in the sample
        else:
            row[1] += rng.uniform(25, 40)    # a lump of plant matter
    X = np.vstack([good, bad])
    X = np.clip(X, [2.0, 0.3, 1.0, 3, 20], None)
    truth = np.concatenate([kind, np.full(n_bad, -1)])
    order = rng.permutation(n)
    frame = pd.DataFrame(X[order], columns=COLUMNS).round({"ph": 2, "organic_pct": 1, "clay_pct": 1, "phosphorus_mg_kg": 0, "potassium_mg_kg": 0})
    return (frame, truth[order]) if with_truth else frame
```

Your data are `make_samples(seed=1)`: 600 samples with five columns.

| Column | Meaning |
|---|---|
| `ph` | acidity; 7 is neutral, lower is more acid |
| `organic_pct` | share of organic matter, percent |
| `clay_pct` | share of clay, percent |
| `phosphorus_mg_kg` | phosphorus, milligrams per kilogram |
| `potassium_mg_kg` | potassium, milligrams per kilogram |

There are no labels. You decide how many soil types there are.

## Tasks

1. **Look.** Report the range, median and standard deviation of each column. Plot each column and two or three pairs. Which values are suspicious, and why?
2. **Set aside faulty samples.** Choose a rule that finds them. Say how you chose its threshold and how many samples it holds back.
3. **Prepare.** Choose the features and the scaling. Show what happens to the groups if you skip the scaling.
4. **Choose k.** Show inertia and silhouette for $k$ from 2 to 8. Measure stability by resampling with at least three seeds. Compare the silhouette with data that has no groups. Then decide, and give the reason in two sentences.
5. **Second opinion.** Cluster the same prepared data with another method (hierarchical, a Gaussian mixture or HDBSCAN) and report the ARI between the two answers.
6. **Describe.** For each type give its size and median values in original units, and a short name. Fit a shallow decision tree that explains the types, and say how often it agrees with your clusters.
7. **Decide.** Write a note of five to ten lines to the adviser: how many plans to write, what happens to the held-back samples, how next week's samples will be assigned, and what you would not trust.

## The checker

Save your method as `soil_model.py`. It must define one function:

```python
def cluster(samples):
    """samples: a DataFrame with the five columns. Return one integer per row:
    the soil type (0, 1, 2, ...), or -1 for a sample to send back to the laboratory."""
```

Put every step inside the function, including any scaling and your choice of $k$ (fixing the number you chose is fine). The numbers you use for the types do not matter. The checker runs your function on five other batches from the same laboratory. Save this as `check.py` in the same folder and run `python check.py`.

```python
import numpy as np
from sklearn.metrics import adjusted_rand_score

from soil_data import make_samples
from soil_model import cluster

results = []
for seed in [101, 102, 103, 104, 105]:
    samples, truth = make_samples(seed, with_truth=True)
    labels = np.asarray(cluster(samples.copy()))
    if labels.shape != truth.shape:
        raise SystemExit(f"expected {len(truth)} labels, got shape {labels.shape}")
    sound = truth >= 0
    ari = adjusted_rand_score(truth[sound], labels[sound])
    faulty_held = np.mean(labels[~sound] == -1)
    sound_held = np.mean(labels[sound] == -1)
    types = len(np.unique(labels[labels >= 0]))
    right_number = types == truth.max() + 1
    results.append((ari, faulty_held, sound_held, right_number))
    print(f"batch {seed}: {types} types, ARI {ari:.2f}, faulty held back {faulty_held:.0%}, sound held back {sound_held:.0%}")

ari, faulty_held, sound_held = np.median(np.array(results)[:, :3], axis=0)
checks = {"agreement with the soil types": ari >= 0.85,
          "faulty samples held back": faulty_held >= 0.75,
          "sound samples kept": sound_held <= 0.12,
          "number of types": sum(row[3] for row in results) >= 4}
for name, ok in checks.items():
    print(f"{'PASS' if ok else 'FAIL'}  {name}")
```

To pass, the middle value over the five batches must reach each target:

- agreement with the hidden soil types (ARI) of at least 0.85 on the sound samples;
- at least 75% of the faulty samples held back;
- at most 12% of the sound samples held back.

The number of types must also be right in at least four of the five batches.

## What to hand in

`soil_model.py`, the checker's output, and a short notebook or report with your plots, the table of scores for each $k$, the group descriptions and the note to the adviser.

## Stretch (optional)

- Find the sound samples that lie near a border between two types (silhouette under 0.2). What should the adviser do with them?
- Add 30 samples from a fifth, invented soil type to your data. Does your method notice it, hold it back or absorb it?
