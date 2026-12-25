# Assignment: Audit the Workshop's Model

A tailoring workshop alters trousers, skirts, jackets and dresses. Some garments come back to be redone, which costs an hour and sometimes a customer. The workshop built a model that picks the tickets worth a second look before they leave. It scores very well on old records and the staff say it is useless in daily work. Find out why, then look for other problems and fix them.

Plan on three to four hours. You need NumPy, pandas, scikit-learn and Matplotlib. Back to the [topic](README.md).

## The data

The data are invented. Save this as `tickets.py`. The function contains the rule that made the data, so try not to study it until you have finished.

```python
import numpy as np
import pandas as pd


def make_tickets(n, seed):
    rng = np.random.default_rng(seed)
    garment = rng.choice(["trousers", "skirt", "jacket", "dress"], n, p=[0.4, 0.2, 0.2, 0.2])
    fabric = rng.choice(["cotton", "wool", "silk", "stretch"], n, p=[0.4, 0.25, 0.2, 0.15])
    measured_by = rng.choice(["tailor", "customer"], n, p=[0.65, 0.35])
    rush = (rng.random(n) < 0.25).astype(int)
    days_allowed = np.where(rush == 1, rng.integers(1, 4, n), rng.integers(3, 15, n))
    base = np.select([garment == "trousers", garment == "skirt", garment == "jacket"], [18, 20, 45], 40)
    price = np.round(base + 8 * rush + rng.normal(0, 4, n), 2)
    tailor_years = rng.integers(0, 16, n)
    changes = rng.integers(1, 7, n)
    photo = (rng.random(n) < 0.45).astype(int)

    z = (-2.6 + 0.7 * rush + 0.8 * (garment == "dress") + 0.5 * (garment == "jacket")
         + 0.6 * (measured_by == "customer") + 0.6 * changes * (tailor_years < 5) + 0.05 * changes)
    hard = (fabric == "silk") & (measured_by == "customer")
    z = np.where(hard, np.where(photo == 1, -2.2, 2.4), z)
    reworked = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    minutes = np.round(25 + 9 * changes + reworked * rng.integers(20, 80, n) + rng.normal(0, 8, n))
    return pd.DataFrame(dict(
        garment=garment, fabric=fabric, measured_by=measured_by, rush=rush, days_allowed=days_allowed,
        price=price, tailor_years=tailor_years, changes=changes, photo=photo,
        minutes_logged=minutes.astype(int), reworked=reworked))
```

Your data are `make_tickets(4000, seed=31)`. One row is one finished ticket.

| Column | Meaning |
|---|---|
| `garment`, `fabric` | what was altered |
| `measured_by` | `tailor` in the shop, or `customer` on a form |
| `rush`, `days_allowed` | whether it was a rush job, and days until promised |
| `price` | price quoted |
| `tailor_years` | the tailor's years of experience |
| `changes` | number of separate alterations asked for |
| `photo` | 1 if a photo came with the order |
| `minutes_logged` | minutes of work recorded on the ticket |
| `reworked` | 1 if the garment came back (the target) |

The model is used **when a ticket is opened**, before any work is done.

## The current model

Save this as `current_model.py` and run it.

```python
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import train_test_split

from tickets import make_tickets

tickets = make_tickets(4000, seed=31)
COLUMNS = ["garment", "fabric", "measured_by", "rush", "days_allowed", "price",
           "tailor_years", "changes", "minutes_logged"]
X = tickets[COLUMNS].astype({c: "category" for c in ["garment", "fabric", "measured_by"]})
y = tickets["reworked"]
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=1000, random_state=0)
model = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, random_state=0)
model.fit(X_train, y_train)
p = model.predict_proba(X_val)[:, 1]
print(f"validation AUC {roc_auc_score(y_val, p):.3f}, log loss {log_loss(y_val, p):.3f}")
```

```text
validation AUC 0.998, log loss 0.054
```

## Tasks

1. **Reproduce** the score above, and report the AUC and log loss of a baseline that predicts the training share of rework for every ticket.
2. **Find the leak.** Compute permutation importance on the validation set. Which column should not be there, and why is it known only afterwards? Refit without it and report the new scores.
3. **Find the weak slice.** For the model without the leak, score every ticket with `cross_val_predict` (5 folds, `method="predict_proba"`). A slice here fixes the values of two of `garment`, `fabric`, `measured_by` and `rush`. Compare the log loss or the error rate of every slice with at least 100 rows. Show the worst five with counts and intervals.
4. **Find the interaction** between two of `days_allowed`, `price`, `tailor_years` and `changes`. Use partial dependence or ICE curves on the log-odds scale (`decision_function`), because probabilities bend every effect. Describe it in one sentence.
5. **Explain one ticket** that this model scores above 0.7. Turn the text columns into numbers first, then give its Shapley values (the function from the lesson is enough) and one counterfactual that the workshop could act on.
6. **Fix the model.** Save this as `model.py` and fill in the body:

   ```python
   def fit_predict(train, new_tickets):
       """Fit on `train` and return the probability of rework for every row of `new_tickets`."""
       raise NotImplementedError
   ```

   `new_tickets` has all the columns except `reworked`, and `minutes_logged` is 0 there because nothing has been logged yet. Keep every step inside the function.
7. **Report.** Write half a page: what the model is for, its scores overall and on the weak slice, what you found, and what it must not be used for.

## Check your findings

Save this as `findings.py`, with your own answers in place of these placeholder values:

```python
LEAK = "price"
SLICE = {"garment": "skirt", "rush": 1}
INTERACTION = ("price", "days_allowed")
```

Save this as `check.py` in the same folder and run `python check.py`. It compares your answers with fingerprints, so reading it gives nothing away. It then fits your model and scores it on 20,000 new tickets as they look when opened.

```python
import hashlib
import json

import numpy as np
from sklearn.metrics import log_loss

from findings import INTERACTION, LEAK, SLICE
from model import fit_predict
from tickets import make_tickets


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]


found = {"leak": fingerprint(LEAK) == "0f1b9a8094e60101",
         "weak slice": fingerprint(SLICE) == "8f0e1625701131f5",
         "interaction": fingerprint(sorted(INTERACTION)) == "79395bc007831912"}
for name, ok in found.items():
    print(f"{name:12s} {'found' if ok else 'not yet'}")
if not (found["leak"] and found["weak slice"]):
    raise SystemExit("find the leak and the weak slice before the model is checked")

train = make_tickets(4000, seed=31)
new_tickets = make_tickets(20000, seed=2025)
new_tickets[LEAK] = 0                              # nothing is logged when a ticket is opened
truth = new_tickets.pop("reworked").to_numpy()
prob = np.asarray(fit_predict(train.copy(), new_tickets.copy()), dtype=float)
if prob.shape != truth.shape or not np.isfinite(prob).all() or prob.min() < 0 or prob.max() > 1:
    raise SystemExit(f"expected {len(truth)} probabilities between 0 and 1, got shape {prob.shape}")

prob = np.clip(prob, 1e-6, 1 - 1e-6)
weak = np.all([new_tickets[column] == value for column, value in SLICE.items()], axis=0)
overall, inside = log_loss(truth, prob), log_loss(truth[weak], prob[weak])
print(f"log loss on new tickets {overall:.3f}, on the weak slice {inside:.3f}")
if overall <= 0.465 and inside <= 0.40:
    print("sharp: the model has the right shape")
elif overall <= 0.50 and inside <= 0.65:
    print("pass: the leak is gone and the weak slice is much better")
else:
    print("not yet: compare the scores of the slice and of all tickets again")
```

To **pass**, the log loss must be at most 0.50 on all new tickets and at most 0.65 on the weak slice. **Sharp** means at most 0.465 and 0.40. Lower log loss is better, and guessing the overall share of rework for everyone scores about 0.61.

## What to hand in

`model.py`, `findings.py`, the checker's output, and a short notebook or report with your plots and tables from tasks 2 to 5 and the half page from task 7.

## Stretch (optional)

- Is your model equally good for tailor-measured and customer-measured tickets? Report the false alarm rate of each at a threshold of your choice, with intervals.
- Fit a LIME-style local model for the ticket of task 5 at two kernel widths. Do the two explanations agree with your Shapley values?
