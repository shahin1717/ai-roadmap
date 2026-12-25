# Assignment: PET or not?

A recycling line has to pick PET flakes out of a stream of shredded plastic. A sensor reads how strongly each flake reflects light in two infrared bands, and a camera and a scale record its thickness and mass. You get 600 flakes that were checked in a lab, and you build the classifier that decides which flakes go to the PET bale. Plan on two to three hours. You need NumPy, pandas, scikit-learn and Matplotlib. Back to the [topic](README.md).

## The data

The data are invented. Save this as `flake_data.py`. The function contains the rule that made the data, so try not to study it until you have finished.

```python
import numpy as np
import pandas as pd


def make_flakes(n, seed):
    rng = np.random.default_rng(seed)
    centres = np.array([[0.50, 0.50], [0.66, 0.56], [0.40, 0.66], [0.42, 0.35]])   # PET first
    kind = rng.choice(4, n, p=[0.3, 0.3, 0.25, 0.15])
    bands = centres[kind] + rng.normal(0, 0.045, (n, 2))
    thickness = rng.uniform(100, 900, n)
    bands += 0.0004 * (thickness - 500)[:, None]
    mass = thickness * rng.uniform(0.05, 0.3, n)
    return pd.DataFrame(dict(band_a=bands[:, 0].round(3), band_b=bands[:, 1].round(3),
                             thickness_um=thickness.round(), mass_mg=mass.round(1),
                             is_pet=(kind == 0).astype(int)))
```

Your data are `make_flakes(600, seed=41)`. The columns are `band_a` and `band_b` (reflectance), `thickness_um` (micrometres), `mass_mg` (milligrams) and the target `is_pet` (1 for PET, 0 for anything else).

## Tasks

1. **Look first.** Set aside 150 flakes as a validation set (`train_test_split` with `test_size=150, stratify=y, random_state=0`). On the other 450, report the range of each column and the share of PET. Plot `band_b` against `band_a`, coloured by class. Could any straight line separate PET from the rest?
2. **Baselines.** Report validation accuracy for always answering "not PET" and for logistic regression on standardized features.
3. **A linear SVM of your own.** Using NumPy only, write `fit_linear_svm(Z, y, C)`, where `y` holds -1 and +1. It returns the weights and intercept that minimize the average hinge loss plus $`\lVert w \rVert^2 / (2nC)`$, with the intercept not penalized. Compare your result with `SVC(kernel="linear", C=C)` for three values of `C`.
4. **Scaling.** Compare `SVC()` on the raw columns and in a pipeline with `StandardScaler`. Explain the difference using the column ranges from task 1.
5. **Tune.** Search `C` and `gamma` for an RBF SVM with cross-validation on the 450 flakes. Show the grid as a heat map. Is the best value on the border of your grid?
6. **Support vectors.** How many are there? Refit on the support vectors only, with the same scaler, `C` and a numeric `gamma`, and check that the validation predictions do not change.
7. **Probabilities.** A buyer pays more if the bale is almost pure. Calibrate your SVM with `CalibratedClassifierCV`, then accept a flake only when its probability of PET is at least 0.95. On the validation set, what share of accepted flakes is not PET, and what share of all PET flakes did you catch? Compare with a threshold of 0.5.
8. **Compare fairly.** Over 10 random splits of the 600 flakes, tune and score logistic regression, a linear SVM, an RBF SVM and logistic regression with `PolynomialFeatures(2)`. Report mean, lowest and highest accuracy. Which would you ship, and why?

## The checker

Save your functions as `model.py`. It must define two:

```python
def fit_linear_svm(Z, y, C):
    """Return (w, b) for the linear SVM of task 3."""


def fit_predict(train, new_flakes):
    """Fit on `train` (with the is_pet column) and return a 0 or 1 for each row of `new_flakes`."""
```

`new_flakes` has the same columns as `train` except `is_pet`. Keep scaling and tuning inside `fit_predict`. Save this as `check.py` in the same folder and run `python check.py`. It takes under a minute with a modest grid.

```python
import numpy as np
from sklearn.svm import SVC

from flake_data import make_flakes
from model import fit_linear_svm, fit_predict


def cost(w, b, Z, y, C):
    hinge = np.maximum(0, 1 - y * (Z @ w + b))
    return hinge.mean() + w @ w / (2 * len(y) * C)


# Part 1: your linear SVM against the best possible cost
rng = np.random.default_rng(7)
Z = rng.normal(size=(300, 3))
y = np.where(Z @ [1.5, -1.0, 0.0] + 1.0 + rng.normal(0, 1.0, 300) > 0, 1, -1)
for C in [0.01, 0.1, 1.0]:
    w, b = fit_linear_svm(Z.copy(), y.copy(), C)
    svc = SVC(kernel="linear", C=C, tol=1e-6).fit(Z, y)
    ratio = cost(np.asarray(w, dtype=float), float(b), Z, y, C) / cost(svc.coef_[0], svc.intercept_[0], Z, y, C)
    print(f"linear SVM, C={C:<4}: your cost is {ratio:.4f} times the optimum:", "ok" if ratio <= 1.005 else "not yet")

# Part 2: your classifier on new flakes
train = make_flakes(600, seed=41)
new = make_flakes(3000, seed=2024)
truth = new.pop("is_pet").to_numpy()
pred = np.asarray(fit_predict(train.copy(), new.copy()))
if pred.shape != truth.shape or not np.isin(pred, [0, 1]).all():
    raise SystemExit(f"expected {len(truth)} values that are 0 or 1, got shape {pred.shape}")
accuracy = np.mean(pred == truth)
print(f"always 'not PET' {np.mean(truth == 0):.3f}, your accuracy {accuracy:.3f}")
if accuracy >= 0.93:
    print("sharp: the boundary has the right shape and is well tuned")
elif accuracy >= 0.89:
    print("pass: the shape is mostly there, and tuning can add more")
else:
    print("not yet: check the scaling and the shape of your boundary")
```

The targets for the second part are an accuracy of **0.89 or more** to pass and **0.93 or more** for a sharp model. A straight boundary scores about the same as always answering "not PET", or worse. The sensor is noisy, so do not expect to get much above 0.95.

## What to hand in

`model.py`, the checker's output, and a short notebook or report with the plots from tasks 1 and 5, the numbers from tasks 2, 4, 6 and 7, and your table and choice from task 8.

## Stretch (optional)

- Drop `mass_mg` and tune again. Explain what changes.
- Replace the RBF kernel by `Nystroem` with 20, 50 and 200 landmarks followed by `LinearSVC`. How many landmarks do you need to match your `SVC`?
