# Assignment: The Clinic's Visit File

A veterinary clinic exports one file with a year of visits and asks two things: a clean table it can trust, and a model that estimates how many minutes a new visit will take. The file was typed by three people. Some of it is wrong, and some of it only looks wrong: the clinic treats very heavy dogs, very old tortoises and animals a few days old. Plan on three hours. You need NumPy, pandas and scikit-learn. Back to the [topic](README.md).

## The data

The data are invented. Save this as `clinic_data.py`. The code contains the rules that made the data, so try not to study it until you have finished.

```python
import numpy as np
import pandas as pd

BREEDS = {  # species: {breed: typical weight in kg}
    "dog": {"chihuahua": 2.5, "beagle": 11, "border collie": 18, "boxer": 30, "labrador": 32,
            "german shepherd": 34, "rottweiler": 50, "mastiff": 80, "pug": 8, "whippet": 13},
    "cat": {"domestic shorthair": 4.5, "siamese": 4, "maine coon": 7, "persian": 4.5, "bengal": 5},
    "rabbit": {"dwarf": 1.1, "lop": 2.2, "rex": 3.5},
    "tortoise": {"hermann": 1.8, "sulcata": 30},
}
OLDEST = {"dog": 16, "cat": 22, "rabbit": 12, "tortoise": 80}


def make_truth(n, seed):
    """The visits as they really happened."""
    rng = np.random.default_rng(seed)
    species = rng.choice(list(BREEDS), n, p=[0.48, 0.36, 0.11, 0.05])
    breed = np.array([rng.choice(list(BREEDS[s])) for s in species])
    typical = np.array([BREEDS[s][b] for s, b in zip(species, breed)])
    old = np.array([OLDEST[s] for s in species])
    urgency = rng.choice(3, n, p=[0.6, 0.28, 0.12])
    weight = np.clip(typical * rng.normal(1, 0.12, n), 0.2, 105)
    age = np.clip(rng.beta(1.3, 2.0, n) * old, 0, old).round(1)
    young = rng.random(n) < 0.03
    age[young] = 0.0                                          # under a month old
    weight[young] = np.maximum(weight[young] * 0.15, 0.2)
    fixed = np.random.default_rng(1)                          # the same for every seed
    habit = {b: fixed.normal(0, 3) for s in BREEDS for b in BREEDS[s]}
    minutes = (np.array([15.0, 25.0, 45.0])[urgency] + 0.2 * weight + 14 * age / old
               + np.array([habit[b] for b in breed]) + rng.normal(0, 3, n))
    surgery = (urgency == 2) & (rng.random(n) < 0.08)
    minutes[surgery] += rng.uniform(70, 100, surgery.sum())   # long but real
    day = pd.Timestamp("2031-01-02") + pd.to_timedelta(rng.integers(0, 360, n), unit="D")
    animal = rng.integers(0, 600, n)
    for i in range(0, 40, 2):                                 # one animal, two visits, one day
        animal[i + 1], day_i = animal[i], day[i]
        day = day.where(np.arange(n) != i + 1, day_i)
        species[i + 1], breed[i + 1], age[i + 1] = species[i], breed[i], age[i]
        weight[i + 1] = weight[i]
    truth = pd.DataFrame({
        "visit_id": [f"V{seed % 100:02d}{i:04d}" for i in range(n)],
        "animal_id": [f"A{a:03d}" for a in animal],
        "visit_date": day, "species": species, "weight_kg": weight.round(1),
        "age_years": age, "urgency": np.array(["routine", "soon", "emergency"])[urgency],
        "breed": breed, "minutes": minutes.round()})
    truth.loc[rng.random(n) < 0.08, "weight_kg"] = np.nan
    truth.loc[rng.random(n) < 0.06, "age_years"] = np.nan
    truth.loc[rng.random(n) < 0.03, "minutes"] = np.nan
    truth.loc[rng.random(n) < 0.01, "visit_date"] = pd.NaT
    return truth


def type_in(truth, rng):
    """The same visits as three people at the desk typed them."""
    names = {"dog": ["dog", "Dog", "DOG ", "canine"], "cat": ["cat", "Cat", " cat", "feline"],
             "rabbit": ["rabbit", "Rabbit", "bunny"], "tortoise": ["tortoise", "Tortoise", "tort."],
             "routine": ["routine", "Routine", "ROUTINE"], "soon": ["soon", "Soon "],
             "emergency": ["emergency", "Emergency", "ER"]}

    def date(d):
        if pd.isna(d):                                        # a mistyped year
            return f"2033-0{rng.integers(1, 9)}-1{rng.integers(0, 9)}"
        return d.strftime(str(rng.choice(["%Y-%m-%d", "%d/%m/%Y", "%d %b %Y"], p=[0.6, 0.25, 0.15])))

    def weight(w):
        if np.isnan(w):
            return str(rng.choice(["", "?", "unknown", "0", "-1"]))
        style = rng.choice(6, p=[0.45, 0.2, 0.15, 0.08, 0.08, 0.04])
        return [f"{w} kg", f"{w}", f"{w} kg".replace(".", ","), f"{w * 1000:.0f} g",
                f"{w / 0.45359237:.2f} lb", f"{w * 1000:.0f}"][style]

    def age(a):
        if np.isnan(a):
            return str(rng.choice(["", "unknown", "-1"]))
        text = f"{a:g}"
        return text.replace(".", ",") if rng.random() < 0.2 else text

    def breed(b):
        return str(rng.choice([b, b.title(), b.upper(), f" {b} ", b.replace(" ", "  ")]))

    return pd.DataFrame({
        "visit_id": truth["visit_id"], "animal_id": truth["animal_id"],
        "visit_date": [date(d) for d in truth["visit_date"]],
        "species": [str(rng.choice(names[s])) for s in truth["species"]],
        "weight": [weight(w) for w in truth["weight_kg"]],
        "age": [age(a) for a in truth["age_years"]],
        "urgency": [str(rng.choice(names[u])) for u in truth["urgency"]],
        "breed": [breed(b) for b in truth["breed"]],
        "minutes": ["999" if np.isnan(m) else f"{m:.0f}" for m in truth["minutes"]]})


def make_visits(n=1500, seed=17):
    """The exported file, with repeats. Every value is text."""
    rng = np.random.default_rng(seed + 1)
    truth = make_truth(n, seed)
    typed = type_in(truth, rng)
    copied = typed.sample(25, random_state=seed)                          # sent twice
    retyped = type_in(truth.sample(35, random_state=seed + 1), rng)       # typed twice
    raw = pd.concat([typed, copied, retyped], ignore_index=True)
    return raw.sample(frac=1, random_state=seed).reset_index(drop=True)


if __name__ == "__main__":
    make_visits().to_csv("visits.csv", index=False)
    print("wrote visits.csv")
```

Run `python clinic_data.py` once to write `visits.csv`, and read it with `pd.read_csv("visits.csv", dtype=str, keep_default_na=False)`. The function `make_visits()` returns the same table.

## What the clinic tells you

| Column | What it holds |
|---|---|
| `visit_id` | one number per visit. The export sent some visits twice, and some were typed in twice |
| `animal_id` | one code per animal. An animal can have two visits on one day |
| `visit_date` | typed as `2031-03-18`, `07/04/2031` (day first) or `7 Apr 2031`. The export was made on 31 December 2031, so a later date is a typing slip that cannot be recovered |
| `species` | dog, cat, rabbit or tortoise. The desk uses other words too |
| `weight` | kilograms unless it says `g` or `lb` (1 lb = 0.45359237 kg). The clinic has never seen an animal above 120 kg: a larger number of kilograms, or with no unit, was typed in grams. A weight of `0` or `-1` means not recorded |
| `age` | years, sometimes with a decimal comma. `0` means under a month old. `-1` means not recorded |
| `urgency` | routine, soon or emergency (`ER` stands for emergency room) |
| `breed` | free text |
| `minutes` | length of the visit, the target. `999` means not recorded |

## Tasks

Save your functions as `solution.py`.

1. **Look first.** Before writing any repair, list the distinct values or digit patterns of every column. Write down each problem you find and how many rows it affects.
2. **`clean(raw)`.** Return a new DataFrame with exactly the columns `visit_id`, `animal_id`, `visit_date` (datetime), `species` (one of the four names), `weight_kg`, `age_years`, `urgency`, `breed` (lower case, single spaces, none at the ends) and `minutes`. Use `NaN` or `NaT` for unknown values, keep one row per visit, and keep every visit, even with gaps. Do not fill gaps here. Do not change `raw`, and print a cleaning log.
3. **Gaps.** Report the share of missing `weight_kg` and `age_years` by species and by urgency. Say which missingness mechanisms the numbers are compatible with, and what they cannot rule out.
4. **Outliers.** Apply the IQR and MAD rules to `weight_kg`, `age_years` and `minutes`, overall and then within each species. For each kind of flagged value, decide whether it is an error or real, and give a reason.
5. **`fit_predict(train, new_visits)`.** `train` is a cleaned table, which may hold rows without `minutes`. `new_visits` has the same columns except `minutes`, with gaps and possibly a breed never seen. Return one number per new row. Keep every learned step (filling, encoding, scaling) inside the function, fitted on `train` alone.
6. **Choose.** Compare at least two models by cross-validation on the training rows. Some visits run very long for reasons the file does not record. Say how that affected your choice.

## The checker

Save this as `check.py` in the same folder and run `python check.py`. It compares your cleaned table with the visits as they really happened, then scores your model on new visits.

```python
import numpy as np
import pandas as pd

from clinic_data import make_truth, make_visits
from solution import clean, fit_predict

COLUMNS = ["visit_id", "animal_id", "visit_date", "species", "weight_kg", "age_years",
           "urgency", "breed", "minutes"]

raw = make_visits()
truth = make_truth(1500, 17).set_index("visit_id")
result = clean(raw.copy())
if sorted(result.columns) != sorted(COLUMNS):
    raise SystemExit(f"expected the columns {COLUMNS}, got {list(result.columns)}")

passed = []


def report(name, wrong):
    """`wrong` holds the visit ids that do not match."""
    passed.append(len(wrong) == 0)
    example = f"  for example {sorted(wrong)[:3]}" if len(wrong) else ""
    print(f"{'PASS' if len(wrong) == 0 else 'FAIL'}  {name:28s} {len(wrong):4d} wrong{example}")


ids = result["visit_id"]
report("one row per visit", set(truth.index) ^ set(ids) | set(ids[ids.duplicated()]))
table = result.drop_duplicates("visit_id").set_index("visit_id")
table = table[table.index.isin(truth.index)]
want = truth.loc[table.index]

got_date = pd.to_datetime(table["visit_date"])
same = (got_date == want["visit_date"]) | (got_date.isna() & want["visit_date"].isna())
report("visit_date", table.index[~same.to_numpy()])
for column in ["animal_id", "species", "urgency", "breed"]:
    same = table[column].astype(object).to_numpy() == want[column].to_numpy()
    report(column, table.index[~same])
right = {}
for column in ["weight_kg", "age_years", "minutes"]:
    got = pd.to_numeric(table[column]).to_numpy(dtype=float)
    right[column] = np.isclose(got, want[column].to_numpy(dtype=float), atol=0.01,
                               rtol=0, equal_nan=True)
    report(column, table.index[~right[column]])

unusual = ((want["weight_kg"] > 60) | (want["age_years"] > 18) | (want["age_years"] == 0)
           | (want["minutes"] > 100)).to_numpy()
kept = right["weight_kg"] & right["age_years"] & right["minutes"]
missing = set(truth.index[(truth["weight_kg"] > 60) | (truth["age_years"] > 18)
                          | (truth["age_years"] == 0) | (truth["minutes"] > 100)]) - set(table.index)
report("unusual but real values", set(table.index[unusual & ~kept]) | missing)

new = make_truth(1000, 2024)
new.loc[new.index[::50], "breed"] = "greyhound"          # a breed not seen before
actual = new.pop("minutes")
predictions = np.asarray(fit_predict(result.copy(), new.copy()), dtype=float)
if predictions.shape != (len(new),) or not np.isfinite(predictions).all():
    raise SystemExit(f"fit_predict must return {len(new)} finite numbers")
known = actual.notna().to_numpy()
error = np.abs(predictions[known] - actual[known].to_numpy()).mean()
baseline = np.abs(np.median(pd.to_numeric(result["minutes"]).dropna()) - actual[known]).mean()
print(f"model: mean absolute error {error:.2f} min (always the median: {baseline:.2f})")
passed.append(error <= 5.5)
print("PASS  model" if passed[-1] else "FAIL  model (target: 5.5 minutes or less)")
print("all checks passed" if all(passed) else f"{passed.count(False)} checks failed")
```

Each cleaning line shows how many visits differ and a few of their numbers, so that you can find them in `visits.csv`. The model target is a mean absolute error of **5.5 minutes or less**. Always predicting the median scores about 9.7.

## What to hand in

`solution.py`, the checker's output, your cleaning log, and a page of notes with the answers to tasks 3, 4 and 6.

## Stretch (optional)

- Write `rules(table)` that returns the rows breaking any validation rule, and run it on your cleaned table.
- Try `add_indicator=True`, a median per species, and `KNNImputer` for the missing weights. Does any of them change the cross-validation error by more than its spread across folds?
- Encode `breed` with `TargetEncoder` instead of one-hot and compare.
