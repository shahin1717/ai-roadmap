# Data Cleaning

**Course:** [Machine Learning](../README.md) · **Hands-on:** [notebook.ipynb](notebook.ipynb) · **Practice:** [exercises](exercises/problems.md), [assignment](assignment.md)

A bicycle repair shop wants to tell customers how long a job will take. Its records were typed by whoever was free at the front desk: distances in kilometres and in miles, dates in three styles, one bike type under several names, gaps marked `-1` or `unknown`. A model fitted to that table learns the typing habits along with the repairs. This topic turns such records into a table you can trust, in a way you can repeat when a new job arrives.

## Learning goals

By the end of this topic you can:

- repair numbers, dates and category names stored as inconsistent text, and log each change;
- remove duplicates with a key you can defend, and write validation rules as checks;
- find hidden gaps, explain why values go missing, and fill them;
- flag outliers and decide what to do with them;
- encode categories without leaking the target, and put it all into one pipeline for new raw rows.

## Prerequisites

- [Data Science Stack](../data-science-stack/README.md): pandas, `Pipeline` and `ColumnTransformer`.
- [Data leakage](../knn-and-model-evaluation/README.md#6-data-leakage) and [cross-validation](../knn-and-model-evaluation/README.md#5-cross-validation); [one-hot encoding](../linear-regression/README.md#8-categories-and-interactions).
- [Quantiles and the median](../../math/probability-and-statistics/random-variables/README.md#6-quantiles-and-the-median) and [standard deviation](../../math/probability-and-statistics/expectation-variance-and-covariance/README.md#3-variance-and-standard-deviation). [NULL in databases](../../software-engineering/databases-and-sql/README.md#null-and-three-valued-logic) helps too.

## Outline

This topic owns cleaning, imputation, outliers and category encoding (see the [ownership map](../../docs/design-notes.md)). Repairing: [look first](#1-look-before-you-fix), [numbers and dates](#2-numbers-and-dates-stored-as-text), [spellings and duplicates](#3-spellings-and-duplicates), [rules](#4-impossible-values-and-validation-rules). Then [missing values](#5-missing-values-hidden-ones-and-reasons), [filling them](#6-filling-the-gaps), [outliers](#7-outliers), [encoding](#8-encoding-categories) and a [mini-project](#mini-project-from-raw-rows-to-predictions).

| Left for later | Where |
|---|---|
| New features, date parts, scaling, log transforms | [Feature engineering and scaling](../feature-engineering-and-scaling/README.md) |
| Charts for exploring data | [Data visualization](../data-visualization/README.md) |

## Key intuition

| Word | Meaning |
|---|---|
| sentinel | an ordinary-looking value, such as `-1`, that stands for "not recorded" |
| imputation | filling a missing value with an estimate |
| outlier | a value far from the rest of its column |
| encoding | turning a category into numbers |

**Raw data** are the records exactly as you received them. All data here is invented. Run the code blocks in order in one session of Python 3.10 or newer, with NumPy, pandas, scikit-learn and Matplotlib. Outputs are from pandas 3.0 and scikit-learn 1.9.

### 1. Look before you fix

Read everything as text first, so that pandas does not guess types or turn words such as `NA` into gaps before you have seen them: `dtype=str` handles the types and `keep_default_na=False` the words.

```python
import io

import numpy as np
import pandas as pd

csv_text = """job,received,returned,bike,odometer,parts_cost,minutes
J01,2031-03-03,2031-03-04,road,4200 km,"12,50",45
J02,04/03/2031,05/03/2031,MTB,"1 150 km",30.00,90
J03,2031-03-04,2031-03-04,Road ,900 mi,"8,00",30
J04,2031-03-05,2031-03-05,Mountain bike,-1,0,25
J05,05/03/2031,08/03/2031,e-bike,2300,"1.240,00",150
J06,6 Mar 2031,7 Mar 2031,E Bike,unknown,,60
J07,2031-03-07,2031-03-06,road,3100 km,15.00,40
J08,2031-03-10,2031-03-11,mountain,0 km,22.50,-5
J03,2031-03-04,2031-03-04,Road ,900 mi,"8,00",30
J09,11/03/2031,12/03/2031,mtb,5 400 km,18,55
J02,2031-03-04,2031-03-05,mountain,1150 km,"30,00",90
"""
raw = pd.read_csv(io.StringIO(csv_text), dtype=str, keep_default_na=False)
print(raw["bike"].unique().tolist())
print(raw["odometer"].unique().tolist())
clean, log = raw.copy(), []          # repair the copy and leave raw alone


def note(column, rows, action):
    log.append({"column": column, "rows": int(rows), "action": action})
```

```text
['road', 'MTB', 'Road ', 'Mountain bike', 'e-bike', 'E Bike', 'mountain', 'mtb']
['4200 km', '1 150 km', '900 mi', '-1', '2300', 'unknown', '3100 km', '0 km', '5 400 km', '1150 km']
```

The distinct values already show most of the trouble. Repair a copy, so that a wrong repair can be undone, and keep a **cleaning log**: each change, how many rows it touched and why.

**Check yourself:** (1) Why read `parts_cost` as text when it holds numbers? (2) Why not correct the file by hand in a spreadsheet?

<details><summary>Answers</summary>

(1) Some entries cannot be read as numbers, and you want to see them. (2) Nobody can see what changed or repeat it on next month's file.
</details>

### 2. Numbers and dates stored as text

`pd.to_numeric` turns text into numbers. By default it raises an error at the first entry it cannot read. With `errors="coerce"` it writes `NaN` there and carries on, so count what was lost. Older code may use `errors="ignore"`, which pandas 2.2 deprecated and pandas 3 rejects. The shop types some costs with a decimal comma, and distances in kilometres or miles (1 mile is 1.609344 km; a bare number means kilometres).

```python
text = clean["parts_cost"].str.strip()
direct = pd.to_numeric(text, errors="coerce")
print("unreadable as typed:", text[direct.isna()].tolist())
comma = text.str.contains(",")                       # decimal comma: 1.240,00
dotted = text.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
clean["parts_cost"] = pd.to_numeric(text.where(~comma, dotted), errors="coerce")
note("parts_cost", comma.sum(), "decimal comma converted, dots read as thousands")

text = clean["odometer"].str.lower().str.replace(" ", "", regex=False)
parts = text.str.extract(r"^(?P<number>-?\d+(?:\.\d+)?)(?P<unit>km|mi)?$")
number = pd.to_numeric(parts["number"])
clean["odometer"] = number.where(parts["unit"] != "mi", number * 1.609344).round(1)
note("odometer", (parts["unit"] == "mi").sum(), "miles converted to km")

clean["minutes"] = pd.to_numeric(clean["minutes"])   # raises if anything is odd
print(clean["parts_cost"].tolist())
print(clean["odometer"].tolist())
```

```text
unreadable as typed: ['12,50', '8,00', '1.240,00', '', '8,00', '30,00']
[12.5, 30.0, 8.0, 0.0, 1240.0, nan, 15.0, 22.5, 8.0, 18.0, 30.0]
[4200.0, 1150.0, 1448.4, -1.0, 2300.0, nan, 3100.0, 0.0, 1448.4, 5400.0, 1150.0]
```

That "a comma means the dots separate thousands" is a fact about this shop, which you confirm by asking: `1,240` could mean 1.24 or 1240. `unknown` did not match the pattern and became a gap. The `-1` and `0` are still there, and section 5 deals with them.

Dates need the same care. The shop writes `04/03/2031` for 4 March, day first. pandas can guess a format for each entry with `format="mixed"`, and its documentation calls that risky. Name each format you know instead. With `errors="coerce"`, entries in another format become `NaT` ("not a time", the missing date), and the next pass fills them.

```python
sample = pd.Series(["2031-03-04", "05/03/2031"])
for options in [{}, {"dayfirst": True}]:
    guessed = pd.to_datetime(sample, format="mixed", **options)
    print(options, guessed.dt.strftime("%d %B").tolist())


for column in ["received", "returned"]:
    text = clean[column]
    dates = pd.to_datetime(text, format="%Y-%m-%d", errors="coerce")
    for pattern in ["%d/%m/%Y", "%d %b %Y"]:         # day first, then 6 Mar 2031
        dates = dates.fillna(pd.to_datetime(text, format=pattern, errors="coerce"))
    clean[column] = dates
    note(column, (~raw[column].str.match(r"\d{4}-")).sum(), "other date formats parsed")
print(clean["received"].isna().sum(), "dates left unread")
```

```text
{} ['04 March', '03 May']
{'dayfirst': True} ['03 April', '05 March']
0 dates left unread
```

The guess without `dayfirst` turns the second date into 3 May. With it, pandas 3 reads the year-first date backwards, as 3 April (pandas 2.2 keeps 4 March). Neither call raises an error.

**Check yourself:** (1) After coercing 500 entries you have 80 gaps and had 3 before. What do you do? (2) Can the entry `05/03/2031` alone show that it is day first?

<details><summary>Answers</summary>

(1) Look at the 77 lost entries; they probably share a format you have not handled. (2) No. Both readings are real dates.
</details>

### 3. Spellings and duplicates

To a computer `road`, `Road ` and `ROAD` are three categories. First remove differences that never carry meaning (case, outer spaces, hyphens), then map the remaining names by hand.

```python
SPELLINGS = {"road": "road", "mountain": "mountain", "mtb": "mountain",
             "mountain bike": "mountain", "e bike": "e-bike", "city": "city"}
key = clean["bike"].str.strip().str.lower().str.replace("-", " ", regex=False)
print("no mapping yet:", sorted(set(key) - set(SPELLINGS)))
clean["bike"] = key.map(SPELLINGS)
print(clean["bike"].value_counts().sort_index().to_dict())
note("bike", (clean["bike"] != raw["bike"]).sum(), "spellings unified")

print("exact copies in raw:", raw.duplicated().sum(), " after repairs:", clean.duplicated().sum())
before = len(clean)
clean = clean.drop_duplicates(subset="job", keep="first").reset_index(drop=True)
note("job", before - len(clean), "repeated job numbers removed")
```

```text
no mapping yet: []
{'e-bike': 2, 'mountain': 5, 'road': 4}
exact copies in raw: 1  after repairs: 2
```

`map` returns `NaN` for a name missing from the dictionary, so keep the line that lists unmapped names. Next month someone will type `gravel`, and you want to hear about it.

`duplicated()` marks each row that repeats an earlier one in every column. Job `J02` was typed twice in different styles, so its two rows matched only after the repairs. Clean first, then remove duplicates.

Which columns make two rows "the same" is a decision about the world, called choosing the **key**. This shop issues one job number per visit, so `job` is the key. Bike and date would be a wrong key: a customer can come back the same afternoon with a second problem. If rows share a key but disagree, `keep="first"` picks one silently, so look at them first. Duplicates also [leak across a data split](../knn-and-model-evaluation/README.md#6-data-leakage), so remove them before splitting.

**Check yourself:** (1) Why normalize case and spaces before mapping? (2) Two sensor readings of 21.5 degrees at different times: duplicates?

<details><summary>Answers</summary>

(1) `ROAD` or `road ` tomorrow then needs no new entry. (2) No. The time is part of the key.
</details>

### 4. Impossible values and validation rules

A **validation rule** states something that must be true of every row, taken from knowledge of the subject. Written as code, it returns `True` for each row that breaks it.

```python
rules = {                                            # name: (column to blank, test)
    "minutes not positive": ("minutes", lambda t: t["minutes"] <= 0),
    "negative odometer": ("odometer", lambda t: t["odometer"] < 0),
    "returned before received": ("returned", lambda t: t["returned"] < t["received"]),
}
for name, (column, test) in rules.items():
    bad = test(clean)
    print(f"{name}: {clean.loc[bad, 'job'].tolist()}")
    clean[column] = clean[column].mask(bad)          # mask: replace where True
    note(column, bad.sum(), f"set to missing: {name}")

assert not any(test(clean).any() for _, test in rules.values())
print(pd.DataFrame(log).tail(3).to_string(index=False))   # the latest entries
```

```text
minutes not positive: ['J08']
negative odometer: ['J04']
returned before received: ['J07']
  column  rows                                   action
 minutes     1     set to missing: minutes not positive
odometer     1        set to missing: negative odometer
returned     1 set to missing: returned before received
```

Correct a broken value if you can trace the truth, for example on a paper slip; otherwise mark it unknown, as here. A comparison with `NaN` or `NaT` is `False`, so rules say nothing about gaps. Job `J05`, with 150 minutes and 1240 in parts, breaks no rule: a new e-bike motor costs that much. Unusual values like these stay; only impossible ones are changed on sight. The `assert` is a [test on data](../../software-engineering/testing-and-debugging/README.md#tests-for-data) to run on each new file.

**Check yourself:** (1) Write a test for "parts cost is not negative". (2) A job took 900 minutes. Is that a violation?

<details><summary>Answers</summary>

(1) `lambda t: t["parts_cost"] < 0`. (2) Only if the shop says no job can last that long. Ask, then write the limit as a rule.
</details>

### 5. Missing values: hidden ones and reasons

A sentinel such as `-1`, `0`, `999` or `1900-01-01` looks like data and drags averages with it. Look for values that are impossible or suspiciously common. Whether `0` means missing depends on the source: this shop services only used bikes and types `0` when nobody read the odometer. A parts cost of `0` is real (nothing was replaced).

```python
clean["odometer"] = clean["odometer"].mask(clean["odometer"] == 0)
print(clean[["odometer", "minutes", "parts_cost"]].isna().sum().to_dict())
```

```text
{'odometer': 3, 'minutes': 1, 'parts_cost': 1}
```

Before filling a gap, ask why it is there. There are three cases.

| Name | The chance that a value is missing depends on | Example: odometer not noted |
|---|---|---|
| Missing completely at random (MCAR) | nothing in the data | the desk was busy, at random |
| Missing at random (MAR) | other values that you do see | older bikes more often have no odometer |
| Missing not at random (MNAR) | the missing value itself, or something unrecorded | long distances are skipped as tedious to type |

"Missing at random" is a misleading name, since MAR gaps are far from evenly spread. A simulation shows each case, because here we know what was hidden.

```python
rng, n = np.random.default_rng(12), 4000
age = rng.uniform(0, 10, n)
km = np.clip(800 * age + rng.normal(1000, 700, n), 0, None)
sim = pd.DataFrame({"age": age, "km": km, "minutes": 30 + 0.006 * km + rng.normal(0, 8, n)})
hide = {"MCAR": rng.random(n) < 0.3,
        "MAR": rng.random(n) < 0.06 * sim["age"],                  # depends on age
        "MNAR": rng.random(n) < 0.6 * sim["km"].rank(pct=True)}    # depends on km

table = [("truth", sim["km"], sim["minutes"])]
for name, mask in hide.items():
    seen = sim["km"].mask(mask)
    table.append((f"{name}, rows dropped", seen[~mask], sim["minutes"][~mask]))
    table.append((f"{name}, mean filled", seen.fillna(seen.mean()), sim["minutes"]))
for name, d, m in table:
    print(f"{name:19s} mean km {d.mean():4.0f}  mean min {m.mean():4.1f}  "
          f"std km {d.std():4.0f}  corr {d.corr(m):.2f}")
```

```text
truth               mean km 5018  mean min 60.3  std km 2431  corr 0.88
MCAR, rows dropped  mean km 5021  mean min 60.2  std km 2430  corr 0.87
MCAR, mean filled   mean km 5021  mean min 60.3  std km 2042  corr 0.73
MAR, rows dropped   mean km 4465  mean min 57.1  std km 2368  corr 0.87
MAR, mean filled    mean km 4465  mean min 60.3  std km 1995  corr 0.72
MNAR, rows dropped  mean km 4421  mean min 56.7  std km 2369  corr 0.87
MNAR, mean filled   mean km 4421  mean min 60.3  std km 1980  corr 0.72
```

Under MCAR, dropping rows costs data but the summaries stay close to the truth. Under MAR and MNAR the remaining rows are a different population: mean distance and even mean `minutes` are too low. Mean filling leaves the mean distance just as wrong, and it shrinks the spread and weakens the correlation, under MCAR too.

![Three histograms of distance. Under MCAR the recorded values keep the shape of all values; under MAR and MNAR large distances are lost and the mean of recorded values moves left.](assets/missing-mechanisms.png)

*Grey is every value, blue is what was recorded. Compare the two vertical lines.*

MAR can be repaired using the columns that explain the gaps, here age. MNAR cannot be repaired from the data alone, and no test on the data tells the two apart. That takes knowledge of how the data was collected.

**Check yourself:** (1) A scale records nothing above 30 kg. Which case? (2) A lab skips a test for a random 5% of samples. Which case?

<details><summary>Answers</summary>

(1) MNAR: the gap depends on the weight itself. (2) MCAR.
</details>

### 6. Filling the gaps

You can drop the row or column, or fill with a constant, the median or mean, the most frequent value, a statistic of the row's group, or a model's estimate. `SimpleImputer` covers constant, mean, median and most frequent. `KNNImputer` averages the $k$ most similar rows, and `IterativeImputer` predicts each column from the others, repeatedly.

By hand: the distances 1000, 2000, gap, 9000 and 4000 have median 3000 and mean 4000. If the gap belongs to a road bike and the other road bikes read 2000 and 4000, the group median is 3000.

Learn the filling numbers from the **training set** and reuse them on test and new rows. To compare methods you need a larger table with known answers. The next file invents job rows as typed, remembers the true distances, and collects the repairs above in `clean_rows`. Save this as `workshop.py`:

```python
import numpy as np
import pandas as pd

SPELLINGS = {"road": "road", "mountain": "mountain", "mtb": "mountain", "city": "city",
             "e bike": "e-bike", "cargo": "cargo", "tandem": "tandem"}


def make_jobs(n=1200, seed=5):
    rng = np.random.default_rng(seed)
    b = rng.choice(6, n, p=[0.32, 0.28, 0.24, 0.13, 0.02, 0.01])    # bike type
    t = rng.choice(3, n, p=[0.5, 0.3, 0.2])                         # service tier
    brand, age = rng.integers(0, 60, n), rng.integers(0, 13, n)
    km = np.clip(700 * age + rng.normal(800, 500, n), 50, None).round()
    minutes = (35 + np.array([0, 20, 55])[t] + np.array([0, 8, -3, 22, 30, 35])[b]
               + rng.normal(0, 7, 60)[brand] + 0.004 * km + rng.normal(0, 7, n))
    bike = np.array(["road", "MTB", "City", "E-Bike", "cargo", "tandem"])[b]
    tier = np.array(["basic", "Standard", "FULL "])[t]
    odometer = np.where(rng.random(n) < 0.1, [f"{k / 1.609344:.0f} mi" for k in km],
                        [f"{k:.0f} km" for k in km]).astype(object)
    gap = rng.random(n) < age / 20                # older bikes: more often not noted
    odometer[gap] = rng.choice(["", "-1", "0", "unknown"], gap.sum())
    raw = pd.DataFrame({"bike": bike, "tier": tier, "brand": [f"B{i:02d}" for i in brand],
                        "age_years": age.astype(str), "odometer": odometer,
                        "minutes": minutes.round().clip(5)})
    return raw, pd.Series(km)


def clean_rows(raw):
    """Repairs that need one row only: nothing is learned from other rows."""
    key = raw["bike"].str.strip().str.lower().str.replace("-", " ", regex=False)
    text = raw["odometer"].str.lower().str.replace(" ", "", regex=False)
    parts = text.str.extract(r"^(?P<number>\d+)(?P<unit>km|mi)?$")    # "-1" fails here
    number = pd.to_numeric(parts["number"])
    km = number.where(parts["unit"] != "mi", number * 1.609344)
    age = pd.to_numeric(raw["age_years"], errors="coerce")
    return pd.DataFrame({
        "bike": key.map(SPELLINGS).fillna(key),       # unknown names stay visible
        "tier": raw["tier"].str.strip().str.lower(),
        "brand": raw["brand"].str.strip().str.upper(),
        "age_years": age.where(age >= 0),
        "odometer_km": km.where(km > 0)})
```

`IterativeImputer` is experimental up to scikit-learn 1.9: you enable it with a special import, and its behaviour may change. Version 1.10 lists it as stable. The `try` block works with both.

```python
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.model_selection import train_test_split

from workshop import clean_rows, make_jobs

try:
    from sklearn.impute import IterativeImputer
except ImportError:                                  # scikit-learn 1.9 and older
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer

raw_jobs, true_km = make_jobs()
jobs = clean_rows(raw_jobs).assign(minutes=raw_jobs["minutes"])
train, test = train_test_split(jobs, test_size=300, random_state=0)
gap, cols = test["odometer_km"].isna(), ["age_years", "odometer_km"]

by_age = train.groupby("age_years")["odometer_km"].median()    # training rows only
fills = {"group median": test.loc[gap, "age_years"].map(by_age)}
for name, imputer in [("median", SimpleImputer(strategy="median")),
                      ("KNN", KNNImputer(n_neighbors=15)),
                      ("iterative", IterativeImputer(random_state=0))]:
    fills[name] = imputer.fit(train[cols]).transform(test[cols])[gap.to_numpy(), 1]
print(gap.sum(), "test gaps")
for name, values in fills.items():
    error = np.sqrt(np.mean((values - true_km[test.index][gap]) ** 2))
    print(f"{name:13s} typical error {error:5.0f} km")
```

```text
89 test gaps
group median  typical error   441 km
median        typical error  3715 km
KNN           typical error   449 km
iterative     typical error   436 km
```

The three methods that use age are far closer than one overall median, because these gaps are MAR and age predicts distance. `KNNImputer` measures similarity in raw units, so scale the columns first when several take part. Never use the target to fill a feature: a new job does not have it.

A gap can itself be a clue. `SimpleImputer(add_indicator=True)` adds a 0/1 **missing indicator** column for each feature that had gaps during `fit`. Some models accept `NaN` without filling, such as scikit-learn's decision trees, random forests and `HistGradientBoostingRegressor`.

**Check yourself:** (1) When is dropping a whole column reasonable? (2) The test set's median differs from the training median. Which one fills test gaps?

<details><summary>Answers</summary>

(1) When it is mostly missing and adds little on validation data, or will not exist at prediction time. (2) The training median.
</details>

### 7. Outliers

An outlier is either an error or a rare truth. Two rules flag candidates, and neither says which you have. The **IQR rule** takes the first and third quartiles $Q_1$ and $Q_3$ and their distance $`\mathrm{IQR} = Q_3 - Q_1`$. It flags values below $`Q_1 - 1.5\,\mathrm{IQR}`$ or above $`Q_3 + 1.5\,\mathrm{IQR}`$.

The **MAD rule** uses the **median absolute deviation**: the median of the distances from the median. The **modified z-score** of $x$ is $`0.6745\,(x - \text{median}) / \mathrm{MAD}`$, flagged when its size exceeds 3.5.

Take job times 30, 35, 40, 40, 45, 50, 55, 400. With linear interpolation $Q_1 = 38.75$ and $Q_3 = 51.25$, so the IQR is 12.5 and the limits are 20 and 70. The median is 42.5. The distances from it are 12.5, 7.5, 2.5, 2.5, 2.5, 7.5, 12.5 and 357.5, with median 7.5. So 400 scores $0.6745 \times 357.5 / 7.5 = 32.2$.

```python
times = np.array([30, 35, 40, 40, 45, 50, 55, 400])
q1, q3 = np.percentile(times, [25, 75])
low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
mad = np.median(np.abs(times - np.median(times)))
modified = 0.6745 * (times - np.median(times)) / mad
z = (times - times.mean()) / times.std(ddof=1)
print("IQR rule:", times[(times < low) | (times > high)], " limits", low, high)
print("MAD rule:", times[np.abs(modified) > 3.5], f" score {modified.max():.1f}")
print(f"z-score of 400: {z.max():.2f}, mean {times.mean():.1f}, std {times.std(ddof=1):.1f}")
```

```text
IQR rule: [400]  limits 20.0 70.0
MAD rule: [400]  score 32.2
z-score of 400: 2.47, mean 86.9, std 126.8
```

The ordinary z-score, $`(x - \bar x)/s`$, misses it: 400 pulls the mean to 87 and inflates $s$ to 127, hiding itself. In fact no value in a sample of size $n$ can have a z-score above $(n-1)/\sqrt n$, which is 2.47 for $n = 8$. With ten values or fewer, the rule "beyond 3" never fires. The median and MAD hardly move, although the MAD is 0, and the rule breaks, when more than half the values are equal.

Once a value is flagged, you have five options. Fix it if you can trace the error, such as seconds typed as minutes. Keep it if it is real, since the model will meet such cases. Cap it, clipping to limits learned from training data, if it is real but too influential. Transform the column (try a [log](../feature-engineering-and-scaling/README.md#7-transforms-that-change-the-shape)) if it has a long tail. Use a robust model, such as `HuberRegressor`, which gives large misses less weight, if you cannot tell errors apart.

> [!CAUTION]
> Never remove test rows to improve a score. The hard cases will still arrive; you have only stopped measuring them. A plain recording error in the test set may be corrected or excluded by a rule written without looking at the model's errors, and reported.

**Check yourself:** (1) Does the IQR rule flag 65 above? (2) A flood sensor shows the highest water level in 20 years. Remove it?

<details><summary>Answers</summary>

(1) No, 65 is inside 20 to 70. (2) No. Check the sensor, then keep it. It may be the event the model exists for.
</details>

### 8. Encoding categories

[One-hot encoding](../linear-regression/README.md#8-categories-and-interactions) gives each category a 0/1 column. In real use, rare categories get weights learned from a handful of rows, and a category unseen in training raises an error by default. `min_frequency=20` pools categories with fewer than 20 training rows into one **infrequent** column, and `handle_unknown="infrequent_if_exist"` sends unseen ones there too.

```python
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

onehot = OneHotEncoder(min_frequency=20, handle_unknown="infrequent_if_exist",
                       sparse_output=False).fit(train[["bike"]])
print(onehot.get_feature_names_out().tolist())
print(onehot.transform(pd.DataFrame({"bike": ["recumbent"]})))

sample = pd.DataFrame({"tier": ["basic", "standard", "full"]})
ordered = OrdinalEncoder(categories=[["basic", "standard", "full"]],
                         handle_unknown="use_encoded_value", unknown_value=-1)
print(OrdinalEncoder().fit_transform(sample).ravel(), ordered.fit_transform(sample).ravel())
```

```text
['bike_city', 'bike_e-bike', 'bike_mountain', 'bike_road', 'bike_infrequent_sklearn']
[[0. 0. 0. 0. 1.]]
[0. 2. 1.] [0. 1. 2.]
```

When categories have a real order, **ordinal encoding** maps them to 0, 1, 2 in that order. The tiers go basic, standard, full. State the order, because the default is alphabetical, which the first result shows. One ordinal column tells a linear model that every step adds the same time. When steps are unequal, one-hot fits better; trees split on thresholds and do not mind. Numbering unordered categories, such as bike types, invents an order.

With sixty brands, one-hot encoding makes sixty columns, and postcodes can make thousands. **Target encoding** replaces each category with one number, roughly the average target of its training rows. Categories with few rows are pulled toward the overall average, which is called **smoothing**. With $n_c$ rows in category $c$, category mean $\bar y_c$, overall mean $\bar y$ and strength $m$:

```math
e_c = \frac{n_c\,\bar y_c + m\,\bar y}{n_c + m}.
```

With $\bar y = 60$ and $m = 3$, a brand with two jobs averaging 90 gets $(180 + 180)/5 = 72$. `TargetEncoder(smooth=3)` is this formula. The default `smooth="auto"` sets $m$ per category to the target's variance inside the category divided by its variance overall. A single-row category has variance 0, so $m = 0$: its encoding is that row's own target.

A row whose own target goes into its feature lets the model read the answer, which is **leakage**. `fit_transform` prevents it with **cross-fitting**: it splits the training rows into folds and encodes each fold from the others. `fit(X, y).transform(X)` uses all rows, so the two differ. `transform` on new data uses all training rows, and an unseen category gets $\bar y$.

To test this, invent random sticker numbers, which cannot predict anything. Our minutes are whole numbers, so pass `target_type="continuous"`, or the encoder treats each value as a class. The way to seed the folds changed in 1.9, hence `FOLDS`.

```python
import sklearn
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import TargetEncoder

NEW = tuple(int(part) for part in sklearn.__version__.split(".")[:2]) >= (1, 9)
FOLDS = {"cv": KFold(5, shuffle=True, random_state=0)} if NEW else {"cv": 5, "random_state": 0}

rng = np.random.default_rng(8)
stickers = pd.DataFrame({"sticker": rng.integers(0, 800, len(jobs)).astype(str)})
S_train, S_test = stickers.loc[train.index], stickers.loc[test.index]
encoder = TargetEncoder(target_type="continuous", **FOLDS)
leaky = encoder.fit(S_train, train["minutes"]).transform(S_train)      # MISTAKE
honest = encoder.fit_transform(S_train, train["minutes"])
for name, Z in [("fit then transform", leaky), ("fit_transform", honest)]:
    model = LinearRegression().fit(Z, train["minutes"])
    print(f"{name:19s} train R2 {model.score(Z, train['minutes']):5.2f}, "
          f"test R2 {model.score(encoder.transform(S_test), test['minutes']):5.2f}")
```

```text
fit then transform  train R2  0.57, test R2 -0.45
fit_transform       train R2  0.00, test R2  0.00
```

The leaky version makes pure noise look like a strong feature, and the test score shows the truth. Inside a `Pipeline` or `ColumnTransformer`, `fit` calls `fit_transform` and `predict` calls `transform`, so you get this right automatically.

**Check yourself:** (1) Does shirt size suit ordinal encoding? Colour? (2) Why not call `fit_transform` on test data?

<details><summary>Answers</summary>

(1) Size does, colour does not. (2) It needs test targets, which a new row does not have.
</details>

## Mini-project: from raw rows to predictions

**Row repairs** (spellings, units, sentinels) look at one row and apply to any row. **Learned steps** (medians, category lists, encodings, weights) are fitted on training data. A `FunctionTransformer` puts `clean_rows` at the front of the pipeline, so that it accepts rows as typed. Removing duplicates and fixing broken targets are done to the training table beforehand, and this one needs neither.

```python
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer


def build(tier_encoder):
    prepare = ColumnTransformer([
        ("num", SimpleImputer(strategy="median", add_indicator=True), cols),
        ("tier", tier_encoder, ["tier"]),
        ("bike", OneHotEncoder(min_frequency=20, handle_unknown="infrequent_if_exist"), ["bike"]),
        ("brand", TargetEncoder(target_type="continuous", **FOLDS), ["brand"])])
    return make_pipeline(FunctionTransformer(clean_rows), prepare, LinearRegression())


X_train, X_test, y_train, y_test = train_test_split(
    raw_jobs.drop(columns="minutes"), raw_jobs["minutes"], test_size=300, random_state=0)
candidates = {"ordinal tier": build(ordered),
              "one-hot tier": build(OneHotEncoder(handle_unknown="ignore"))}
for name, pipe in candidates.items():
    scores = cross_val_score(pipe, X_train, y_train, cv=5, scoring="neg_mean_absolute_error")
    print(f"{name}: cross-validation error {-scores.mean():.2f} min")

best = candidates["one-hot tier"].fit(X_train, y_train)
for name, model in [("baseline", DummyRegressor().fit(X_train, y_train)), ("pipeline", best)]:
    print(f"{name}: test error {mean_absolute_error(y_test, model.predict(X_test)):.2f} min")

new = pd.DataFrame([
    {"bike": "MTB ", "tier": "Full", "brand": "b07", "age_years": "6", "odometer": "3100 mi"},
    {"bike": "recumbent", "tier": "basic", "brand": "Z99", "age_years": "", "odometer": "?"}])
print(best.predict(new).round())
```

```text
ordinal tier: cross-validation error 8.07 min
one-hot tier: cross-validation error 7.49 min
baseline: test error 21.20 min
pipeline: test error 7.41 min
[115.  89.]
```

The encoding was chosen on training rows and the test set used once. One-hot wins because the three tiers are not equally spaced. The second new row has an unknown bike type and brand and no readings, and still gets a prediction. That is convenient and a little dangerous: in a real system, count such rows and tell someone when they become common.

## Common mistakes

- **Editing the raw file.** Keep it, and make every change in code.
- **`errors="coerce"` without counting, or guessed date formats.** Data can vanish or change silently.
- **Deleting whatever looks unusual.** Rules come from knowledge of the subject.
- **Filling or encoding before splitting.** Those numbers belong to the training set.
- **Cleaning new data by a different route than training data.** Share one function.

## Why this matters for AI/ML

A model treats each entry as fact. A sentinel becomes a real distance, a duplicate counts twice, and no training step complains. A repair applied during training and forgotten in service gives the model inputs it has never seen; one pipeline for both removes that gap, and the [MLOps topic](../../deep-learning/mlops/README.md) builds on the idea. If one group of people has more missing values, filling and row dropping can make the model worse for them in particular. Compare gap rates and errors across groups, as [explainability and error analysis](../explainability-and-error-analysis/README.md) will.

## Summary

Keep the raw data, look before fixing, and log each change. Parse numbers and dates with explicit rules, unify spellings, then remove duplicates by a key that fits the subject. Turn sentinels into `NaN`, ask why values are missing, and fit every filler and encoder on training data. Outlier rules point at rows to investigate. A pipeline carries all of it to new rows.

## Further reading

Free books and documentation pages are listed in [resources.md](resources.md).

## Practice

- [Notebook](notebook.ipynb): the same steps on invented beehive inspection records.

  | Lesson section | Notebook section |
  |---|---|
  | 1 to 4. Repairs, duplicates, rules | 1. Look, 2. Numbers and dates, 3. Spellings and duplicates, 4. Rules |
  | 5 to 8. Gaps, outliers, encoding | 5. Why values are missing, 6. Imputers, 7. Outliers, 8. One-hot and ordinal, 9. Target encoding, 10. One pipeline |

- [Exercises](exercises/problems.md) (with [solutions](exercises/solutions.md)): ten problems, easy to harder.
- [Assignment](assignment.md): clean a veterinary clinic's records without over-cleaning them, then predict visit length.

---

[← Previous: Logistic Regression and Naive Bayes](../logistic-regression-and-naive-bayes/README.md) | [Next: Feature Engineering and Scaling →](../feature-engineering-and-scaling/README.md)
