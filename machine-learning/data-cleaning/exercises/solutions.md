# Solutions: Data Cleaning

Back to the [problems](problems.md) and the [topic](../README.md). The code blocks can be run one after another in one Python session.

## 1. What gets lost?

`"12"` becomes 12, `" 7 "` becomes 7 (surrounding spaces are ignored) and `"1e3"` becomes 1000 (scientific notation). `"12,5"`, `"3 kg"` and `""` become `NaN`. Replace the comma by a point for the first, after checking that commas are decimal marks here, and strip the unit for the second.

```python
import numpy as np
import pandas as pd

column = pd.Series(["12", "12,5", " 7 ", "3 kg", "", "1e3"])
print(pd.to_numeric(column, errors="coerce").tolist())
fixed = column.str.replace(",", ".", regex=False).str.replace("kg", "", regex=False)
print(pd.to_numeric(fixed, errors="coerce").tolist())
```

```text
[12.0, nan, 7.0, nan, nan, 1000.0]
[12.0, 12.5, 7.0, 3.0, nan, 1000.0]
```

The empty string stays a gap, which is correct.

## 2. Two date styles and one impossible day

```python
column = pd.Series(["2031-02-27", "28/02/2031", "30/02/2031", "2031-03-01"])
dates = pd.to_datetime(column, format="%Y-%m-%d", errors="coerce")
dates = dates.fillna(pd.to_datetime(column, format="%d/%m/%Y", errors="coerce"))
print(dates.dt.strftime("%d %B").fillna("NaT").tolist())
print(column[dates.isna()].tolist())
```

```text
['27 February', '28 February', 'NaT', '01 March']
['30/02/2031']
```

February has no day 30, so no date can be made from that entry. Keep it as missing and look up the source. Guessing 28 February or 2 March would invent a fact.

## 3. Town names

```python
names = pd.Series(["Elm Ford", "elm-ford", " ELMFORD", "Elm  Ford", "Oakby", "oakby ", "Okaby"])
key = names.str.lower().str.replace(r"[\s\-]", "", regex=True)
print(key.value_counts().sort_index().to_dict())
```

```text
{'elmford': 4, 'oakby': 2, 'okaby': 1}
```

Removing case, spaces and hyphens merges the four Elm Ford entries and the two Oakby entries. `okaby` looks like a typing slip for Oakby, but it could be another place. Check a list of real town names or ask, then add it to a mapping by hand. An automatic "closest match" can merge two real towns with similar names.

## 4. Choosing the key

```python
loans = pd.DataFrame({
    "loan_id": [1, 2, 3, 3, 4, 4],
    "member": ["M4", "M4", "M9", "M9", "M2", "M2"],
    "day": ["2031-05-02"] * 4 + ["2031-05-03"] * 2,
    "book": ["B10", "B77", "B10", "B10", "B31", "B13"]})
for key in [None, "loan_id", ["member", "day"]]:
    print(key, len(loans.drop_duplicates(subset=key)))
print(loans[loans["loan_id"].duplicated(keep=False)].to_string(index=False))
```

```text
None 5
loan_id 4
['member', 'day'] 3
 loan_id member        day book
       3     M9 2031-05-02  B10
       3     M9 2031-05-02  B10
       4     M2 2031-05-03  B31
       4     M2 2031-05-03  B13
```

All columns leave 5 rows, `loan_id` leaves 4, and `member` with `day` leaves 3. The pair is wrong: member M4 borrowed two books on one day. `loan_id` is meant to identify a loan, but loan 4 has two different books, so one of those rows is wrong or the numbering failed. Ask before dropping either.

## 5. Rules as code

```python
orders = pd.DataFrame({
    "quantity": [2, 0, 1.5, 3, 1],
    "discount": [0.1, 0.0, 0.2, 15.0, 0.0],
    "ordered": pd.to_datetime(["2031-06-01"] * 5),
    "shipped": pd.to_datetime(["2031-06-02", "2031-06-03", None, "2031-06-04", "2031-05-30"])})
rules = {
    "quantity": lambda t: (t["quantity"] < 1) | (t["quantity"] % 1 != 0),
    "discount": lambda t: ~t["discount"].between(0, 1),
    "shipped early": lambda t: t["shipped"] < t["ordered"],
}
for name, rule in rules.items():
    print(name, orders.index[rule(orders)].tolist())
```

```text
quantity [1, 2]
discount [3]
shipped early [4]
```

An empty `shipped` compares as `False`, so it is not reported. That is right if an empty date means "not shipped yet". The discount of 15 is probably 15%, typed as a percentage, which you could repair after confirming. Note that `between` is `False` for a missing discount, so `~between` would flag it: decide that on purpose.

## 6. Why is it missing?

1. MCAR, if drops happen regardless of the patient or the value. You would check whether one busy shift drops more.
2. MAR: the gap depends on the watch model, which you have. It stays MAR if, among members with the same watch, gaps do not depend on the heart rate.
3. MNAR: the gap depends on the number that is missing. A second source, such as a follow-up of non-responders, would show how much.
4. MNAR for the rainfall value, because the gauge fails when the value is high. A second gauge nearby would turn part of it into something you can estimate from observed data.

## 7. Outliers by hand

Sorted, the seven values are 12, 14, 15, 15, 16, 18, 41. The first quartile sits at position $0.25 \times 6 = 1.5$ counted from 0, halfway between 14 and 15: 14.5. The third sits at position 4.5, halfway between 16 and 18: 17. The IQR is 2.5 and the limits are $14.5 - 3.75 = 10.75$ and $17 + 3.75 = 20.75$. The median is 15, the distances from it are 3, 1, 0, 0, 1, 3, 26, and their median is 1. The modified z-score of 41 is $0.6745 \times 26 / 1 = 17.5$.

```python
d = np.array([12, 14, 15, 15, 16, 18, 41])
q1, q3 = np.percentile(d, [25, 75])
mad = np.median(np.abs(d - np.median(d)))
print(q1, q3, q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1))
print(mad, round(0.6745 * (41 - np.median(d)) / mad, 1))
print(round((d.max() - d.mean()) / d.std(ddof=1), 2), round(6 / np.sqrt(7), 2))
```

```text
14.5 17.0 10.75 20.75
1.0 17.5
2.23 2.27
```

With $n = 7$ the largest possible z-score (using the sample standard deviation) is $(n-1)/\sqrt n = 2.27$, so nothing can exceed 3.

## 8. Group medians without leakage

```python
def fill_by_group(train, new, group, column):
    medians = train.groupby(group)[column].median()
    fallback = train[column].median()
    estimate = new[group].map(medians).fillna(fallback)
    return new[column].fillna(estimate)


train = pd.DataFrame({"kind": ["a", "a", "a", "b", "b"], "kg": [1.0, 2, 3, 10, 12]})
new = pd.DataFrame({"kind": ["a", "a", "b", "c"], "kg": [np.nan, 9.0, np.nan, np.nan]})
print(fill_by_group(train, new, "kind", "kg").tolist())
```

```text
[2.0, 9.0, 11.0, 3.0]
```

The gap in group `a` gets 2 from training. The new rows alone would have said 9. Group `c` gets the overall training median, 3.

## 9. Target encoding by hand

The overall mean is $(10 + 14 + 30 + 20 + 22 + 24)/6 = 20$. Each encoding is (sum in the shop + 2 times 20) divided by (rows in the shop + 2): A is $64/4 = 16$, B is $70/3 = 23.33$, C is $106/5 = 21.2$, and the unseen D gets 20.

```python
from sklearn.preprocessing import TargetEncoder

shops = pd.DataFrame({"shop": ["A", "A", "B", "C", "C", "C"]})
sales = [10.0, 14, 30, 20, 22, 24]
for smooth in [2.0, "auto"]:
    encoder = TargetEncoder(smooth=smooth, target_type="continuous").fit(shops, sales)
    values = encoder.transform(pd.DataFrame({"shop": ["A", "B", "C", "D"]}))
    print(smooth, values.ravel().round(2).tolist())
```

```text
2.0 [16.0, 23.33, 21.2, 20.0]
auto [12.36, 30.0, 21.96, 20.0]
```

With `"auto"`, shop B has one row, so its within-category variance is 0 and there is no smoothing: it is encoded as 30, its own target. Encoding the training row that way hands the model its answer, which is why training features must come from `fit_transform`. `fit` and `transform` are used here only to inspect the stored values. Without `target_type="continuous"`, these whole numbers would be read as classes.

## 10. Find three mistakes

The mistakes: the mean used for filling was computed from all rows, test included; the worst 10% of test errors were removed before reporting; and there is no baseline, so the number cannot be judged. A further weakness is that the filled rows are indistinguishable from real ages.

```python
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(0)
data = pd.DataFrame({"age": rng.uniform(0, 10, 400)})
data["cost"] = 20 + 6 * data["age"] + rng.normal(0, 8, 400)
data.loc[rng.random(400) < 0.3, "age"] = np.nan

train, test = train_test_split(data, test_size=100, random_state=0)
model = make_pipeline(SimpleImputer(add_indicator=True), LinearRegression())
for name, m in [("baseline", DummyRegressor()), ("pipeline", model)]:
    m.fit(train[["age"]], train["cost"])
    print(f"{name}: error {mean_absolute_error(test['cost'], m.predict(test[['age']])):.2f}")
```

```text
baseline: error 15.99
pipeline: error 10.59
```

The original script prints `error 8.03`. The honest error is 10.59, mostly because the hardest rows are counted again, and many of those have no age. Here the gaps are random, so the indicator carries no information; on real data it might.
