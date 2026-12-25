# Exercises: Data Cleaning

Ten problems, roughly from easy to harder. Try each before opening the [solutions](solutions.md). All data is invented. Back to the [topic](../README.md).

## 1. What gets lost?

Without running code, say which entries of this column become `NaN` with `pd.to_numeric(column, errors="coerce")`, and what the others become: `"12"`, `"12,5"`, `" 7 "`, `"3 kg"`, `""`, `"1e3"`. Then say how you would repair the two that hold a readable number.

## 2. Two date styles and one impossible day

A column holds `"2031-02-27"`, `"28/02/2031"`, `"30/02/2031"` and `"2031-03-01"`. You know that slashes mean day first. Parse the column with explicit formats and find the entry that stays `NaT`. Why is that the right result?

## 3. Town names

Turn `["Elm Ford", "elm-ford", " ELMFORD", "Elm  Ford", "Oakby", "oakby ", "Okaby"]` into as few towns as you can justify. Which entry should you not repair without asking, and why?

## 4. Choosing the key

A library exports these loans. Count the rows left after removing duplicates with each key: (a) all columns, (b) `loan_id`, (c) `member` and `day`. Which key is right?

| loan_id | member | day | book |
|---|---|---|---|
| 1 | M4 | 2031-05-02 | B10 |
| 2 | M4 | 2031-05-02 | B77 |
| 3 | M9 | 2031-05-02 | B10 |
| 3 | M9 | 2031-05-02 | B10 |
| 4 | M2 | 2031-05-03 | B31 |
| 4 | M2 | 2031-05-03 | B13 |

## 5. Rules as code

An online order table has `quantity`, `discount` (a share between 0 and 1), `ordered` and `shipped` (dates, `shipped` may be empty). Write one rule for each of: quantity is a whole number of at least 1; discount lies between 0 and 1; an order is not shipped before it is placed. Run them on a small table of your own that breaks each rule once. Decide what your rules say about an empty `shipped`.

## 6. Why is it missing?

Name the mechanism (MCAR, MAR or MNAR) that best fits each case, and say what you would want to know to be surer.

1. A tube of blood is dropped now and then, and that sample has no result.
2. A gym's app records resting heart rate only on newer watches, and you know each member's watch model.
3. In a survey, people who drink a lot more often skip the question about weekly drinks.
4. A rain gauge stops recording during the heaviest storms.

## 7. Outliers by hand

Daily deliveries: 12, 14, 15, 15, 16, 18, 41. Compute the quartiles with linear interpolation, the IQR limits, the MAD and the modified z-score of 41. Then explain, without computing it, why no rule of the form "z-score above 3" could flag any of these seven values.

## 8. Group medians without leakage

Write `fill_by_group(train, new, group, column)` that fills gaps in `column` of `new` with the median of the same group in `train`. A group that never appears in `train` gets the overall training median. Test it on a case where using `new`'s own values would give a different answer.

## 9. Target encoding by hand

Training rows: shop A has sales 10 and 14, shop B has 30, shop C has 20, 22 and 24. With `smooth=2`, compute the three encodings and the value for an unseen shop D by hand, then check with `TargetEncoder`. What does `smooth="auto"` give shop B, and why is that a risk?

## 10. Find three mistakes

This script predicts a repair cost. It runs, and it reports a score that cannot be trusted. Find three mistakes and fix them.

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(0)
data = pd.DataFrame({"age": rng.uniform(0, 10, 400)})
data["cost"] = 20 + 6 * data["age"] + rng.normal(0, 8, 400)
data.loc[rng.random(400) < 0.3, "age"] = np.nan

data["age"] = data["age"].fillna(data["age"].mean())
train, test = train_test_split(data, test_size=100, random_state=0)
model = LinearRegression().fit(train[["age"]], train["cost"])
error = np.abs(test["cost"] - model.predict(test[["age"]]))
print(f"error {error[error < error.quantile(0.9)].mean():.2f}")
```

Also change one thing that would let the model know which ages were filled.
