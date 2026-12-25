# Solutions: Data Science Stack

Worked answers to the [problems](problems.md). Back to the [topic](../README.md). Run the data block from the problems page first, then the blocks here in order. Other correct solutions exist.

## 1. Matching by label

```python
morning = pd.Series({"park": 10, "pier": 7, "gate": 4})
evening = pd.Series({"gate": 6, "park": 2, "hill": 5})
print(morning + evening)
```

```text
gate    10.0
hill     NaN
park    12.0
pier     NaN
dtype: float64
```

The result has every label from both Series. `hill` and `pier` appear on one side only, so there is nothing to add and they are `NaN`. That also turns the whole result into floats. `morning.add(evening, fill_value=0)` would treat a missing side as 0.

## 2. Label or position

```python
print(sales.loc[2:4, "cups"])
print(sales.iloc[2:4, 4])
print(sales[sales["kiosk"] == "pier"].loc[:4, "order"])
```

```text
2    2.0
3    4.0
4    6.0
Name: cups, dtype: float64
2    2.0
3    4.0
Name: cups, dtype: float64
2    3
3    4
Name: order, dtype: int64
```

`loc` slices by label and includes the end, so it returns labels 2, 3 and 4. `iloc` slices by position and stops before 4. In the last line the filter keeps the original labels (2, 3, 6, 9), and `loc[:4]` takes those up to label 4, which are 2 and 3.

## 3. Weekend money

```python
money = sales.copy()
money["revenue"] = money["cups"] * money["price"]
weekend = money["day"].dt.dayofweek >= 5                # Monday is 0, Saturday is 5
print(money.loc[weekend & (money["revenue"] > 10), ["order", "day", "revenue"]])
print(money["revenue"].isna().sum())
```

```text
   order        day  revenue
4      5 2031-05-03     15.0
6      7 2031-05-04     31.5
1
```

Order 8 has no recorded `cups`, and arithmetic with `NaN` gives `NaN`. A comparison with `NaN` is `False`, so a filter drops the row without telling you.

## 4. Repair the price rise

```python
prices = sales.copy()
prices.loc[prices["drink"] == "juice", "price"] += 0.5
print(prices.loc[prices["drink"] == "juice", "price"].tolist())
```

```text
[3.5, 4.0, 4.0, 3.5]
```

The broken line first built a new table with `prices[mask]` and then changed that temporary table. One `loc` call names the rows and the column together, so it writes into `prices`.

## 5. One row per kiosk

```python
per_kiosk = sales.groupby("kiosk").agg(
    orders=("order", "size"),
    recorded=("cups", "count"),
    total_cups=("cups", "sum"),
    largest=("cups", "max"),
)
print(per_kiosk.sort_values("total_cups", ascending=False))
```

```text
       orders  recorded  total_cups  largest
kiosk
pier        4         4        20.0      9.0
park        5         4        16.0      6.0
gate        1         1         1.0      1.0
```

`park` has 5 orders but 4 recorded cup counts. `sum` skips the missing one, so its total is lower than the truth by an unknown amount.

## 6. Add the seats

```python
with_seats = sales.merge(kiosks, on="kiosk", how="left", validate="many_to_one")
print(len(sales), len(with_seats), len(sales.merge(kiosks, on="kiosk")))
print(with_seats.loc[with_seats["seats"].isna(), ["order", "kiosk"]])
```

```text
10 10 9
   order kiosk
5      6  gate
```

Many orders belong to one kiosk, hence `many_to_one`. The `gate` kiosk is not in `kiosks`. A left join keeps its order, and an inner join loses it.

## 7. Wide and back

```python
wide = sales.pivot_table(index="day", columns="kiosk", values="cups",
                         aggfunc="sum", fill_value=0)
tidy = wide.reset_index().melt(id_vars="day", value_name="cups")
print(wide)
print(len(tidy), sales.groupby(["day", "kiosk"]).ngroups, tidy["cups"].sum())
```

```text
kiosk       gate  park  pier
day
2031-05-02   0.0   8.0   2.0
2031-05-03   1.0   6.0   4.0
2031-05-04   0.0   0.0   9.0
2031-05-05   0.0   2.0   5.0
12 9 37.0
```

The wide table has a cell for every combination of 4 days and 3 kiosks, so melting gives 12 rows. Only 9 combinations occur in the data. The other 3 are zeros that the pivot added. The `park` zero on 4 May is different in kind: an order exists there, but its cups were not recorded, and the sum of nothing is 0.

## 8. Standardise by hand

```python
from sklearn.preprocessing import StandardScaler

columns = sales[["price", "temp_c"]]
values = columns.to_numpy()
by_hand = (values - values.mean(axis=0)) / values.std(axis=0)
library = StandardScaler().fit_transform(columns)
print(np.allclose(by_hand, library))

with_pandas = (columns - columns.mean()) / columns.std()
print((library / with_pandas.to_numpy())[0].round(4), round(float(np.sqrt(10 / 9)), 4))
```

```text
True
[1.0541 1.0541] 1.0541
```

pandas `std` divides the squared deviations by $`n-1`$, while NumPy's default and `StandardScaler` divide by $`n`$. The two standard deviations therefore differ by the factor $`\sqrt{n/(n-1)}`$, here with $`n = 10`$. Pass `ddof=0` to pandas to match.

## 9. A pipeline for cups

```python
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def make_sales(n=400, seed=3):
    rng = np.random.default_rng(seed)
    drink = rng.choice(["tea", "coffee", "juice"], n)
    temp = rng.uniform(8, 30, n).round(1)
    price = rng.choice([2.0, 2.5, 3.0, 3.5], n)
    effect = np.select([drink == "juice", drink == "tea"], [0.4, -0.1], 0.1)
    cups = 9 + effect * (temp - 18) - 1.2 * price + rng.normal(0, 0.8, n)
    return pd.DataFrame({"drink": drink, "temp_c": temp, "price": price,
                         "cups": np.clip(cups, 0, None).round()})


data = make_sales()
LinearRegression().fit(data[["temp_c"]], data["cups"])        # two brackets

X_train, X_test, y_train, y_test = train_test_split(
    data[["drink", "temp_c", "price"]], data["cups"], test_size=0.25, random_state=0)
pipe = Pipeline([
    ("prepare", ColumnTransformer([
        ("num", StandardScaler(), ["temp_c", "price"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["drink"]),
    ])),
    ("model", LinearRegression()),
])
pipe.fit(X_train, y_train)
baseline = DummyRegressor().fit(X_train, y_train)
print(round(baseline.score(X_test, y_test), 3), round(pipe.score(X_test, y_test), 3))
```

```text
-0.002 0.276
```

In the generator, warmth raises juice sales and lowers tea sales. The pipeline has one weight for `temp_c`, shared by all drinks, plus a constant shift for each drink. It cannot give each drink its own slope. Adding the columns temperature times "is juice" and temperature times "is tea" would, and it raises the test score to about 0.79. Building such columns is part of [Feature Engineering](../../feature-engineering-and-scaling/README.md).

## 10. Your own transformer

```python
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class Centre(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.means_ = np.asarray(X, dtype=float).mean(axis=0)
        return self

    def transform(self, X):
        check_is_fitted(self)
        return np.asarray(X, dtype=float) - self.means_


train = X_train[["temp_c", "price"]]
new = X_test[["temp_c", "price"]]
mine = Centre()
library = StandardScaler(with_std=False)
print(np.allclose(mine.fit_transform(train), library.fit_transform(train)))
print(np.allclose(mine.transform(new), library.transform(new)))
print(mine.transform(new).mean(axis=0).round(3))
```

```text
True
True
[0.421 0.065]
```

`y=None` lets the transformer sit inside a pipeline, which passes the targets to every `fit`. The new data are shifted by the training means, not their own, so their column means are near zero and not exactly zero. That is intended: a new example must be treated the same way as the training examples, even when it arrives alone.
