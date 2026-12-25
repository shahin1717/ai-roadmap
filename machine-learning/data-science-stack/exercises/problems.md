# Exercises: Data Science Stack

Ten problems, easy to harder. For problems 1 and 2, write down your answer before running anything. Worked answers are in [solutions.md](solutions.md). Give each problem a real attempt before you open them. Back to the [topic](../README.md).

## The data

A small company runs drink kiosks. All numbers are invented. Run this first, in a notebook or at the top of your script; every problem uses it.

```python
import io

import numpy as np
import pandas as pd

sales = pd.read_csv(io.StringIO("""order,kiosk,day,drink,cups,price,temp_c
1,park,2031-05-02,tea,3,2.0,14
2,park,2031-05-02,juice,5,3.0,14
3,pier,2031-05-02,juice,2,3.5,13
4,pier,2031-05-03,tea,4,2.5,18
5,park,2031-05-03,coffee,6,2.5,19
6,gate,2031-05-03,tea,1,2.0,19
7,pier,2031-05-04,juice,9,3.5,24
8,park,2031-05-04,juice,,3.0,23
9,park,2031-05-05,tea,2,2.0,16
10,pier,2031-05-05,coffee,5,3.0,16
"""), parse_dates=["day"])
kiosks = pd.DataFrame({"kiosk": ["park", "pier"], "seats": [12, 8]})
```

## Warm up

**1. Matching by label.** What does this print? Which entries are missing, and why?

```python
morning = pd.Series({"park": 10, "pier": 7, "gate": 4})
evening = pd.Series({"gate": 6, "park": 2, "hill": 5})
print(morning + evening)
```

**2. Label or position?** `sales` has the default row labels 0 to 9. How many rows does each line return?

```python
print(sales.loc[2:4, "cups"])
print(sales.iloc[2:4, 4])
print(sales[sales["kiosk"] == "pier"].loc[:4, "order"])
```

**3. Weekend money.** Add a column `revenue` (cups times price) to a copy of `sales`. Show the `order`, `day` and `revenue` of weekend orders with a revenue above 10. How many orders have no revenue, and why?

## Core

**4. Repair the price rise.** This code should raise the price of every juice by 0.5. It does not. Explain why, fix it, and print the juice prices.

```python
prices = sales.copy()
prices[prices["drink"] == "juice"]["price"] += 0.5
print(prices.loc[prices["drink"] == "juice", "price"].tolist())
```

**5. One row per kiosk.** With named aggregation, make a table with the number of orders, the number of orders whose cups were recorded, the total cups and the largest single order for each kiosk. Sort it by total cups, largest first.

**6. Add the seats.** Merge `kiosks` into `sales` so that no order is lost. State the relationship with `validate`. Which orders have no seat count? How many rows would an inner join keep?

**7. Wide and back.** Make a table of total cups with one row per day and one column per kiosk, with 0 where a kiosk sold nothing. Turn it back into a tidy table. Why does the tidy table have more rows than `sales.groupby(["day", "kiosk"])` has groups?

**8. Standardise by hand.** Standardise the columns `price` and `temp_c` with NumPy and check your result against `StandardScaler`. Then do it with `DataFrame.mean` and `DataFrame.std`. The numbers differ: by what factor, and why?

## Harder

**9. A pipeline for cups.** This function makes more sales.

```python
def make_sales(n=400, seed=3):
    rng = np.random.default_rng(seed)
    drink = rng.choice(["tea", "coffee", "juice"], n)
    temp = rng.uniform(8, 30, n).round(1)
    price = rng.choice([2.0, 2.5, 3.0, 3.5], n)
    effect = np.select([drink == "juice", drink == "tea"], [0.4, -0.1], 0.1)
    cups = 9 + effect * (temp - 18) - 1.2 * price + rng.normal(0, 0.8, n)
    return pd.DataFrame({"drink": drink, "temp_c": temp, "price": price,
                         "cups": np.clip(cups, 0, None).round()})
```

First, `LinearRegression().fit(data["temp_c"], data["cups"])` fails. Fix it. Then split 75 to 25 with `random_state=0`, build a `Pipeline` that standardises `temp_c` and `price` and one-hot encodes `drink`, and compare its test score with `DummyRegressor`. Why can this model not fit the data as well as the noise level would allow?

**10. Your own transformer.** Write `Centre`, a transformer that subtracts from each column the mean learned in `fit`. Inherit from `TransformerMixin` and `BaseEstimator`, so that `fit_transform` comes for free. Check it against `StandardScaler(with_std=False)` on training data and on new data. What are the column means of the transformed new data, and why are they not zero?
