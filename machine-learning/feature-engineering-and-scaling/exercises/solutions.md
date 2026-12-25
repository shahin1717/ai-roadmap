# Solutions: Feature Engineering and Scaling

Worked answers to the [problems](problems.md). Back to the [topic](../README.md). Code under one heading runs on its own, and other correct solutions exist.

## 1. Three scalers by hand

The minimum is 2 and the range 28. The mean is 10, and the squared deviations $64, 36, 16, 4, 400$ add to 520, so $s = \sqrt{520/5} = 10.20$. The median is 6 and the quartiles are 4 and 8, so the IQR is 4.

| Value | Min-max | Standard | Robust |
|---|---|---|---|
| 2 | 0 | -0.78 | -1 |
| 4 | 0.07 | -0.59 | -0.5 |
| 6 | 0.14 | -0.39 | 0 |
| 8 | 0.21 | -0.20 | 0.5 |
| 30 | 1 | 1.96 | 6 |
| new: 40 | 1.36 | 2.94 | 8.5 |

The new value lies above 1 under min-max because it is larger than anything seen in `fit`.

## 2. Months on a circle

The angles are 30, 210 and 360 degrees. January is $(\sin, \cos) = (0.5, 0.866)$, July is $(-0.5, -0.866)$ and December is $(0, 1)$. From January to December the distance is $\sqrt{0.5^2 + 0.134^2} = 0.52$. From January to July it is $\sqrt{1^2 + 1.732^2} = 2$, the diameter. As plain numbers, January would be 11 from December and only 6 from July.

## 3. Only the past

| Visit | Bill | Earlier visits | Mean of all earlier | Mean of last two earlier |
|---|---|---|---|---|
| 1 | 40 | 0 | missing | missing |
| 2 | 60 | 1 | 40 | 40 |
| 3 | 20 | 2 | 50 | 50 |
| 4 | 100 | 3 | 40 | 40 |
| 5 | 80 | 4 | 55 | 60 |

The first visit has no history. Leave it missing and [impute or flag it](../../data-cleaning/README.md). A zero would claim that the customer used to pay nothing, so if you do fill it with zero, the count must be there to tell the two apart.

## 4. Useful, or unavailable?

1, 2 and 5 are known when the order is placed, provided the courier's usual speed comes from earlier deliveries only. Feature 3 uses deliveries made after the order, including the one being predicted. Replace it with the average over earlier deliveries to the street. Feature 4 happens during the delivery and is part of the quantity you predict.

## 5. Change the units

(a) The weight becomes 1000 times smaller and the predictions stay the same. (b) The distance now dominates the neighbour search, so predictions change. (c) The thresholds are multiplied by 1000 and the predictions stay the same. (d) The weight needed is tiny, so the penalty hardly touches it: the predictions change.

```python
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor

rng = np.random.default_rng(5)
km = rng.uniform(0, 10, 200)
stops = rng.integers(0, 10, 200)
y = 3 * km + 2 * stops + rng.normal(0, 1, 200)
in_km, in_m = np.column_stack([km, stops]), np.column_stack([1000 * km, stops])

for model in [LinearRegression(), KNeighborsRegressor(5),
              DecisionTreeRegressor(max_depth=4, random_state=0), Ridge(alpha=100)]:
    first = model.fit(in_km, y).predict(in_km)
    second = model.fit(in_m, y).predict(in_m)
    print(f"{type(model).__name__:22s} largest change {np.abs(first - second).max():.2f}")
```

```text
LinearRegression       largest change 0.00
KNeighborsRegressor    largest change 13.62
DecisionTreeRegressor  largest change 0.00
Ridge                  largest change 0.92
```

## 6. Find the leak

The window includes the current bill, because `shift(1)` is missing. The function also trusts the row order: if the table is not sorted by day, "previous" means nothing. Sorting and then returning the result with the original index keeps each value on its own row.

```python
import numpy as np
import pandas as pd


def previous_average(visits):
    ordered = visits.sort_values("day", kind="stable")
    past = ordered.groupby("customer")["bill"].transform(
        lambda s: s.shift(1).rolling(2, min_periods=1).mean())
    return past.reindex(visits.index)


rng = np.random.default_rng(6)
visits = pd.DataFrame({"customer": rng.integers(0, 100, 3000),
                       "day": rng.permutation(3000),
                       "bill": rng.normal(50, 8, 3000)})
print(f"correlation with the current bill: {visits['bill'].corr(previous_average(visits)):.2f}")
```

```text
correlation with the current bill: 0.02
```

## 7. Choose a transform

```python
import numpy as np
from scipy.stats import skew
from sklearn.preprocessing import PowerTransformer

returns = np.random.default_rng(8).negative_binomial(1, 0.08, 1000).astype(float)
print("zeros:", int((returns == 0).sum()))
for name, values in [("raw", returns), ("sqrt", np.sqrt(returns)), ("log1p", np.log1p(returns)),
                     ("yeo-johnson", PowerTransformer().fit_transform(returns.reshape(-1, 1)).ravel())]:
    print(f"{name:12s} skew {skew(values):5.2f}")
try:
    PowerTransformer(method="box-cox").fit(returns.reshape(-1, 1))
except ValueError as error:
    print("box-cox:", error)
```

```text
zeros: 82
raw          skew  1.84
sqrt         skew  0.32
log1p        skew -0.42
yeo-johnson  skew -0.04
box-cox: The Box-Cox transformation can only be applied to strictly positive data
```

Box-Cox takes a logarithm or a power of $x$ itself and needs every value above zero. `log1p` shifts by one first and here overshoots into a left skew. Yeo-Johnson also shifts, then picks its own power, and comes closest to symmetric. The zeros stay a pile at one end whatever you do, since equal values stay equal.

## 8. A cycle transformer

```python
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline


class Cycle(TransformerMixin, BaseEstimator):
    def __init__(self, period=24):
        self.period = period

    def fit(self, X, y=None):
        self.name_ = X.columns[0]
        return self

    def transform(self, X):
        angle = 2 * np.pi * np.asarray(X)[:, 0] / self.period
        return np.column_stack([np.sin(angle), np.cos(angle)])

    def get_feature_names_out(self, input_features=None):
        return np.array([f"{self.name_}_sin", f"{self.name_}_cos"], dtype=object)


rng = np.random.default_rng(9)
month = rng.integers(1, 13, 400)
heating = 50 + 30 * np.cos(2 * np.pi * (month - 1) / 12) + rng.normal(0, 4, 400)
data = pd.DataFrame({"month": month, "heating": heating})

folds = KFold(10, shuffle=True, random_state=0)
cycle = make_pipeline(Cycle(period=12), LinearRegression())
for name, model in [("raw month", LinearRegression()), ("sine and cosine", cycle)]:
    scores = cross_val_score(model, data[["month"]], data["heating"], cv=folds,
                             scoring="neg_root_mean_squared_error")
    print(f"{name:16s} RMSE {-scores.mean():.2f}")
print(cycle.fit(data[["month"]], data["heating"])[:-1].get_feature_names_out())
```

```text
raw month        RMSE 21.08
sine and cosine  RMSE 4.07
['month_sin' 'month_cos']
```

The target is high in winter at both ends of the year, which no straight line in the month number can draw. `fit` learns only the column name, and the transform itself needs nothing from the data.

## 9. The feature selection cannot see

```python
import numpy as np
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(10)
width, height = rng.uniform(1, 10, 300), rng.uniform(1, 10, 300)
noise = rng.normal(size=(300, 5))
y = 2 * width * height + rng.normal(0, 5, 300)
everything = np.column_stack([width, height, noise])

folds = KFold(10, shuffle=True, random_state=0)
for name, model, X in [
        ("all seven columns", LinearRegression(), everything),
        ("best two columns", make_pipeline(SelectKBest(f_regression, k=2), LinearRegression()), everything),
        ("width * height", LinearRegression(), (width * height).reshape(-1, 1))]:
    scores = cross_val_score(model, X, y, cv=folds, scoring="neg_root_mean_squared_error")
    print(f"{name:18s} RMSE {-scores.mean():.2f}")
```

```text
all seven columns  RMSE 15.01
best two columns   RMSE 14.69
width * height     RMSE 5.14
```

Selection keeps `width` and `height` and drops the noise columns, which changes little. Most of the error in (a) and (b) comes from the missing product, which a weighted sum of width and height cannot express. The single engineered column brings the error down to the noise in the data.

## 10. Bins, spline or nothing?

```python
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import KBinsDiscretizer, PolynomialFeatures, SplineTransformer

rng = np.random.default_rng(11)
x = rng.uniform(0, 10, 200).reshape(-1, 1)
y = (x.ravel() - 5) ** 2 + rng.normal(0, 3, 200)
folds = KFold(10, shuffle=True, random_state=0)

steps = {"bins": KBinsDiscretizer(5, encode="onehot-dense", strategy="uniform"),
         "line": PolynomialFeatures(1), "spline": SplineTransformer(n_knots=5, degree=3),
         "degree 2": PolynomialFeatures(2)}
errors = {}
for name, step in steps.items():
    model = make_pipeline(step, LinearRegression())
    errors[name] = -cross_val_score(model, x, y, cv=folds, scoring="neg_root_mean_squared_error")
    wins = (errors[name] < errors["bins"]).sum()
    print(f"{name:9s} RMSE {errors[name].mean():.2f}   beats bins in {wins:2d} of 10 folds")
```

```text
bins      RMSE 4.39   beats bins in  0 of 10 folds
line      RMSE 7.49   beats bins in  0 of 10 folds
spline    RMSE 3.06   beats bins in 10 of 10 folds
degree 2  RMSE 3.04   beats bins in 10 of 10 folds
```

The line cannot bend and is far worse than everything else. Degree 2 matches the rule that made the data, so it is the simplest good choice, with the spline close behind. If the curve had a flat stretch and a sharp turn, or if you saw waves in the residuals of the quadratic, the spline would be the better bet. (`PolynomialFeatures(1)` only passes the column through, with a constant.)
