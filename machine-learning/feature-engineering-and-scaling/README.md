# Feature Engineering and Scaling

**Course:** [Machine Learning](../README.md) · **Hands-on:** [notebook.ipynb](notebook.ipynb) · **Practice:** [exercises](exercises/problems.md), [assignment](assignment.md)

A laundry wants to know how long a load of wet hotel linen will need in the dryer. It records the weight going in, the dry weight and the dryer's power, and a model has to turn those into minutes. The model gets much better once you hand it "kilograms of water per kilowatt", a column nobody measured. Building columns like that is **feature engineering**, and this topic also covers how to put columns on scales and shapes a model can work with.

## Learning goals

By the end of this topic you can:

- build features from domain knowledge (differences, ratios, counts, past averages per group) without using information from the future;
- turn timestamps into weekday, elapsed time and a sine and cosine pair;
- check with cross-validation whether a feature helps, and select features inside a pipeline;
- compute min-max, standard and robust scaling by hand and say which models need them;
- use log, Box-Cox and Yeo-Johnson transforms on features and on the target;
- write your own transformer that works inside a scikit-learn pipeline.

## Prerequisites

- [Linear Regression](../linear-regression/README.md): [interactions](../linear-regression/README.md#8-categories-and-interactions), [polynomials](../linear-regression/README.md#9-polynomial-features-overfitting-and-extrapolation), [residuals and the log target](../linear-regression/README.md#7-residual-plots-a-log-target-and-the-assumptions), RMSE.
- [KNN and Model Evaluation](../knn-and-model-evaluation/README.md): [distance and scaling](../knn-and-model-evaluation/README.md#2-distance-and-scaling), [cross-validation](../knn-and-model-evaluation/README.md#5-cross-validation), [leakage](../knn-and-model-evaluation/README.md#6-data-leakage).
- [Data Science Stack](../data-science-stack/README.md): [groupby](../data-science-stack/README.md#4-groups-joins-and-reshaping), [pipelines](../data-science-stack/README.md#7-pipelines-and-mixed-columns), [your own estimator](../data-science-stack/README.md#8-your-own-estimator).
- Python 3.10 or newer with NumPy, pandas, scikit-learn, SciPy and Matplotlib. The code was run with pandas 3.0 and scikit-learn 1.9 and is written to work on pandas 2.2 and scikit-learn 1.6 too.

## Outline

Building: [one good feature](#1-one-good-feature-can-beat-a-bigger-model), [the past](#2-ratios-counts-and-only-the-past), [dates](#3-dates-times-and-cycles), [binning](#4-binning-and-what-it-loses), [choosing](#5-does-a-feature-help-and-which-ones-to-keep). Preparing: [scaling](#6-scaling-three-ways-and-who-needs-it), [changing shape](#7-transforms-that-change-the-shape), [your own transformer](#8-your-own-transformer). Then a [mini-project](#mini-project-the-dryer-timer).

> [!NOTE]
> **Concept ownership.** This topic teaches feature construction, selection in brief, scaling and power transforms. Later topics recap them and link back here (see the [ownership map](../../docs/design-notes.md)).

| Left for later | Where |
|---|---|
| Encoding categories, missing values, outliers | [Data cleaning](../data-cleaning/README.md) |
| Penalties such as ridge and lasso | [Regularization and tuning](../regularization-and-hyperparameter-tuning/README.md) |
| Trees and forests | [Decision trees](../decision-trees/README.md) |
| New features by projection | [Dimensionality reduction](../dimensionality-reduction/README.md) |

## Key intuition

| Term | Meaning |
|---|---|
| raw column | a value as it was recorded |
| engineered feature | a column computed from raw columns, such as a ratio |
| transformer | an object with `fit` and `transform` that changes features |
| scaling | shifting and stretching a column; the shape of its histogram stays |
| power transform | a curved change, such as a logarithm, that alters the shape |

A linear model adds up columns, so it cannot divide one by another on its own. All data on this page is invented. Run the code blocks in order in one Python session. $n$ is the number of examples, $p$ the number of features and $\hat y$ a prediction.

### 1. One good feature can beat a bigger model

Drying means evaporating water. The water in a load is wet weight minus dry weight, and a stronger dryer removes it faster. So the time should be roughly a constant times $`(\text{wet} - \text{dry}) / \text{power}`$. A load with 30 kg wet, 20 kg dry and an 18 kW dryer holds 10 kg of water, or $10/18 = 0.56$ kg per kW.

The generator below also lets towels (a `towel_share` from 0 to 1) and the hour of the day change the time a little. You would not see such a rule with real data.

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


def make_loads(n, seed):
    rng = np.random.default_rng(seed)
    hours = np.sort(rng.integers(0, 24 * 84, n))          # within 12 weeks
    started = pd.Timestamp("2026-03-02") + pd.to_timedelta(hours, unit="h")
    power = rng.choice([12, 18, 24, 36], n)
    dry = rng.uniform(10, 30, n).round(1)
    wet = (dry * rng.uniform(1.35, 1.9, n)).round(1)
    towels = rng.uniform(0, 1, n).round(2)
    room = rng.uniform(14, 30, n).round(1)
    night = 3 * np.cos(2 * np.pi * (started.hour.to_numpy() - 3) / 24)
    minutes = 5 + 55 * (wet - dry) / power * (1 + 0.2 * towels) + night + rng.normal(0, 2, n)
    return pd.DataFrame(dict(started=started, power_kw=power, dry_kg=dry, wet_kg=wet,
                             towel_share=towels, room_c=room, minutes=minutes.round(1)))


def add_water_per_kw(frame):
    return frame.assign(water_per_kw=(frame["wet_kg"] - frame["dry_kg"]) / frame["power_kw"])


train = add_water_per_kw(make_loads(80, seed=3))
val = add_water_per_kw(make_loads(500, seed=103))
raw = ["power_kw", "dry_kg", "wet_kg", "towel_share"]
degree3 = make_pipeline(StandardScaler(), PolynomialFeatures(3, include_bias=False), LinearRegression())

for name, model, cols in [("linear, raw columns", LinearRegression(), raw),
        ("degree 3, raw columns", degree3, raw),
        ("linear, water per kW", LinearRegression(), ["water_per_kw"])]:
    model.fit(train[cols], train["minutes"])
    error = root_mean_squared_error(val["minutes"], model.predict(val[cols]))
    print(f"{name:26s} validation RMSE {error:5.2f} min")
```

```text
linear, raw columns        validation RMSE  8.93 min
degree 3, raw columns      validation RMSE  4.40 min
linear, water per kW       validation RMSE  3.72 min
```

A straight line with one engineered column beats both models on raw columns. The degree-3 polynomial comes closest, but it has 34 terms to learn from 80 loads and only approximates a division.

![Two scatter plots of drying minutes. Against wet weight the points form a wide cloud. Against water per kilowatt they lie close to a rising straight line.](assets/one-good-feature.png)

*The same loads, plotted against a recorded column and an engineered one.*

**Check yourself:** (1) Compute the feature for 45 kg wet, 27 kg dry and 36 kW. (2) Why can a linear model not learn this ratio from the raw columns?

<details><summary>Answers</summary>

(1) $(45 - 27)/36 = 0.5$ kg per kW. (2) Its prediction is a weighted sum of the columns. No choice of weights divides by `power_kw`.

</details>

### 2. Ratios, counts and only the past

Good ideas come from asking what someone who knows the job would compute before guessing: a **difference** (wet minus dry weight), a **ratio or rate** (water per kW, spend per visit), an **elapsed time** (days since the last delivery), a **count per group** (deliveries from this hotel so far) or an **aggregate per group** (the hotel's usual weight). For a ratio, decide what a zero denominator gives. Since 1 of 2 and 500 of 1000 are the same ratio with very different certainty, the count is often worth keeping as a second feature.

Counts and aggregates carry a time trap. When you predict a delivery, later deliveries do not exist yet, and neither does the value you are predicting. In pandas, sort by time, then use `shift(1)` to push every value one row down **before** `rolling`, all inside `groupby`.

```python
log = pd.DataFrame({
    "day": pd.to_datetime(["2026-03-02", "2026-03-05", "2026-03-09", "2026-03-16",
                           "2026-03-03", "2026-03-10", "2026-03-12"]),
    "hotel": ["Alder", "Alder", "Alder", "Alder", "Birch", "Birch", "Birch"],
    "kg": [40, 50, 60, 90, 10, 14, 12]}).sort_values(["hotel", "day"])

by_hotel = log.groupby("hotel")
log["before"] = by_hotel.cumcount()                       # earlier deliveries
log["days_since"] = by_hotel["day"].diff().dt.days
log["all_rows"] = by_hotel["kg"].transform("mean").round(1)                                 # WRONG
log["no_shift"] = by_hotel["kg"].transform(lambda s: s.rolling(2, min_periods=1).mean())    # WRONG
log["past"] = by_hotel["kg"].transform(lambda s: s.shift(1).rolling(2, min_periods=1).mean())
print(log.to_string(index=False))
```

```text
       day hotel  kg  before  days_since  all_rows  no_shift  past
2026-03-02 Alder  40       0         NaN      60.0      40.0   NaN
2026-03-05 Alder  50       1         3.0      60.0      45.0  40.0
2026-03-09 Alder  60       2         4.0      60.0      55.0  45.0
2026-03-16 Alder  90       3         7.0      60.0      75.0  55.0
2026-03-03 Birch  10       0         NaN      12.0      10.0   NaN
2026-03-10 Birch  14       1         7.0      12.0      12.0  10.0
2026-03-12 Birch  12       2         2.0      12.0      13.0  12.0
```

Read the row of 16 March. `past` is $(50 + 60)/2 = 55$, known before the van arrives. `no_shift` is $(60 + 90)/2 = 75$ and contains the answer, which is [leakage](../knn-and-model-evaluation/README.md#6-data-leakage). The first delivery of each hotel has no past, so it gets `NaN`: a real state that you have to [fill or flag](../data-cleaning/README.md#6-filling-the-gaps). `shift` moves by rows, so if one hotel can deliver twice in a day and you predict in the morning, aggregate per day first.

**Check yourself:** (1) What is `past` for the Birch delivery of 12 March? (2) Why is `transform("mean")` wrong even if you exclude the current row from it?

<details><summary>Answers</summary>

(1) $(10 + 14)/2 = 12$. (2) It would still include later deliveries, which you do not have at prediction time.

</details>

### 3. Dates, times and cycles

A timestamp is one number that keeps growing, and models can do little with it directly. The `.dt` accessor takes it apart: `.dt.dayofweek` (Monday is 0), `.dt.hour`, `.dt.month`. Subtracting a fixed date gives **elapsed time**, such as days since opening, which captures slow drift.

Weekday and hour repeat in cycles, and as plain numbers they mislead: hour 23 and hour 1 look 22 apart. Put the hours on a circle instead, using the angle $2\pi h / 24$:

```math
h_{\sin} = \sin\frac{2\pi h}{24}, \qquad h_{\cos} = \cos\frac{2\pi h}{24}.
```

Hour 23 becomes about $(-0.26, 0.97)$ and hour 1 about $(0.26, 0.97)$, a distance of 0.52. Hour 11 is $(0.26, -0.97)$, a distance of 2.00 from hour 23. You need both columns, since the sine alone gives hours 1 and 11 the same value.

![Left: hours on a straight axis, with hour 23 and hour 1 at opposite ends. Right: the 24 hours on a circle, where 23 and 1 are close neighbours and 11 is far away.](assets/hour-circle.png)

*On the circle, hour 23 sits next to hour 1.*

```python
def add_hour(frame):
    angle = 2 * np.pi * frame["started"].dt.hour / 24
    return frame.assign(hour=frame["started"].dt.hour,
                        hour_sin=np.sin(angle), hour_cos=np.cos(angle))


train, val = add_hour(train), add_hour(val)
for extra in [[], ["hour"], ["hour_sin", "hour_cos"]]:
    cols = ["water_per_kw"] + extra
    model = LinearRegression().fit(train[cols], train["minutes"])
    error = root_mean_squared_error(val["minutes"], model.predict(val[cols]))
    print(f"{str(extra):25s} validation RMSE {error:.2f} min")
```

```text
[]                        validation RMSE 3.72 min
['hour']                  validation RMSE 3.56 min
['hour_sin', 'hour_cos']  validation RMSE 3.20 min
```

One sine and cosine pair gives a linear model one smooth peak and one trough per day. For two rush hours, add a second pair with $4\pi h/24$.

**Check yourself:** (1) Which period would you use for the month of the year? (2) Which two columns does hour 6 give?

<details><summary>Answers</summary>

(1) 12: the angle is $2\pi m / 12$. (2) Sine 1 and cosine 0.

</details>

### 4. Binning and what it loses

**Binning** replaces a number by the interval it falls in, such as "0 to 10 hours". With one column per bin, a linear model learns a separate level for each, so it can follow a curve. `KBinsDiscretizer` cuts into bins of equal width (`strategy="uniform"`), of about equal counts (`"quantile"`) or around cluster centres (`"kmeans"`). Below is an invented curve: extra drying minutes against hours since the lint filter was cleaned.

```python
from sklearn.preprocessing import KBinsDiscretizer, SplineTransformer


def make_filter(n, seed):
    rng = np.random.default_rng(seed)
    since = rng.uniform(0, 40, n)
    return since.reshape(-1, 1), 10 * (1 - np.exp(-since / 8)) + rng.normal(0, 1, n)


x_f, y_f = make_filter(60, seed=1)
x_new, y_new = make_filter(500, seed=2)

cut = KBinsDiscretizer(4, encode="onehot-dense", strategy="uniform")
fits = {"straight line": LinearRegression(),
        "4 bins": make_pipeline(cut, LinearRegression()),
        "spline": make_pipeline(SplineTransformer(n_knots=5, degree=3), LinearRegression())}
for name, model in fits.items():
    model.fit(x_f, y_f)
    print(f"{name:14s} RMSE on new data {root_mean_squared_error(y_new, model.predict(x_new)):.2f}")
print("4 bins at 10.5 h and 10.8 h:", fits["4 bins"].predict([[10.5], [10.8]]).round(2))
```

```text
straight line  RMSE on new data 1.66
4 bins         RMSE on new data 1.58
spline         RMSE on new data 1.09
4 bins at 10.5 h and 10.8 h: [4.43 8.34]
```

Four bins do a little better than the line, but inside a bin every value looks the same, and the prediction jumps at an edge (here near 10.6 h) although nothing happens to the filter at that moment. Narrower bins follow the curve more closely but leave fewer examples in each, so each level gets noisier. A **spline** joins pieces of low-degree polynomials so that the curve has no jumps; `SplineTransformer` builds the columns for it. Prefer a spline or a transform unless the thresholds are real, as with a price that changes above 20 kg.

**Check yourself:** (1) With 4 bins, what differs in the prediction for 11 h and 19 h? (2) Where must bin edges be learned when you cross-validate?

<details><summary>Answers</summary>

(1) Nothing: both fall in the bin from 10.63 to 20.17. (2) On the training folds only, which a pipeline does for you.

</details>

### 5. Does a feature help, and which ones to keep?

An [interaction](../linear-regression/README.md#8-categories-and-interactions) is a product of two features, and [`PolynomialFeatures`](../linear-regression/README.md#9-polynomial-features-overfitting-and-extrapolation) builds all of them up to a degree. A targeted product often does more: `towel_load`, the towel share times water per kW, lets towels cost more on a big job. A number times a 0/1 category column likewise gives each group its own slope.

Does it help? Training error cannot tell you, since it [never rises](../linear-regression/README.md#4-how-good-is-it-rmse-and-r-squared) when a least-squares model gets another column. Use [cross-validation](../knn-and-model-evaluation/README.md#5-cross-validation) and give both candidates the **same folds**. This **paired** comparison shows whether a gain appears everywhere or in one lucky fold. For contrast, try the room temperature, which the generator never uses.

```python
from sklearn.model_selection import KFold, cross_val_score


def add_towel_load(frame):
    return frame.assign(towel_load=frame["towel_share"] * frame["water_per_kw"])


train, val = add_towel_load(train), add_towel_load(val)
folds = KFold(n_splits=10, shuffle=True, random_state=0)


def fold_rmse(model, X, y):
    return -cross_val_score(model, X, y, cv=folds, scoring="neg_root_mean_squared_error")


base = ["water_per_kw", "hour_sin", "hour_cos"]
before = fold_rmse(LinearRegression(), train[base], train["minutes"])
for extra in ["towel_load", "room_c"]:
    after = fold_rmse(LinearRegression(), train[base + [extra]], train["minutes"])
    gain = before - after                              # positive means the column helped
    print(f"{extra:11s} RMSE {before.mean():.2f} -> {after.mean():.2f}, "
          f"better in {(gain > 0).sum()} of 10 folds")
```

```text
towel_load  RMSE 3.31 -> 1.91, better in 10 of 10 folds
room_c      RMSE 3.31 -> 3.40, better in 4 of 10 folds
```

`towel_load` helps in every fold. The room temperature makes the average slightly worse, as you would expect from a column with no information. Fold scores share training data, so treat the count as evidence and not as a [hypothesis test](../knn-and-model-evaluation/README.md#5-cross-validation). If you try 50 candidates this way, some will look good by luck.

**Feature selection** turns the question around and drops columns from a long list. `VarianceThreshold` looks at a column without the target and drops those that barely vary, so its verdict depends on units. `SelectKBest` scores one column at a time against the target and misses features that only help together. `SelectFromModel` and `RFE` use the weights or importances of a fitted model and inherit its blind spots.

Selection learns from the data, so it belongs [inside the pipeline](../knn-and-model-evaluation/README.md#6-data-leakage). Add four columns of noise and a constant, then let two selectors keep four columns. The model-based one compares weights, which only makes sense after scaling.

```python
from sklearn.feature_selection import SelectFromModel, SelectKBest, VarianceThreshold, f_regression

noise = np.random.default_rng(1).normal(size=(len(train), 4))
big = train.assign(hall=1.0, **{f"noise{j}": noise[:, j] for j in range(4)})
cols = ["water_per_kw", "towel_load", "hour_sin", "hour_cos", "room_c", "wet_kg",
        "noise0", "noise1", "noise2", "noise3", "hall"]

for name, selector in [
        ("univariate", SelectKBest(f_regression, k=4)),
        ("model-based", SelectFromModel(LinearRegression(), max_features=4, threshold=-np.inf))]:
    pipe = make_pipeline(VarianceThreshold(), StandardScaler(), selector, LinearRegression())
    error = fold_rmse(pipe, big[cols], big["minutes"]).mean()
    pipe.fit(big[cols], big["minutes"])
    print(f"{name:11s} RMSE {error:.2f}", list(pipe[:-1].get_feature_names_out()))
```

```text
univariate  RMSE 2.72 ['water_per_kw', 'towel_load', 'hour_cos', 'wet_kg']
model-based RMSE 1.91 ['water_per_kw', 'towel_load', 'hour_sin', 'hour_cos']
```

The univariate test keeps the raw wet weight in place of `hour_sin`: wet weight goes with water, and the daily cycle is weak on its own. In the extreme case, a feature that matters only in a product with another scores like noise. `permutation_importance` works differently: fit any model, shuffle one column of held-out data at a time and see how much the score drops.

**Check yourself:** (1) Why use the same folds for both candidates? (2) Two identical columns both matter. What can permutation importance show?

<details><summary>Answers</summary>

(1) Some folds are harder than others, and pairing removes that difference. (2) Each may look less important than the information is, since the model still reads the other copy.

</details>

### 6. Scaling: three ways, and who needs it

Scaling replaces each value $x$ by (value minus a centre) divided by a width. The three usual choices:

```math
\text{min-max: } \frac{x - \min}{\max - \min}, \qquad \text{standard: } \frac{x - \mu}{s}, \qquad \text{robust: } \frac{x - \text{median}}{\text{IQR}}.
```

$\mu$ is the mean, $s$ the standard deviation, and the **IQR** (interquartile range) is the distance between the 25th and 75th [percentiles](../../math/probability-and-statistics/random-variables/README.md#6-quantiles-and-the-median). Take five batch weights with one very large one: $10, 12, 14, 16, 48$.

- Min-max: min 10, range 38, so 12 becomes $2/38 = 0.053$ and 48 becomes 1.
- Standard: $\mu = 20$. The squared deviations add to 1000, so $s = \sqrt{1000/5} = 14.14$ and 48 becomes $28/14.14 = 1.98$.
- Robust: median 14, IQR $16 - 12 = 4$, so 12 becomes $-0.5$ and 48 becomes $8.5$.

```python
from scipy.stats import skew
from sklearn.preprocessing import MinMaxScaler, RobustScaler

kg = np.array([10, 12, 14, 16, 48], float).reshape(-1, 1)
new = np.array([[8.0], [60.0]])                    # lighter and heavier than any in training
for scaler in [MinMaxScaler(), StandardScaler(), RobustScaler()]:
    z = scaler.fit_transform(kg).ravel()
    print(f"{type(scaler).__name__:14s} {z.round(2)}  skew {skew(z):.2f}  new {scaler.transform(new).ravel().round(2)}")
```

```text
MinMaxScaler   [0.   0.05 0.11 0.16 1.  ]  skew 1.43  new [-0.05  1.32]
StandardScaler [-0.71 -0.57 -0.42 -0.28  1.98]  skew 1.43  new [-0.85  2.83]
RobustScaler   [-1.  -0.5  0.   0.5  8.5]  skew 1.43  new [-1.5 11.5]
```

The outlier squeezes the four ordinary values into a narrow band under min-max (0 to 0.16) and, less badly, under standard scaling. Robust scaling keeps them spread out, since median and IQR barely notice the 48. The outlier is still there, at 8.5. The **skew**, a measure of lopsidedness, is identical for all three: none of them changes the shape. They also learn their numbers in `fit` from training data only, so a later value can land outside the training range, here below 0 and above 1 for min-max. `MinMaxScaler(clip=True)` cuts such values off, which hides how unusual they were.

Distance-based models (KNN, clustering, support vector machines) care about scale, because large-numbered features [dominate the distance](../knn-and-model-evaluation/README.md#2-distance-and-scaling). So do models trained by gradient descent, where uneven scales make [narrow valleys](../../math/calculus-and-optimization/gradient-descent-and-its-variants/README.md#3-valleys-the-condition-number-and-feature-scaling), and penalized ones, since a [penalty](../regularization-and-hyperparameter-tuning/README.md#3-standardize-before-you-penalize) on weights depends on units. Ordinary least squares predictions do not change, as the weights absorb any shift and stretch. Decision trees do not care either: a split "is $x$ below a threshold?" keeps the same order. To check it, record water in grams next to power in kW and a share between 0 and 1.

```python
from sklearn.linear_model import Ridge, SGDRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor


def in_grams(frame):
    return pd.DataFrame({"water_g": 1000 * (frame["wet_kg"] - frame["dry_kg"]),
                         "power_kw": frame["power_kw"], "towel_share": frame["towel_share"]})


A, B = in_grams(train), in_grams(val)
for model in [LinearRegression(), DecisionTreeRegressor(max_depth=4, random_state=0),
              KNeighborsRegressor(5), Ridge(alpha=10), SGDRegressor(random_state=0)]:
    errors = []
    for candidate in [model, make_pipeline(StandardScaler(), model)]:
        candidate.fit(A, train["minutes"])
        errors.append(root_mean_squared_error(val["minutes"], candidate.predict(B)))
    raw_text = f"{errors[0]:.2f}" if errors[0] < 1000 else "over 1000"
    print(f"{type(model).__name__:22s} raw {raw_text:>9s}   scaled {errors[1]:5.2f}")
```

```text
LinearRegression       raw      8.93   scaled  8.93
DecisionTreeRegressor  raw      8.31   scaled  8.31
KNeighborsRegressor    raw     17.87   scaled  8.86
Ridge                  raw      8.50   scaled  9.06
SGDRegressor           raw over 1000   scaled  8.94
```

The first two rows do not move. The neighbour model on raw columns sees only grams. Stochastic gradient descent on raw grams diverges to a useless model. Ridge gives two different models: `towel_share` has small numbers and so needs a large weight, which the penalty shrinks much harder than the small weight on grams. Here the raw version even scores a little better, but a choice of units should not decide that, so scale first and then tune the penalty. (`alpha` is scikit-learn's name for the penalty strength, often written $\lambda$.)

**Check yourself:** (1) Min-max the value 29 with the five weights above. (2) Does scaling change the predictions of ordinary least squares?

<details><summary>Answers</summary>

(1) $(29 - 10)/38 = 0.5$. (2) No. The weights change with the units and the predictions stay the same.

</details>

### 7. Transforms that change the shape

Weights of orders, incomes and waiting times are often **right-skewed**: many small values and a long tail of large ones. A curved transform can pull the tail in. `np.log` needs positive values, `np.log1p` computes $\ln(1 + x)$ and accepts zero, and `np.sqrt` is milder. By hand, $\log_{10}$ turns $1, 10, 100, 1000$ into $0, 1, 2, 3$: equal ratios become equal steps.

The **Box-Cox** family includes the logarithm and, up to a shift and a stretch, the square root. It has one number $\lambda$ (unrelated to the penalty above) and accepts positive $x$ only. The result is $\ln x$ when $\lambda = 0$, and otherwise

```math
x^{(\lambda)} = \frac{x^{\lambda} - 1}{\lambda}.
```

**Yeo-Johnson** extends the idea to zero and negative values: for $x \ge 0$ it is Box-Cox of $x + 1$, and for negative $x$ a mirrored form. `PowerTransformer` picks $\lambda$ for each column by [maximum likelihood](../../math/probability-and-statistics/estimation-and-mle/README.md): the value under which the transformed data look most Gaussian. It standardizes the result by default.

```python
from sklearn.preprocessing import PowerTransformer

orders = np.random.default_rng(5).lognormal(3, 0.9, 1000).reshape(-1, 1)   # kg per order
versions = {"raw": orders, "sqrt": np.sqrt(orders), "log1p": np.log1p(orders),
            "box-cox": PowerTransformer(method="box-cox").fit_transform(orders),
            "yeo-johnson": PowerTransformer().fit_transform(orders)}
for name, values in versions.items():
    print(f"{name:12s} skew {round(float(skew(values.ravel())), 2) + 0.0:6.2f}")
print("fitted Box-Cox lambda:", PowerTransformer(method="box-cox").fit(orders).lambdas_.round(3))
```

```text
raw          skew   3.72
sqrt         skew   1.43
log1p        skew   0.14
box-cox      skew   0.00
yeo-johnson  skew   0.00
fitted Box-Cox lambda: [0.008]
```

The data were drawn from a log-normal distribution, so the fitted $\lambda$ is near 0, the logarithm. `QuantileTransformer` goes further: it keeps only the ranking and maps it onto a uniform or Gaussian shape, so the gaps between values are lost.

![Eight histograms of one skewed column. Top row: raw, min-max, standard and robust scaled, all the same lopsided shape on different axes. Bottom row: square root, log1p, Yeo-Johnson and quantile transforms, increasingly symmetric.](assets/scale-and-shape.png)

*Top: scaling relabels the axis. Bottom: power transforms move the points relative to each other (two extreme points of the quantile version lie outside its axis).*

The reason to transform is a better fit, since linear regression does not require Gaussian features. It helps when the effect is proportional, or when a few huge values steer the model.

The target can be transformed too. `TransformedTargetRegressor` fits on $`\text{func}(y)`$ and applies `inverse_func` to predictions, so you still get the original units. Below, pressing time grows with the square root of weight, and the noise is proportional (about 20% either way).

```python
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import FunctionTransformer

rng = np.random.default_rng(6)
kg_press = rng.lognormal(3, 0.9, 1000).reshape(-1, 1)
press_min = 4 * kg_press.ravel() ** 0.5 * np.exp(rng.normal(0, 0.2, 1000))
log_log = TransformedTargetRegressor(
    make_pipeline(FunctionTransformer(np.log), LinearRegression()),
    func=np.log, inverse_func=np.exp)
for name, model in [("straight line", LinearRegression()), ("logs of both", log_log)]:
    model.fit(kg_press[:700], press_min[:700])
    print(f"{name:14s} RMSE {root_mean_squared_error(press_min[700:], model.predict(kg_press[700:])):.2f} min")
print("slope in log space:", log_log.regressor_[-1].coef_.round(3))
```

```text
straight line  RMSE 5.39 min
logs of both   RMSE 4.49 min
slope in log space: [0.508]
```

The slope recovers the power 0.5. As in [linear regression](../linear-regression/README.md#7-residual-plots-a-log-target-and-the-assumptions), undoing a log gives a typical (median) value, a little below the mean.

**Check yourself:** (1) A column holds zeros. Which of `log`, `log1p`, Box-Cox and Yeo-Johnson can you use? (2) Where is the $\lambda$ of a `PowerTransformer` learned?

<details><summary>Answers</summary>

(1) `log1p` and Yeo-Johnson. (2) In `fit`, from the training data, so keep it in the pipeline.

</details>

### 8. Your own transformer

To use an engineered feature safely, make it a pipeline step. `FunctionTransformer` wraps a function that needs nothing learned, as the mini-project does. When the step must **learn** something from training data, such as each hotel's usual weight, write a class. `TransformerMixin` adds `fit_transform`, and `get_feature_names_out` names the new columns.

```python
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class RelativeToGroup(TransformerMixin, BaseEstimator):
    def __init__(self, group="hotel", value="kg"):
        self.group = group
        self.value = value

    def fit(self, X, y=None):
        self.usual_ = X.groupby(self.group)[self.value].median()
        self.overall_ = X[self.value].median()
        return self

    def transform(self, X):
        check_is_fitted(self)
        usual = X[self.group].map(self.usual_).fillna(self.overall_)
        return (X[self.value] / usual).to_numpy().reshape(-1, 1)

    def get_feature_names_out(self, input_features=None):
        return np.array([f"{self.value}_vs_usual"], dtype=object)


step = RelativeToGroup().fit(log)
later = pd.DataFrame({"hotel": ["Alder", "Birch", "Cedar"], "kg": [66, 24, 55]})
print(step.get_feature_names_out(), step.transform(later).ravel().round(2))
```

```text
['kg_vs_usual'] [1.2  2.   1.38]
```

The medians are 55 for Alder and 12 for Birch. Cedar was never seen, so it is compared with the overall median, 40. This step learns from whatever rows you fit it on. That is right when they are all in the past of the rows you predict, and wrong for time-ordered data split at random (use `TimeSeriesSplit`).

`Normalizer` is something else: it works on **rows**, rescaling each example to length 1, so $(3, 4)$ becomes $(0.6, 0.8)$. It suits data where only the proportions within a row matter, such as word counts.

**Check yourself:** (1) Why does `transform` not recompute the medians from `X`? (2) What would `Normalizer` do to a row of kg, kW and degrees?

<details><summary>Answers</summary>

(1) At prediction time `X` may be a single new row, and test data must not shape the features. (2) Mix unrelated units into one length, which has no meaning.

</details>

## Mini-project: the dryer timer

In the final version, one function builds the features, a pipeline carries it to the model, and cross-validation on the training loads estimates the error. A fresh set of loads is used once, at the end.

```python
def build(frame):
    angle = 2 * np.pi * frame["started"].dt.hour / 24
    water_per_kw = (frame["wet_kg"] - frame["dry_kg"]) / frame["power_kw"]
    return pd.DataFrame({"water_per_kw": water_per_kw,
                         "towel_load": frame["towel_share"] * water_per_kw,
                         "hour_sin": np.sin(angle), "hour_cos": np.cos(angle)})


loads = make_loads(80, seed=3)
columns = ["water_per_kw", "towel_load", "hour_sin", "hour_cos"]
timer = make_pipeline(FunctionTransformer(build, feature_names_out=lambda step, inputs: columns),
                      LinearRegression())
print(f"cross-validation RMSE {fold_rmse(timer, loads, loads['minutes']).mean():.2f} min")

timer.fit(loads, loads["minutes"])
test = make_loads(500, seed=203)
print(f"test RMSE {root_mean_squared_error(test['minutes'], timer.predict(test)):.2f} min")
print(dict(zip(timer[:-1].get_feature_names_out().tolist(), timer[-1].coef_.round(2).tolist())))
```

```text
cross-validation RMSE 1.91 min
test RMSE 1.93 min
{'water_per_kw': 54.41, 'towel_load': 11.42, 'hour_sin': 2.47, 'hour_cos': 2.41}
```

The test error is close to the 2 minutes of noise in the generator, so little is left to find. The weights read like the physics: about 54 minutes for each kg of water per kW, about 11 more of those if the load is all towels, and a daily swing shared between the sine and cosine columns. No scaler is needed, because ordinary least squares does not care; add one before you switch to KNN or ridge.

## Common mistakes

- **Using the future.** A group average over all rows, or `rolling` without `shift`, leaks the answer.
- **Fitting a scaler, bin edges or selector before splitting,** or fitting again on new data. Keep them in the pipeline, which only calls `transform` later.
- **Expecting scaling to fix skew.** It does not change shape.
- **Adding hundreds of features and keeping what scores well.** Some will score well by chance.

## Why this matters for AI/ML

For data in rows and columns, a feature that encodes knowledge of the problem often does more than a change of algorithm, gets by with less data, and gives weights you can explain to the person who runs the dryers.

Deep networks learn many features by themselves from images and text ([why](../../deep-learning/neural-network-basics/README.md)). They are trained by gradient descent, so scaled inputs still matter, and a related idea appears inside the network as [normalization layers](../../deep-learning/regularization/README.md).

## Summary

Start from the question an expert would ask, and compute differences, ratios, rates and past aggregates that answer it. Turn times into elapsed time and sine and cosine pairs. Compare candidate features on the same cross-validation folds. Scaling moves and stretches a column and matters for distance-based, gradient-trained and penalized models; power transforms change its shape. Every step that learns from data goes in the pipeline. [Data Visualization](../data-visualization/README.md) comes next, and its plots are how you spot which of these a column needs.

## Further reading

Free books and documentation pages are listed in [resources.md](resources.md).

## Practice

- [Notebook](notebook.ipynb): the same ideas on invented ticket sales of a small theatre.

  | Lesson section | Notebook section |
  |---|---|
  | 1 to 3. Ratios, the past, dates | 1. One good feature, 2. Only the past, 3. Dates and cycles |
  | 4 and 5. Bins, checking, selection | 4. Bins and splines, 5. Does it help, 6. Selection |
  | 6 to 8. Scaling, transforms, pipelines | 7. Scaling, 8. Which models, 9. Changing shape, 10. One pipeline |

- [Exercises](exercises/problems.md) (with [solutions](exercises/solutions.md)): ten problems, easy to harder.
- [Assignment](assignment.md): predict how long electric delivery vans take to charge, and pass a checker on new sessions.

---

[← Previous: Data Cleaning](../data-cleaning/README.md) | [Next: Data Visualization →](../data-visualization/README.md)
