# Exercises: Feature Engineering and Scaling

Ten problems, easy to harder. Do the first four on paper. For the rest you need NumPy, pandas, scikit-learn and SciPy. All the data is invented. Worked answers are in [solutions.md](solutions.md); give each problem a real attempt before you open them. Back to the [topic](../README.md).

## Warm up

**1. Three scalers by hand.** A column holds $2, 4, 6, 8, 30$. Give the min-max, standard and robust scaled values. Then scale a new value of $40$ with each, using the numbers learned from these five.

**2. Months on a circle.** Encode month $m$ with the angle $2\pi m / 12$. Compute the two columns for January, July and December, then the straight-line distance from January to December and from January to July.

**3. Only the past.** A repair shop records the bills of one customer, in date order: $40, 60, 20, 100, 80$. For each visit write down (a) the number of earlier visits, (b) the mean of all earlier bills, (c) the mean of the last two earlier bills. What goes in the first row?

**4. Useful, or unavailable?** You want to predict, when an order is placed, how many minutes a restaurant will take to deliver it. Which of these features can you use, and what is wrong with the others?

1. distance to the address divided by the usual speed of the courier assigned at order time;
2. number of orders still waiting in the kitchen;
3. average delivery time for this street over the whole year of data;
4. minutes the courier spent parked at the address;
5. the hour of the order as sine and cosine.

## Core

**5. Change the units.** You record a distance feature in metres instead of kilometres. Say what happens to the predictions of each model, fitted again after the change: (a) ordinary least squares, (b) 5 nearest neighbours with two features, (c) a decision tree, (d) ridge regression with the same `alpha`. Then check (a) to (d) with code on data you generate.

**6. Find the leak.** This function is meant to give each visit the customer's average over the two previous visits. It has two faults. Find them, fix them, and show that on pure noise your feature has a correlation near zero with the current bill.

```python
import pandas as pd


def previous_average(visits):                      # columns: customer, day, bill
    return visits.groupby("customer")["bill"].transform(
        lambda s: s.rolling(2, min_periods=1).mean())
```

**7. Choose a transform.** A column of daily returned items is skewed and contains zeros:

```python
import numpy as np

returns = np.random.default_rng(8).negative_binomial(1, 0.08, 1000).astype(float)
```

Report the skew of the raw column, its square root, `np.log1p` and a Yeo-Johnson transform. What happens with Box-Cox, and why?

**8. A cycle transformer.** Write `Cycle(period)`, a transformer that turns one column of hours, weekdays or months into its sine and cosine, with `get_feature_names_out`. Test it in a pipeline with linear regression on the data below, and compare with using the raw month.

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(9)
month = rng.integers(1, 13, 400)
heating = 50 + 30 * np.cos(2 * np.pi * (month - 1) / 12) + rng.normal(0, 4, 400)
data = pd.DataFrame({"month": month, "heating": heating})
```

## Harder

**9. The feature selection cannot see.** Generate `width` and `height` uniformly between 1 and 10, five noise columns, and a target $`y = 2 \cdot \text{width} \cdot \text{height} + \text{noise}`$ with noise of standard deviation 5 (seed 10, 300 rows). Compare cross-validated RMSE of linear regression on (a) all seven columns, (b) the two best columns by `f_regression`, inside a pipeline, (c) the single column `width * height`. Explain the three numbers.

**10. Bins, spline or nothing?** Draw 200 values of $x$ uniformly from 0 to 10 with $y = (x - 5)^2 + \text{noise}$ (standard deviation 3, seed 11). On the same 10 folds, compare a straight line, 5 equal-width bins, a spline with 5 knots and degree-2 polynomial features. Report the mean RMSE of each and in how many folds each beats the bins. Which would you choose, and what would change your mind?
