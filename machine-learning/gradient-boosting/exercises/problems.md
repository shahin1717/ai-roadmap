# Exercises: Gradient Boosting

Ten problems, easy to harder. Do the first five on paper with a calculator. For the rest you need NumPy and scikit-learn. All the data is invented. Worked answers are in [solutions.md](solutions.md); give each problem a real attempt before you open them. Back to the [topic](../README.md).

## By hand

**1. One round.** Four repairs have $x = 1, 2, 3, 4$ damaged parts and took $y = 20, 30, 50, 80$ minutes. Start at the mean, fit a stump to the residuals (try all three split points and keep the one with the smallest squared error) and add half of its answer. Give the new predictions, the new residuals and the mean squared error before and after.

**2. Small steps.** A leaf holds a single row with residual 40. Every round, a tree can isolate that row, and the learning rate is $0.1$. What is the residual after 1, 2 and $m$ rounds? After how many rounds is it below 1? What happens with a learning rate of 1?

**3. AdaBoost weights.** Ten rows start with weight $0.1$ each. The first stump is wrong on 3 of them.

1. Compute $\varepsilon$, $\alpha = \tfrac12 \ln\frac{1-\varepsilon}{\varepsilon}$ and the new weights of a wrong row and of a right row.
2. The second stump is wrong on exactly one of those 3 rows and on one of the other 7. What are its $\varepsilon$ and $\alpha$?

**4. Pseudo-residuals.**

1. The targets are $3, 4, 5, 30$. For squared error and for absolute error, give the start $F_0$ and the pseudo-residuals. Which loss lets the value 30 dominate the next tree?
2. The labels are $1, 0, 0, 0, 1$. For log loss, give $F_0$, the probability $p$ and the pseudo-residuals.
3. In part 2, a leaf contains rows 1 and 5. Compute its Newton value $v$ and the new probability of those rows with learning rate $0.1$.

**5. Gain.** Five rows, sorted by a feature, have targets $-4, -2, 1, 5, 5$. The current prediction is 0 for all, the loss is $\tfrac12 (y - F)^2$ and $\lambda = 1$.

1. Write down $g_i$ and $h_i$.
2. Compare the split after the second row with the split after the third row, with $\gamma = 0$.
3. Give the leaf values of the better split.
4. From which value of $\gamma$ upward is no split made between these two?

## With code

Save this as `grooming.py`. A dog grooming salon records each dog's weight, coat type (1 to 3), number of earlier visits and the minutes the appointment took. A few minutes values were typed wrongly.

```python
import numpy as np


def make_grooms(n, seed):
    rng = np.random.default_rng(seed)
    weight = rng.uniform(3, 45, n).round(1)
    coat = rng.integers(1, 4, n)
    visits = rng.integers(0, 13, n)
    minutes = (20 + 1.2 * weight + 12 * coat + 15 * ((coat == 3) & (weight > 20))
               - 1.5 * np.minimum(visits, 6) + rng.normal(0, 6, n))
    typo = rng.random(n) < 0.04
    minutes = np.where(typo, minutes + rng.uniform(60, 240, n), minutes)
    return np.column_stack([weight, coat, visits]), minutes.round()


X, y = make_grooms(600, 0)              # past appointments
X_new, y_new = make_grooms(2000, 1)     # later ones, for judging
```

**6. Absolute error from scratch.** Write boosting for absolute error around `DecisionTreeRegressor` with 100 trees, depth 3 and learning rate 0.1: start at the median, fit each tree to `np.sign(y - F)`, and give each leaf the median of `y - F`. Compare the mean absolute error on the new appointments with `GradientBoostingRegressor(loss="absolute_error")` and with the default squared-error model. Do your predictions match the library exactly? Why, or why not?

**7. Rate against rounds.** With `GradientBoostingRegressor(loss="absolute_error", max_depth=2, n_estimators=1500, random_state=0)`, try learning rates 1.0, 0.1 and 0.01. For each, use `staged_predict` to find the number of trees with the lowest mean absolute error on the new appointments. What would you choose? (In real work, use a validation set for this and keep the test set for the end.)

**8. Grouped rows.** A fitness app predicts how long a member's session will last. Each member appears eight times. Save this as `sessions.py`.

```python
import numpy as np


def make_sessions(members, seed, per_member=8):
    rng = np.random.default_rng(seed)
    age = rng.uniform(18, 70, members)
    height = rng.normal(172, 9, members)
    habit = rng.normal(0, 8, members)                  # each member's own level
    who = np.repeat(np.arange(members), per_member)
    effort = rng.uniform(1, 10, len(who))              # planned effort, 1 to 10
    minutes = 40 + 3 * effort - 0.15 * age[who] + habit[who] + rng.normal(0, 4, len(who))
    return np.column_stack([age[who], height[who], effort]), minutes, who


X, y, who = make_sessions(150, 0)
X_new, y_new, _ = make_sessions(500, 1)                # members never seen before
```

The app will be used for **new** members. Choose the number of trees (up to 800, learning rate 0.1, depth 3) once with a random 25% validation split and once with a split that keeps each member entirely on one side (`GroupShuffleSplit`). For each, report the number of trees, the validation RMSE, and the RMSE on the new members of a model trained on all 150 members with that many trees. Explain the difference.

**9. Stumps and interactions.** Make 1,000 rows with `x = rng.uniform(-1, 1, (1000, 2))` and `y = 10 * x[:, 0] * x[:, 1] + rng.normal(0, 0.5, 1000)` using `rng = np.random.default_rng(0)`. Fit boosting with depth 1, 2 and 3 (300 trees, learning rate 0.1) on the first 700 rows and report the RMSE on the rest. Why do stumps fail so completely?

**10. Honest probabilities.** An escape room wants the chance that a team fails to finish. Save this as `rooms.py`.

```python
import numpy as np


def make_teams(n, seed):
    rng = np.random.default_rng(seed)
    size = rng.integers(2, 7, n)
    played = rng.integers(0, 20, n)                    # rooms solved before
    hints = rng.integers(0, 6, n)                      # hints used in the first half
    logit = -3.2 + 1.3 * (size <= 2) + 0.45 * hints - 0.12 * np.minimum(played, 10)
    failed = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return np.column_stack([size, played, hints]), failed


X, y = make_teams(5000, 0)
X_new, y_new = make_teams(20_000, 1)
```

Fit `HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=4, early_stopping=True, max_iter=1000, random_state=0)` with and without `class_weight="balanced"`. Compare the mean predicted probability, the log loss and the area under the precision-recall curve (`average_precision_score`) on the new teams. Then correct the balanced model's probabilities with the [odds formula](../../imbalanced-data/README.md#8-repairing-the-probabilities) and compare again. What did the weights change, and what did they not?
