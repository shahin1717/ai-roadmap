# Solutions: What Is Machine Learning

Worked answers to the [problems](problems.md). Back to the [topic](../README.md). Problems about judgement have more than one good answer.

## 1. Rule or learning?

1. Write it. The tax rule is exact.
2. Learn it. No one can list the pixel patterns of a disease, but labelled photos can be collected.
3. Write it. Sorting is fully specified.
4. Learn it, once you have past deliveries. A formula from distance and speed limit is a sensible first version and a baseline.
5. Write it. It is a stated policy.

## 2. Name the parts

$n = 4$ and $p = 3$. The features are distance, parcels and raining, and the target is minutes taken. $x_2 = (9, 25, 1)$ and $y_2 = 31$. The target is a number, so this is regression.

$a$ is a parameter, because the data choose it. The list of candidates (2, 3, 4) is a choice made before training, so it is a hyperparameter. The decision to use only distance is another choice made before training, of the kind you would compare on validation data. The trip number is neither a feature nor a target: it is only a name for the row.

With the average absolute error as the cost, $a = 4$ wins. Its predictions 16, 36, 8 and 24 are off by 2, 5, 1 and 2, for a cost of 2.5, against 2.75 for $a = 3$ and 8 for $a = 2$.

## 3. Which kind of learning?

| Case | Kind | The answer |
|---|---|---|
| 1 | supervised (classification) | the recorded "repaid" mark |
| 2 | unsupervised | none |
| 3 | self-supervised | the hidden word itself |
| 4 | reinforcement | a reward for each route |
| 5 | supervised (classification) | the doctor's diagnosis |
| 6 | unsupervised (often called anomaly detection) | none |

## 4. Regression or classification?

1. Regression.
2. Classification. Postcodes are names, even when they are written with digits.
3. Either. Five classes ignore that 4 stars is closer to 5 than to 1. Regression uses the order but assumes equal steps between stars. There are also methods made for ordered categories.
4. Classification. A model can output a probability of failure, which is still a classification task.

## 5. A threshold by hand

| $t$ | 2.5 | 4 | 5.5 | 6.5 | 8 |
|---|---|---|---|---|---|
| Mistakes | 3 | 2 | 1 | 2 | 1 |

Thresholds 5.5 and 8 tie, each with a training cost of $1/6$. The training data cannot separate them. At 5.5 the mistake is opening at length 7; at 8 it is not opening at length 6. To choose, ask which of those two mistakes is worse for the shop, or collect more data. Code that takes the first minimum would pick 5.5 silently.

## 6. Two losses, two winners

| Prediction | Squared errors | Average | Absolute errors | Average |
|---|---|---|---|---|
| 6 | 4, 1, 0, 1, 484 | 98.0 | 2, 1, 0, 1, 22 | 5.2 |
| 10 | 36, 25, 16, 9, 324 | 82.0 | 6, 5, 4, 3, 18 | 7.2 |

Squared error prefers 10, the mean. Absolute error prefers 6, the median. Squaring makes the single 28-hour repair count so much that the prediction moves towards it. The loss you choose decides what "best" means.

## 7. A score that sounds good

The baseline "every bulb is good" is right $`1970/2000 = 98.5\%`$ of the time, which beats the model on accuracy. The model might still be useful if it finds faulty bulbs, so ask how many of the 30 it catches, how many good bulbs it rejects, on what data it was tested, and what each error costs.

## 8. Unequal mistakes

Missing a dry tray is now worse, so the rule should water more readily: the threshold goes up.

```python
import numpy as np

def make_trays(n, seed):
    rng = np.random.default_rng(seed)
    moisture = rng.uniform(8, 50, n).round(1)
    temperature = rng.uniform(16, 32, n).round(1)
    limit = 24 + 0.6 * (temperature - 24)
    y = (moisture + rng.normal(0, 3, n) < limit).astype(int)
    return np.column_stack([moisture, temperature]), y

X, y = make_trays(900, seed=5)
moisture, needed = X[:300, 0], y[:300]

def errors(t):
    missed = int(np.sum((moisture >= t) & (needed == 1)))
    extra = int(np.sum((moisture < t) & (needed == 0)))
    return missed, extra

def cost(t, miss_weight):
    missed, extra = errors(t)
    return (miss_weight * missed + extra) / len(needed)

values = np.unique(moisture)
candidates = (values[:-1] + values[1:]) / 2
for miss_weight in [1, 5]:
    best = float(min(candidates, key=lambda t: cost(t, miss_weight)))
    missed, extra = errors(best)
    print(f"weight {miss_weight}: t = {best:.2f}, missed {missed}, extra {extra}")
```

```text
weight 1: t = 23.35, missed 13, extra 7
weight 5: t = 27.70, missed 0, extra 33
```

The new rule misses no training tray and waters 33 for nothing, up from 7. Its share of mistakes is higher, yet it is the better rule for these costs. On new trays it may still miss some.

## 9. Learning pure noise

```python
import numpy as np

rng = np.random.default_rng(0)
X = rng.random((500, 2))
y = rng.integers(0, 2, 500)
memory = {tuple(row): label for row, label in zip(X[:250].tolist(), y[:250].tolist())}

def predict(rows):
    return np.array([memory.get(tuple(row), 0) for row in rows.tolist()])

print(np.mean(predict(X[:250]) == y[:250]))
print(np.mean(predict(X[250:]) == y[250:]))
```

```text
1.0
0.44
```

The training score is perfect although there is nothing to know. On new examples the model answers 0 every time, so 0.44 is only the share of zeros among those 250 labels.

## 10. Frame a problem

One good answer:

- **Decision:** whom to remind, two days before the due date.
- **Example:** one loan.
- **Target:** returned after the due date, yes or no.
- **Features at prediction time:** length of the loan, number of books the member has out, the member's late returns before this loan.
- **Not allowed:** the return date, and the fine charged. Both exist only afterwards.
- **Costs:** a needless reminder is a small annoyance; a missed late return delays the next reader.
- **Baseline:** predict "on time" for every loan, or "late" if the member's previous loan was late.

Sending every borrower a reminder needs no model and may be the best first step, since a message costs little. A model would be worth it if reminders were expensive or limited.

Check your own answer: could each feature be read from the system two days before the due date? Does your target come from something the library records? Did you say what happens after a prediction?

## 11. Find the flaws

- **Proxy target.** "Was hired" records past choices, including any unfair ones, and says nothing direct about who would do the job well. A better target measures performance in the role, though that is also imperfect and needs care.
- **Biased sample.** How someone performs is only known for people who were hired. Under the current target, the data reflect who applied and who was chosen. Review the data for groups that are missing or treated differently, and compare error rates between groups.
- **Feedback loop.** Low-scored applicants are never interviewed, so they cannot be hired, and next year's records confirm the score. Interview a random sample regardless of score, and have people review rejections.

A further question is whether this decision should be automated at all.
