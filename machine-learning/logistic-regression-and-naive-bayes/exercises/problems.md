# Exercises: Logistic Regression and Naive Bayes

Eleven problems, easy to harder. Do the first seven on paper with a calculator. For the rest you need NumPy and scikit-learn. All the data is invented. Worked answers are in [solutions.md](solutions.md); give each problem a real attempt before you open them. Back to the [topic](../README.md).

## Warm up

**1. From score to probability.** A driving school models the chance that a learner passes the practical test from the number of hours $h$ of extra practice:

```math
z = -4 + 0.8\,h, \qquad p = \sigma(z).
```

1. Compute $p$ and the odds for $h = 3$, $5$ and $7$.
2. At how many hours is $p = 0.5$?
3. By what factor do the odds change with each extra hour? By how much does the probability change between 5 and 6 hours, and between 9 and 10?

**2. Log loss by hand.** Four examples have labels $1, 0, 1, 0$. A model gives them the probabilities $0.9, 0.2, 0.4, 0.8$ of being 1.

1. Compute the loss of each example and the average.
2. Compare with a model that says 0.5 every time. Which is better by log loss, and what is the accuracy of each at threshold 0.5? Count a probability of exactly 0.5 as class 1.
3. Which example hurts the first model most, and why?

**3. A boundary.** A model has weights $w = (3, -4)$ and intercept $b = 5$.

1. Write the equation of the boundary at threshold 0.5.
2. Find the score and the signed distance to the boundary for the point $(3, 1)$. On which side is it?
3. Write the boundary for threshold 0.9. How far is it from the one at 0.5?

**4. Odds ratios.** A dentist's model of missed appointments has a weight of $-0.9$ for "reminder sent" (0 or 1) and $0.05$ for "days between booking and visit".

1. State both odds ratios in words.
2. A patient has probability 0.2 of missing the visit without a reminder. What is it with one?
3. What does booking 10 days earlier do to the odds?

**5. One gradient step.** One feature takes the values $-1, -1, 1, 1$ and the labels are $0, 1, 1, 1$. Start at $w = 0$, $b = 0$.

1. Compute the gradient of the average log loss and take one step with learning rate 4.
2. Compute the average log loss before and after.
3. If you keep going, what should the probability at $x = -1$ approach? And at $x = 1$? What does that mean for $w$ and $b$?

**6. Softmax.** Three classes get the scores $(1, 3, -1)$.

1. Compute the probabilities.
2. What is the loss if the true class is the first one?
3. What happens to the probabilities if you add 10 to every score? If you double every score?

**7. Naive Bayes and TF-IDF by hand.** A bakery has these messages.

| class | messages |
|---|---|
| order (3) | "two rye loaves please", "rye loaf saturday", "two cakes saturday" |
| complaint (2) | "cake was stale", "loaf was burnt saturday" |

1. Using counts and Laplace smoothing with $\alpha = 1$, find the probability that "rye loaf was stale" is a complaint.
2. What would the answer be without smoothing?
3. Separately: for the four documents "red kite", "red red balloon", "blue kite" and "green kite", compute the TF-IDF row of "red red balloon" the way scikit-learn does by default.

## Core

**8. Write a penalized fit.** Write `fit(X, y, C, rate=0.5, steps=5000)` that runs gradient descent on the penalized cost in [section 4](../README.md#4-separable-data-and-regularization). It should agree with `LogisticRegression(C=C)` to about three decimals. Test it on this data for `C=0.1` and `C=10`:

```python
import numpy as np

rng = np.random.default_rng(2)
X = rng.normal(size=(200, 3))
y = (rng.random(200) < 1 / (1 + np.exp(-(X @ [1.5, -1.0, 0.0] + 0.5)))).astype(int)
```

**9. The same clue several times.** There is one yes/no feature. Among positives it is "yes" with probability 0.7, among negatives with probability 0.3, and the two classes are equally common.

1. What is the true $P(\text{positive} \mid \text{yes})$?
2. You copy the column three times, so there are four identical columns. What will Naive Bayes report, in theory, and what should logistic regression do? Predict before running anything.
3. Check with 20,000 simulated examples, `BernoulliNB` and `LogisticRegression`.

## Harder

**10. Where to put the threshold.**

1. A false alarm costs $c_{FP}$ and a miss costs $c_{FN}$. A model gives a correct probability $p$. Show that flagging is cheaper on average when $p > c_{FP}/(c_{FP} + c_{FN})$.
2. With $c_{FP} = 1$ and $c_{FN} = 4$, run the data below. For Naive Bayes and for logistic regression, compute the test cost at threshold 0.5, at the formula's threshold, and at the threshold that is cheapest on the validation set.
3. Explain the difference between the two models.

```python
import numpy as np


def make(n, seed):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.2).astype(int)
    words = rng.random((n, 8)) < np.where(y[:, None] == 1, 0.45, 0.2)
    X = np.hstack([words] + [words[:, :3]] * 6).astype(int)      # three words repeat
    return X, y


X_train, y_train = make(3000, 0)
X_val, y_val = make(3000, 1)
X_test, y_test = make(10000, 2)
```

**11. Words in order.** These two messages contain the same words: "the cabin not the pitch please" and "the pitch not the cabin please".

1. Show that `CountVectorizer()` gives them identical rows.
2. Find a setting of the vectorizer that tells them apart, and list the features that differ.
3. Why not always use it?
