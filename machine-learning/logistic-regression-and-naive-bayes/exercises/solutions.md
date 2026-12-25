# Solutions: Logistic Regression and Naive Bayes

Worked answers to the [problems](problems.md). Back to the [topic](../README.md). Code under one heading runs on its own, and other correct solutions exist.

## 1. From score to probability

| $h$ | $z$ | $p = 1/(1 + e^{-z})$ | odds $e^z$ |
|---|---|---|---|
| 3 | -1.6 | 0.168 | 0.20 |
| 5 | 0 | 0.5 | 1 |
| 7 | 1.6 | 0.832 | 4.95 |

So $p = 0.5$ at 5 hours. Each extra hour multiplies the odds by $e^{0.8} = 2.23$. From 5 to 6 hours the probability goes from 0.500 to 0.690, a gain of 0.19. From 9 to 10 hours it goes from 0.961 to 0.982, a gain of 0.02. The odds ratio stays the same everywhere, while the change in probability depends on where you start.

## 2. Log loss by hand

The losses are $-\ln 0.9 = 0.105$, $-\ln 0.8 = 0.223$, $-\ln 0.4 = 0.916$ and $-\ln 0.2 = 1.609$, with average $0.713$. The constant model scores $\ln 2 = 0.693$, which is better, although both have accuracy 0.5 (the constant model flags everything). The fourth example hurts most: the model gave only 0.2 to what happened, and that loss is larger than the other three added together.

## 3. A boundary

1. $3x_1 - 4x_2 + 5 = 0$.
2. $z = 9 - 4 + 5 = 10$. The length of $w$ is $\sqrt{9 + 16} = 5$, so the signed distance is $10/5 = 2$. It is on the positive side.
3. The threshold 0.9 means $z = \ln 9 = 2.197$, so $3x_1 - 4x_2 + 5 = 2.197$. The distance between the parallel lines is $2.197/5 = 0.44$.

## 4. Odds ratios

1. A reminder multiplies the odds of a missed visit by $e^{-0.9} = 0.41$. Each extra day of waiting multiplies them by $e^{0.05} = 1.05$. Both with the other feature held fixed.
2. The odds without a reminder are $0.2/0.8 = 0.25$. With one they are $0.25 \times 0.407 = 0.102$, a probability of $0.102/1.102 = 0.092$.
3. Booking earlier means a longer wait, so the odds are multiplied by $e^{0.5} = 1.65$.

None of this shows that sending reminders causes the difference. Patients who get reminders may differ in other ways.

## 5. One gradient step

At the start every probability is 0.5, so the errors $p - y$ are $0.5, -0.5, -0.5, -0.5$.

```math
\frac{\partial J}{\partial w} = \frac14\big[(0.5)(-1) + (-0.5)(-1) + (-0.5)(1) + (-0.5)(1)\big] = -0.25, \qquad \frac{\partial J}{\partial b} = \frac14(-1) = -0.25.
```

With rate 4, $w = 1$ and $b = 1$. The scores are $0$ at $x = -1$ and $2$ at $x = 1$, so the probabilities are $0.5$ and $0.881$. The loss falls from $\ln 2 = 0.693$ to $(0.693 + 0.693 + 0.127 + 0.127)/4 = 0.410$.

At $x = -1$ the two labels differ, so the best probability there is 0.5, which means $b - w = 0$. At $x = 1$ both labels are 1, so the probability wants to reach 1, which needs $b + w \to \infty$. Both weights grow without limit although the data is not separable everywhere. A penalty stops this.

## 6. Softmax

1. $e^1 = 2.718$, $e^3 = 20.086$, $e^{-1} = 0.368$, with sum $23.172$. The probabilities are $0.117, 0.867, 0.016$.
2. $-\ln 0.117 = 2.14$.
3. Adding 10 changes nothing. Doubling gives $0.018, 0.982, 0.0003$: larger gaps between scores mean more confident probabilities.

## 7. Naive Bayes and TF-IDF by hand

The vocabulary has 11 words: two, rye, loaves, please, loaf, saturday, cakes, cake, was, stale, burnt. The order class has 10 words and the complaint class 7. With smoothing the denominators are $21$ and $18$.

| | order | complaint |
|---|---|---|
| prior | 3/5 | 2/5 |
| "rye" | 3/21 | 1/18 |
| "loaf" | 2/21 | 2/18 |
| "was" | 1/21 | 3/18 |
| "stale" | 1/21 | 2/18 |
| product | 0.0000185 | 0.0000457 |

So $P(\text{complaint}) = 4.57/(1.85 + 4.57) = 0.712$. Without smoothing, "was" never occurs among orders and "rye" never occurs among complaints. Both products are 0, and the probability is $0/0$: undefined.

For the TF-IDF part, $n = 4$, "red" occurs in 2 documents and "balloon" in 1:

```math
\text{idf(red)} = \ln\tfrac53 + 1 = 1.511, \qquad \text{idf(balloon)} = \ln\tfrac52 + 1 = 1.916.
```

The counts times idf are $3.022$ for red and $1.916$ for balloon. The length is $\sqrt{3.022^2 + 1.916^2} = 3.578$, so the row has about $0.844$ for red, $0.536$ for balloon and 0 elsewhere.

Check both with code:

```python
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

texts = ["two rye loaves please", "rye loaf saturday", "two cakes saturday",
         "cake was stale", "loaf was burnt saturday"]
labels = ["order"] * 3 + ["complaint"] * 2
vec = CountVectorizer()
nb = MultinomialNB().fit(vec.fit_transform(texts), labels)
print(nb.classes_, nb.predict_proba(vec.transform(["rye loaf was stale"])).round(3))

tfidf = TfidfVectorizer()
docs = tfidf.fit_transform(["red kite", "red red balloon", "blue kite", "green kite"])
print(tfidf.get_feature_names_out(), docs[1].toarray().round(3))
```

```text
['complaint' 'order'] [[0.712 0.288]]
['balloon' 'blue' 'green' 'kite' 'red'] [[0.536 0.    0.    0.    0.844]]
```

## 8. Write a penalized fit

The penalty $\lVert w \rVert^2/(2Cn)$ adds $w/(Cn)$ to the gradient of the weights and nothing to the gradient of the intercept.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression


def fit(X, y, C, rate=0.5, steps=5000):
    n = len(y)
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(steps):
        error = 1 / (1 + np.exp(-(X @ w + b))) - y
        w -= rate * (X.T @ error + w / C) / n
        b -= rate * error.mean()
    return w, b


rng = np.random.default_rng(2)
X = rng.normal(size=(200, 3))
y = (rng.random(200) < 1 / (1 + np.exp(-(X @ [1.5, -1.0, 0.0] + 0.5)))).astype(int)

for C in [0.1, 10]:
    w, b = fit(X, y, C)
    model = LogisticRegression(C=C, tol=1e-8, max_iter=1000).fit(X, y)
    print(f"C={C:>4}  ours    {w.round(3)} {b:.3f}")
    print(f"        sklearn {model.coef_[0].round(3)} {model.intercept_[0]:.3f}")
```

```text
C= 0.1  ours    [ 1.103 -0.88   0.036] 0.420
        sklearn [ 1.103 -0.88   0.036] 0.420
C=  10  ours    [ 1.947 -1.511  0.059] 0.551
        sklearn [ 1.947 -1.511  0.059] 0.551
```

The weights with `C=0.1` are much smaller. A very small `C` makes this loop unstable, because the penalty step `rate * w / (C * n)` overshoots; lower the rate then.

## 9. The same clue several times

1. By Bayes' theorem with equal priors, $0.7/(0.7 + 0.3) = 0.7$.
2. Naive Bayes treats four copies as four independent clues. Each multiplies the odds by $7/3$, so the odds become $(7/3)^4 = 29.6$ and the probability $0.967$. Logistic regression fits the frequencies directly, so it should stay near 0.7 and split the weight among the copies.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import BernoulliNB

rng = np.random.default_rng(0)
y = rng.integers(0, 2, 20_000)
x = (rng.random(20_000) < np.where(y == 1, 0.7, 0.3)).astype(int)

for copies in [1, 4]:
    X = np.column_stack([x] * copies)
    one = np.ones((1, copies))
    nb = BernoulliNB().fit(X, y)
    lr = LogisticRegression().fit(X, y)
    print(f"{copies} copies: NB {nb.predict_proba(one)[0, 1]:.3f}   "
          f"logistic {lr.predict_proba(one)[0, 1]:.3f}   weights {lr.coef_[0].round(2)}")
```

```text
1 copies: NB 0.710   logistic 0.710   weights [1.76]
4 copies: NB 0.973   logistic 0.710   weights [0.44 0.44 0.44 0.44]
```

## 10. Where to put the threshold

1. Flagging costs $c_{FP}$ when the case is negative, so on average $`(1 - p)\,c_{FP}`$. Not flagging costs $c_{FN}$ when it is positive, on average $`p\,c_{FN}`$. Flag when $`(1 - p)\,c_{FP} < p\,c_{FN}`$, which rearranges to $p > c_{FP}/(c_{FP} + c_{FN})$.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import BernoulliNB


def make(n, seed):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.2).astype(int)
    words = rng.random((n, 8)) < np.where(y[:, None] == 1, 0.45, 0.2)
    X = np.hstack([words] + [words[:, :3]] * 6).astype(int)
    return X, y


X_train, y_train = make(3000, 0)
X_val, y_val = make(3000, 1)
X_test, y_test = make(10000, 2)


def cost(y, p, t):
    flag = p >= t
    return int(np.sum(flag & (y == 0)) + 4 * np.sum(~flag & (y == 1)))


for name, model in [("Naive Bayes", BernoulliNB()), ("logistic", LogisticRegression(max_iter=1000))]:
    model.fit(X_train, y_train)
    p_val, p_test = model.predict_proba(X_val)[:, 1], model.predict_proba(X_test)[:, 1]
    best = min(np.linspace(0.01, 0.99, 99), key=lambda t: cost(y_val, p_val, t))
    print(f"{name:11s} at 0.5: {cost(y_test, p_test, 0.5)}   at 0.2: {cost(y_test, p_test, 0.2)}"
          f"   at {best:.2f} (from validation): {cost(y_test, p_test, best)}")
```

```text
Naive Bayes at 0.5: 4196   at 0.2: 4218   at 0.35 (from validation): 4067
logistic    at 0.5: 4377   at 0.2: 3363   at 0.17 (from validation): 3363
```

3. The formula assumes correct probabilities. Logistic regression is close to that here, so 0.2 works about as well as a threshold tuned on data. Naive Bayes counts three words seven times each, so its probabilities are pushed toward 0 and 1 and 0.2 no longer means "20%". Tuning the threshold on validation data recovers part of the loss, but its ranking of cases is also worse, so it stays more expensive.

## 11. Words in order

```python
from sklearn.feature_extraction.text import CountVectorizer

pair = ["the cabin not the pitch please", "the pitch not the cabin please"]
for ngrams in [(1, 1), (1, 2)]:
    vec = CountVectorizer(ngram_range=ngrams)
    rows = vec.fit_transform(pair).toarray()
    differ = vec.get_feature_names_out()[rows[0] != rows[1]]
    print(ngrams, "identical:", bool((rows[0] == rows[1]).all()), list(map(str, differ)))
```

```text
(1, 1) identical: True []
(1, 2) identical: False ['cabin not', 'cabin please', 'pitch not', 'pitch please']
```

The pairs "not the" and "the pitch" occur in both messages. What differs is which word comes before "not" and which comes before "please". The price of pairs is a much larger vocabulary, with most pairs seen only once or twice, so it needs more data or a stronger penalty. Try it by cross-validation and keep it if it helps.
