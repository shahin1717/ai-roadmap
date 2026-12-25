# Logistic Regression and Naive Bayes

**Course:** [Machine Learning](../README.md) · **Hands-on:** [notebook.ipynb](notebook.ipynb) · **Practice:** [exercises](exercises/problems.md), [assignment](assignment.md)

In October a beekeeper weighs each hive and counts the parasitic mites on a sample of bees. Some colonies will not live to see spring, and she has time to help only a few. A useful model tells her how likely each colony is to be lost. This topic builds two classic classifiers that output probabilities: logistic regression, which you train by gradient descent, and Naive Bayes, which you train by counting.

## Learning goals

By the end of this topic you can:

- turn a weighted sum into a probability with the sigmoid, and describe the decision boundary it creates;
- compute log loss and its gradient, and train logistic regression in NumPy and in scikit-learn;
- say what `C` does, read odds ratios and extend the model to several classes with softmax;
- classify text with Naive Bayes, by hand and in code, from word counts or TF-IDF;
- explain how generative and discriminative models differ, and check whether predicted probabilities can be trusted.

## Prerequisites

- [Linear Regression](../linear-regression/README.md): weights, intercept and [gradient descent](../linear-regression/README.md#3-fitting-with-gradient-descent).
- [KNN and Model Evaluation](../knn-and-model-evaluation/README.md): data splits, [precision and recall](../knn-and-model-evaluation/README.md#8-the-confusion-matrix-precision-and-recall), [thresholds](../knn-and-model-evaluation/README.md#9-thresholds-roc-and-precision-recall-curves).
- [Bayes' theorem](../../math/probability-and-statistics/bayesian-probability/README.md#1-turning-a-conditional-probability-around), the [Bernoulli distribution](../../math/probability-and-statistics/probability-distributions/README.md#2-bernoulli-categorical-and-binomial) and the [chain rule](../../math/calculus-and-optimization/derivatives-and-taylor-series/README.md#4-the-chain-rule).

## Outline

Logistic regression: [sigmoid](#1-from-a-straight-line-to-the-sigmoid), [boundary](#2-the-decision-boundary-and-the-weight-vector), [log loss and training](#3-log-loss-and-gradient-descent), [regularization](#4-separable-data-and-regularization), [odds ratios and thresholds](#5-odds-ratios-and-thresholds), [softmax](#6-more-than-two-classes-softmax). Naive Bayes: [counting words](#7-naive-bayes-classify-by-counting), [in code, with TF-IDF](#8-naive-bayes-in-code-logarithms-variants-and-tf-idf). Comparing them: [generative or discriminative, and calibration](#9-two-ways-to-model-and-whether-to-believe-them). Then a [mini-project](#mini-project-sorting-a-campsite-inbox).

> [!NOTE]
> **Concept ownership.** This topic teaches logistic regression, log loss, softmax, Naive Bayes, bag of words, TF-IDF and a first look at calibration. Bayes' theorem, maximum likelihood and gradient descent are recapped and linked (see the [ownership map](../../docs/design-notes.md)).

| Left for later | Where |
|---|---|
| Choosing `C` and other settings | [Regularization and Hyperparameter Tuning](../regularization-and-hyperparameter-tuning/README.md) |
| Scaling methods and building features | [Feature Engineering and Scaling](../feature-engineering-and-scaling/README.md) |
| Rare classes, class weights, resampling | [Imbalanced Data](../imbalanced-data/README.md) |
| Word vectors learned from text | [Text Representations](../../deep-learning/text-representations/README.md) |

## Key intuition

| Term | Meaning |
|---|---|
| decision boundary | the set of points where the predicted class changes |
| log loss | the penalty for giving the true label a low probability |
| bag of words | a text described only by how often each word occurs |
| calibrated | among cases given probability 0.7, about 70% turn out positive |

We write $n$ for the number of examples, $p$ for the number of features, $`y_i \in \{0, 1\}`$ for a label and $p_i$ (with an index) for the predicted probability that $y_i = 1$. The class with $y = 1$ is the **positive** class. All data on this page is invented. Run the code blocks in order in one session of Python 3.10 or newer with NumPy, scikit-learn and Matplotlib.

### 1. From a straight line to the sigmoid

Our target is 1 if a colony was lost and 0 if it survived. You could fit [linear regression](../linear-regression/README.md) to these zeros and ones and read the prediction as a probability.

```python
import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split


def make_hives(n=600, seed=7):
    rng = np.random.default_rng(seed)
    stores = rng.uniform(5, 30, n).round(1)          # kg of honey in October
    mites = rng.gamma(2.0, 1.6, n).round(1)          # mites per 100 bees
    z = 1.0 - 0.2 * stores + 0.6 * mites
    lost = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return np.column_stack([stores, mites]), lost


X, y = make_hives()
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=150, stratify=y, random_state=0)
line = LinearRegression().fit(X_train[:, [1]], y_train)      # mites only
print("share of colonies lost:", y.mean().round(3))
print("line at 0, 5, 10, 14 mites:", line.predict([[0], [5], [10], [14]]).round(2))
```

```text
share of colonies lost: 0.39
line at 0, 5, 10, 14 mites: [0.16 0.52 0.88 1.17]
```

A "probability" of 1.17 means nothing. The line also claims that each extra mite adds the same amount of risk everywhere, but going from 0.50 to 0.57 is possible while going from 0.95 to 1.02 is not. We want an S-shaped curve that flattens at both ends.

![Dots at 0 and 1 against mites per 100 bees. A straight line rises above 1 at high mite counts, while an S-shaped curve stays between 0 and 1.](assets/line-and-sigmoid.png)

*The line passes 1 and keeps going. The S curve levels off.*

To build that curve, start from the [odds](../../math/probability-and-statistics/bayesian-probability/README.md#3-odds-bayes-factors-and-repeated-updates) $p/(1-p)$. Their natural logarithm is the **log-odds**, or **logit**. A probability of 0.8 is odds of 4 and log-odds $\ln 4 = 1.39$, 0.2 gives log-odds $-1.39$, and 0.5 gives 0.

Probabilities are stuck between 0 and 1, but log-odds can be any number, so a weighted sum can model them without ever going out of range. That is **logistic regression**:

```math
\ln\frac{p}{1-p} = w \cdot x + b = z.
```

Raise $e$ to both sides, so $p/(1-p) = e^z$, and solve for $p$:

```math
p = \sigma(z) = \frac{1}{1 + e^{-z}}.
```

The function $\sigma$ is the **sigmoid**. It gives 0.5 at $z = 0$, approaches 1 for large $z$ and approaches 0 for very negative $z$. Despite the name, logistic regression is a classifier.

*By hand:* suppose $b = 1$, the weight for stores is $-0.2$ and the weight for mites is $0.6$. A hive with 20 kg of stores and 3 mites has $z = 1 - 0.2 \times 20 + 0.6 \times 3 = -1.2$. Then $p = 1/(1 + e^{1.2}) = 0.231$.

**Check yourself:** (1) What are the odds and the log-odds for $p = 0.75$? (2) What is $\sigma(z) + \sigma(-z)$?

<details><summary>Answers</summary>

(1) Odds 3, log-odds $\ln 3 \approx 1.10$. (2) Always 1. Flipping the sign of the score swaps the two classes.
</details>

### 2. The decision boundary and the weight vector

To predict a class, compare $p$ with a **threshold**, 0.5 by default. Since $\sigma(z) \ge 0.5$ exactly when $z \ge 0$, the two classes meet where

```math
w \cdot x + b = 0.
```

With two features this is a straight line, with three a plane, and in general a **hyperplane**. For the weights above it reads $1 - 0.2 s + 0.6 m = 0$ (stores $s$, mites $m$). With 20 kg of stores, the boundary is at 5 mites. Above that, "lost" is the more likely outcome.

The weight vector $w = (-0.2, 0.6)$ has a picture too:

- It is **perpendicular** to the boundary. Moving along the line means stepping in the direction $(3, 1)$, and the [dot product](../../math/linear-algebra/vectors-and-matrices/README.md#2-length-and-the-dot-product) $(-0.2)(3) + (0.6)(1)$ is 0, so $z$ does not change.
- It **points** toward higher probability of the positive class: less honey, more mites.
- Its **length** $\lVert w \rVert$ sets how sharp the transition is, because moving a distance $d$ straight away from the boundary changes $z$ by $`d\,\lVert w \rVert`$.

So $z/\lVert w \rVert$ is the signed distance from a point to the boundary. A different threshold $t$ moves the boundary to $z = \ln\frac{t}{1-t}$, a parallel line. A curved boundary needs added features such as [squares and products](../linear-regression/README.md#9-polynomial-features-overfitting-and-extrapolation).

![Hives plotted by honey stores and mite count, lost colonies mostly at the top left. A solid line separates the two groups roughly, two other lines run parallel to it, and an arrow points at right angles to them toward higher risk.](assets/decision-boundary.png)

*The fitted boundary, two other thresholds and the weight vector. Fitted from data, the weights differ a little from the hand-picked ones.*

**Check yourself:** (1) With these weights and 14 kg of stores, at what mite count is $p = 0.5$? (2) You double $w$ and $b$. What happens to the boundary and to the probabilities?

<details><summary>Answers</summary>

(1) $1 - 2.8 + 0.6 m = 0$ gives $m = 3$. (2) The boundary stays. The probabilities move toward 0 and 1.
</details>

### 3. Log loss and gradient descent

To learn the weights we need a loss. **Log loss** for one example is minus the logarithm of the probability the model gave to what happened:

```math
L(y, p) = -\big[\,y \ln p + (1 - y)\ln(1 - p)\,\big].
```

Only one of the two terms survives. The hive above had $p = 0.231$. If it was lost, the loss is $-\ln 0.231 = 1.466$. If it survived, the loss is $-\ln 0.769 = 0.263$. The **cost** $J$ is the average loss over the training set. Minimizing it is [maximum likelihood with a Bernoulli label](../../math/probability-and-statistics/estimation-and-mle/README.md#cross-entropy-is-a-negative-log-likelihood), which is why log loss is also called **cross-entropy**.

Why not reuse squared error, $(p - y)^2$? Take a lost colony ($y = 1$) with $z = -6$, so $p = 0.0025$: the model is nearly sure of the wrong answer. The derivative of squared error with respect to $z$ is $-0.005$ there, so gradient descent would crawl exactly where the model is worst. The derivative of log loss is $-0.998$. Squared error on a sigmoid is also not convex in the weights, while log loss is, so every minimum of log loss is a global one.

The gradient follows from the [chain rule](../../math/calculus-and-optimization/derivatives-and-taylor-series/README.md#4-the-chain-rule) in three short links: $`\partial L / \partial p = (p - y)/(p(1-p))`$, then $`\partial p / \partial z = p(1-p)`$, then $`\partial z / \partial w_j = x_j`$. Multiply them and $p(1-p)$ cancels, leaving $`(p - y)\,x_j`$. Averaged over all examples, with $\mathbf{p}$ the vector of predicted probabilities:

```math
\nabla_w J = \frac{1}{n} X^\top(\mathbf{p} - \mathbf{y}), \qquad \frac{\partial J}{\partial b} = \frac{1}{n}\sum_{i=1}^{n} (p_i - y_i).
```

This has the same form as for [linear regression](../linear-regression/README.md#3-fitting-with-gradient-descent): error times feature, averaged. Only the prediction changed (and the factor 2 from the square is gone). No formula solves for the best weights, so we use [gradient descent](../../math/calculus-and-optimization/gradient-descent-and-its-variants/README.md#1-gradient-descent-walk-downhill) or a related method.

```python
def sigmoid(z):
    return 1 / (1 + np.exp(-z))       # scipy.special.expit is the overflow-safe version


def fit_logistic(Z, y, rate=1.0, steps=2000):
    w, b = np.zeros(Z.shape[1]), 0.0
    for _ in range(steps):
        error = sigmoid(Z @ w + b) - y               # p minus y
        w -= rate * Z.T @ error / len(y)
        b -= rate * error.mean()
    return w, b


mean, std = X_train.mean(axis=0), X_train.std(axis=0)    # training data only
w_z, b_z = fit_logistic((X_train - mean) / std, y_train)
w_gd, b_gd = w_z / std, b_z - (w_z / std) @ mean         # back to kg and mites

model = LogisticRegression(C=np.inf, tol=1e-8, max_iter=10_000).fit(X_train, y_train)
print("gradient descent:", w_gd.round(3), b_gd.round(3))
print("scikit-learn:    ", model.coef_[0].round(3), model.intercept_[0].round(3))
print("test accuracy:   ", round(model.score(X_test, y_test), 3))
```

```text
gradient descent: [-0.198  0.457] 1.399
scikit-learn:     [-0.198  0.457] 1.399
test accuracy:    0.873
```

The two agree. `C=np.inf` switches the penalty off, which the next section explains. The default solver, `lbfgs`, is a faster relative of gradient descent. `predict_proba` returns one column per class, in the order of `classes_`, so `model.predict_proba(X)[:, 1]` is the probability of "lost".

**Check yourself:** (1) A lost colony gets $p = 0.9$. Which way does gradient descent move the weight of a positive feature? (2) What is the log loss of a model that says 0.5 for every example?

<details><summary>Answers</summary>

(1) The error $0.9 - 1$ is negative, so subtracting the gradient raises the weight a little. (2) $\ln 2 \approx 0.693$, a useful reference point.
</details>

### 4. Separable data and regularization

Sometimes a line splits the classes perfectly. Then the model can always lower the loss by making the weights larger, which pushes every probability closer to 0 or 1. No best weights exist.

```python
x_s = np.array([[1.0], [2.0], [3.0], [4.0]])
y_s = np.array([0, 0, 1, 1])
print([fit_logistic(x_s - 2.5, y_s, steps=k)[0][0].round(2).item() for k in [10, 1000, 100_000]])
for C in [0.01, 1, np.inf]:
    m = LogisticRegression(C=C, max_iter=10_000).fit(x_s, y_s)
    print(f"C={C:>6}: weight {m.coef_[0, 0]:5.2f}, p at x = 3 is {m.predict_proba([[3.0]])[0, 1]:.3f}")
```

```text
[2.12, 9.65, 18.87]
C=  0.01: weight  0.02, p at x = 3 is 0.502
C=     1: weight  0.96, p at x = 3 is 0.618
C=   inf: weight 18.81, p at x = 3 is 1.000
```

The first line is our own loop after 10, 1000 and 100,000 steps: without a penalty the weight is still climbing. **Regularization** fixes this by adding a penalty on large weights. scikit-learn's version is equivalent to minimizing

```math
J_{\text{pen}}(w, b) = \frac{1}{n}\sum_{i=1}^{n} L(y_i, p_i) + \frac{1}{2\,C\,n}\lVert w \rVert^2.
```

> [!IMPORTANT]
> `LogisticRegression()` regularizes **by default** with `C=1.0`, and `C` is the **inverse** of the strength: a small `C` means a strong penalty. The strength $\lambda$ of other topics is proportional to $1/C$. The intercept is not penalized with the default solver.

With `C=np.inf` the solver stops when its tolerance is met and returns whatever large weight it reached, without a warning. The penalty depends on the units of the features, so [scale them](../feature-engineering-and-scaling/README.md#6-scaling-three-ways-and-who-needs-it) before relying on it. Choose `C` by cross-validation ([grid search](../regularization-and-hyperparameter-tuning/README.md#9-grid-search-and-random-search)).

The way to ask for penalties has changed between scikit-learn versions. `C`, including `C=np.inf`, works without warnings in 1.6 and 1.9. The `penalty` argument is deprecated from 1.8. For an L1 penalty, 1.8 and later use `l1_ratio=1`, older versions use `penalty="l1"`, and both need `solver="liblinear"` or `"saga"`.

**Check yourself:** (1) Your model underfits and you want a weaker penalty. Raise or lower `C`? (2) Why are data often separable when there are many features and few rows?

<details><summary>Answers</summary>

(1) Raise it. (2) With enough dimensions, a hyperplane can split almost any labelling of a few points, even a meaningless one.
</details>

### 5. Odds ratios and thresholds

Raise feature $j$ by one unit, keep the others fixed, and the log-odds rise by $w_j$. So the **odds are multiplied** by $e^{w_j}$, the **odds ratio**.

```python
from sklearn.metrics import confusion_matrix

clf = LogisticRegression().fit(X_train, y_train)      # default C=1
print("weights (stores, mites):", clf.coef_[0].round(3), " odds ratios:", np.exp(clf.coef_[0]).round(3))
risk = clf.predict_proba(X_test)[:, 1]
for t in [0.5, 1 / 11]:
    tn, fp, fn, tp = confusion_matrix(y_test, risk >= t).ravel()
    print(f"threshold {t:.2f}: visits {tp + fp:3d}, missed losses {fn:2d}, cost {tp + fp + 10 * fn}")
```

```text
weights (stores, mites): [-0.197  0.455]  odds ratios: [0.821 1.577]
threshold 0.50: visits  59, missed losses  9, cost 149
threshold 0.09: visits 117, missed losses  1, cost 127
```

One more mite per 100 bees multiplies the odds of loss by about 1.6, and one more kilogram of honey by about 0.8. For 5 kg, multiply five times: $e^{5w}$. An odds ratio is not a ratio of probabilities. Multiplying odds of 1 (probability 0.50) by 1.6 gives a probability of 0.62, while odds of 19 (0.95) give 0.97. Like any [coefficient](../linear-regression/README.md#6-reading-the-coefficients), it describes this data and proves no cause.

**Choosing a threshold.** Suppose a visit costs 1 unit, a colony lost for lack of one costs 10, and a visit saves it. Visiting is worth it when $10p > 1 - p$, that is when $p > 1/11 \approx 0.09$. In the output, this lower threshold has a lower cost than 0.5, although it sends her to many more hives. The formula relies on trustworthy probabilities (section 9). Without costs to reason from, choose the threshold on [validation data](../knn-and-model-evaluation/README.md#9-thresholds-roc-and-precision-recall-curves).

**Check yourself:** (1) A weight is 0. What is the odds ratio? (2) Visits become twice as expensive. Which way does the threshold move?

<details><summary>Answers</summary>

(1) 1: the feature does not change the odds. (2) Up, to $2/12 \approx 0.17$.
</details>

### 6. More than two classes: softmax

With $K$ classes, give each class its own weights and score $z_k = w_k \cdot x + b_k$. **Softmax** turns the $K$ scores into probabilities that are positive and add to 1:

```math
p_k = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}.
```

For scores $(2, 1, 0)$ the powers of $e$ are $7.39, 2.72, 1$, which add to $11.11$. The probabilities are $0.665, 0.245, 0.090$. The loss is $-\ln$ of the probability of the true class, and its gradient for class $k$ again has the form $`(p_k - y_k)\,x`$, where $y_k$ is 1 for the true class and 0 otherwise.

Only differences between scores matter: adding 100 to all three gives the same result, because $e^{100}$ cancels. Code uses this by subtracting the largest score first, which avoids overflow.

With two classes, softmax is the sigmoid of the difference between the two scores. With three or more classes, `LogisticRegression` uses softmax automatically (with the default solver), and `coef_` has one row per class. Delete the `multi_class` argument if you find it in old code. The other approach, **one-versus-rest**, trains $K$ separate "this class or not" models and is available as `OneVsRestClassifier`.

**Check yourself:** (1) What does softmax give for three equal scores? (2) You add 5 to every score. What changes?

<details><summary>Answers</summary>

(1) $1/3$ each. (2) Nothing, since $e^5$ cancels from the top and the bottom.
</details>

### 7. Naive Bayes: classify by counting

Now the examples are short messages to a campsite. Does a new one ask to **book** or to **cancel**? [Bayes' theorem](../../math/probability-and-statistics/bayesian-probability/README.md#1-turning-a-conditional-probability-around) turns the question around:

```math
P(c \mid x) = \frac{P(c)\,P(x \mid c)}{P(x)}.
```

$P(x)$ is the same for every class $c$, so compare $`P(c)\,P(x \mid c)`$. The **prior** $P(c)$ is the share of training messages in the class. The **likelihood** $P(x \mid c)$ is harder: almost every whole message is new, so you cannot count it. The **naive** step assumes that words occur [independently](../../math/probability-and-statistics/probability-basics/README.md#7-independence) **given the class**, which makes the likelihood a product of one probability per word:

```math
P(x \mid c) \approx \prod_{\text{words } t \text{ in } x} P(t \mid c).
```

Word order is ignored, so each text is a **bag of words**. Here are five training messages:

| class | messages |
|---|---|
| book (3) | "book pitch saturday", "book two nights", "tent pitch saturday" |
| cancel (2) | "cancel saturday pitch", "cancel two nights" |

The 7 different words form the **vocabulary**. There are 9 words in the book messages and 6 in the cancel messages. Now classify "cancel my saturday pitch". The word "my" never occurred in training, so it is skipped.

The raw estimate of $P(\text{cancel} \mid \text{book})$ is $0/9$, and one zero wipes out the whole product. **Laplace smoothing** adds $\alpha = 1$ imaginary occurrence of every vocabulary word to each class ([zero counts](../../math/probability-and-statistics/estimation-and-mle/README.md#small-data-and-zero-counts)):

```math
P(t \mid c) = \frac{\text{count of } t \text{ in class } c + \alpha}{\text{number of words in class } c + \alpha \times \text{vocabulary size}}.
```

| | book | cancel |
|---|---|---|
| prior | 3/5 | 2/5 |
| "cancel" | (0+1)/16 | (2+1)/13 |
| "saturday" | (2+1)/16 | (1+1)/13 |
| "pitch" | (2+1)/16 | (1+1)/13 |
| prior times words | 0.00132 | 0.00218 |

Divide by the sum to get a probability: $0.00218/(0.00132 + 0.00218) = 0.624$. The message is more likely a cancellation.

**Check yourself:** (1) Compute $P(\text{tent} \mid \text{cancel})$ with smoothing. (2) Name two words that are clearly not independent among booking messages.

<details><summary>Answers</summary>

(1) $(0+1)/13 \approx 0.077$. (2) For example "two" and "nights": seeing one makes the other far more likely.
</details>

### 8. Naive Bayes in code: logarithms, variants and TF-IDF

A long message multiplies hundreds of small numbers, and the computer rounds the result to zero. Adding logarithms avoids this, and the largest sum still marks the winning class. `CountVectorizer` builds the bags of words: it lowercases, keeps words of two or more letters or digits, and returns a **sparse** matrix, which stores only the nonzero counts.

Some words appear in most messages and say little. **TF-IDF** (term frequency times inverse document frequency) gives rarer words more weight. A **document** here is one message. With $n$ training documents, of which $\text{df}(t)$ contain word $t$, scikit-learn's default is:

```math
\text{idf}(t) = \ln\frac{1 + n}{1 + \text{df}(t)} + 1.
```

Each count is multiplied by its idf, and then each row is divided by its Euclidean length, so long and short messages become comparable. Among our five messages, "pitch" and "saturday" are each in 3 and "tent" in 1. So $\text{idf}(\text{pitch}) = \ln(6/4) + 1 = 1.405$ and $\text{idf}(\text{tent}) = \ln(6/2) + 1 = 2.099$. The message "tent pitch saturday" becomes $(2.099, 1.405, 1.405)$, which has length 2.890, so the row is $(0.726, 0.486, 0.486)$.

```python
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import BernoulliNB, GaussianNB, MultinomialNB

print(np.prod(np.full(200, 0.01)), np.sum(np.log(np.full(200, 0.01))).round(1))
texts = ["book pitch saturday", "book two nights", "tent pitch saturday",
         "cancel saturday pitch", "cancel two nights"]
labels = ["book", "book", "book", "cancel", "cancel"]
vec = CountVectorizer()
counts = vec.fit_transform(texts)                       # learn the vocabulary, one row per message
new = vec.transform(["cancel my saturday pitch"])       # unknown words are dropped
nb = MultinomialNB(alpha=1.0).fit(counts, labels)
log_score = nb.class_log_prior_ + new @ nb.feature_log_prob_.T
print(nb.classes_, log_score.round(3), nb.predict_proba(new).round(3))
print("Bernoulli:", BernoulliNB().fit(counts, labels).predict_proba(new).round(3))
print("TF-IDF of message 3:", TfidfVectorizer().fit_transform(texts)[2].toarray().round(3))
gauss = GaussianNB().fit(X_train, y_train)              # numbers: the hives again
print("GaussianNB test accuracy:", round(gauss.score(X_test, y_test), 3))
```

```text
0.0 -921.0
['book' 'cancel'] [[-6.631 -6.126]] [[0.376 0.624]]
Bernoulli: [[0.261 0.739]]
TF-IDF of message 3: [[0.    0.    0.    0.486 0.486 0.726 0.   ]]
GaussianNB test accuracy: 0.827
```

The `MultinomialNB` probabilities match the hand calculation: softmax of the two log scores gives them. Here `alpha` is the smoothing amount, not the penalty strength of other models. Each log score is a constant plus a weighted sum of word counts, so for two classes the boundary is linear, with weights found by counting. The three variants differ in how they model a feature given the class:

| Model | Feature | What it estimates per class |
|---|---|---|
| `MultinomialNB` | counts | which share of all words each word takes |
| `BernoulliNB` | yes or no (it converts counts itself) | the chance that the word appears at all; an absent word counts as evidence too |
| `GaussianNB` | any number | a mean and variance for a [normal distribution](../../math/probability-and-statistics/probability-distributions/README.md#5-the-normal-distribution) |

A bag of words loses order, so "not the cabin, the pitch" and "not the pitch, the cabin" look identical. `ngram_range=(1, 2)` also counts pairs of neighbouring words, which recovers some order at the price of many more columns.

**Check yourself:** (1) A word occurs five times in one message. Which of `MultinomialNB` and `BernoulliNB` notices? (2) Why must the idf values come from the training set only?

<details><summary>Answers</summary>

(1) Only `MultinomialNB`. (2) Otherwise information about the test texts reaches the model, which is [leakage](../knn-and-model-evaluation/README.md#6-data-leakage). A pipeline handles this for you.
</details>

### 9. Two ways to model, and whether to believe them

Naive Bayes is **generative**: it models how each class produces features, $P(x \mid c)$ and $P(c)$, and then applies Bayes' theorem. Logistic regression is **discriminative**: it models $P(c \mid x)$ directly and says nothing about how $x$ arises.

The naive assumption lets each word be estimated separately, which needs little data. It also limits the model when the assumption is false. To see both effects, make 60 yes/no "word" features. In one version they are independent given the class. In the other, the first six travel as a phrase: each is copied several more times.

```python
def make_words(n, seed, copies=0):
    base = np.random.default_rng(0).normal(0, 0.6, 60)          # fixed word effects
    chance = sigmoid(np.log(0.25) + np.outer([-0.5, 0.5], base))   # one row per class
    rng = np.random.default_rng(seed)
    label = rng.integers(0, 2, n)
    W = (rng.random((n, 60)) < chance[label]).astype(int)
    return np.hstack([W] + [W[:, :6]] * copies), label


sizes = [10, 40, 160, 640, 2560]
for copies in [0, 4]:
    W_test, c_test = make_words(5000, 1000, copies)
    acc = np.zeros((2, len(sizes)))
    for j, n in enumerate(sizes):
        for seed in range(20):
            W, c = make_words(n, seed, copies)
            for k, m in enumerate([BernoulliNB(), LogisticRegression(max_iter=1000)]):
                acc[k, j] += m.fit(W, c).score(W_test, c_test) / 20
    print(f"copies={copies}, n = {sizes}")
    print("  naive Bayes", acc[0].round(3))
    print("  logistic   ", acc[1].round(3))
```

```text
copies=0, n = [10, 40, 160, 640, 2560]
  naive Bayes [0.587 0.669 0.744 0.784 0.795]
  logistic    [0.561 0.656 0.724 0.774 0.793]
copies=4, n = [10, 40, 160, 640, 2560]
  naive Bayes [0.559 0.613 0.695 0.747 0.766]
  logistic    [0.548 0.637 0.721 0.774 0.793]
```

![Two plots of test accuracy against training size. With independent words Naive Bayes is above logistic regression and the gap closes. With a repeated phrase logistic regression overtakes it early and stays ahead.](assets/learning-curves.png)

*Left: the assumption holds. Right: it is violated.*

With independent words, Naive Bayes is ahead on small samples and logistic regression catches up as data grows. With the repeated phrase, Naive Bayes counts each of those six clues five times, and more data does not repair that, while logistic regression can split the weight among the copies. This is one simulation. On other data either model may win at any size, so compare both.

Double counting also damages the probabilities. If one word multiplies the odds by 3, five copies of it multiply them by $3^5 = 243$. A model is **calibrated** when its probabilities match frequencies: of all cases given about 0.8, about 80% are positive. `calibration_curve` sorts predictions into bins and returns the observed share of positives and the mean prediction in each. Here the phrase is copied nine times.

```python
from sklearn.calibration import calibration_curve
from sklearn.metrics import accuracy_score, log_loss
for name, copies, m in [("NB, independent words", 0, BernoulliNB()), ("NB, repeated phrase", 9, BernoulliNB()),
                        ("logistic, repeated phrase", 9, LogisticRegression(max_iter=1000))]:
    W, c = make_words(2560, 0, copies)
    W_test, c_test = make_words(5000, 1000, copies)
    prob = m.fit(W, c).predict_proba(W_test)[:, 1]
    observed, predicted = calibration_curve(c_test, prob, n_bins=5)
    print(f"{name}: accuracy {accuracy_score(c_test, prob >= 0.5):.3f}, log loss {log_loss(c_test, prob):.3f}")
    print(f"  predicted {predicted.round(2)}\n  observed  {observed.round(2)}")
```

```text
NB, independent words: accuracy 0.797, log loss 0.439
  predicted [0.09 0.29 0.5  0.7  0.92]
  observed  [0.09 0.27 0.47 0.69 0.9 ]
NB, repeated phrase: accuracy 0.720, log loss 0.698
  predicted [0.06 0.29 0.5  0.71 0.94]
  observed  [0.2  0.38 0.52 0.63 0.77]
logistic, repeated phrase: accuracy 0.793, log loss 0.443
  predicted [0.09 0.3  0.5  0.71 0.92]
  observed  [0.09 0.29 0.45 0.7  0.9 ]
```

![Observed share of positives against mean predicted probability for the repeated phrase. Logistic regression stays close to the diagonal. Naive Bayes has a flatter curve that starts above the diagonal and ends below it.](assets/calibration.png)

*On the diagonal, a probability means what it says.*

With the phrase repeated, cases that Naive Bayes puts near 0.94 are positive only 77% of the time. A model can rank cases usefully and still give poor numbers, so if you need the numbers, check them on held-out data. `CalibratedClassifierCV` can learn a correction. Logistic regression is often reasonably calibrated because it minimizes log loss, but a wrong model form or a strong penalty can spoil that too.

**Check yourself:** (1) A model says 0.9 for 100 messages and 60 are positive. Is it over- or underconfident? (2) Which of the two kinds of model could generate a new fake example?

<details><summary>Answers</summary>

(1) Overconfident. (2) The generative one: pick a class from $P(c)$, then draw features from $P(x \mid c)$.
</details>

## Mini-project: sorting a campsite inbox

The reception wants messages sorted into **booking**, **change** (including cancelling) and **problem**, with unclear ones left to a person. The messages are generated from templates. Some core sentences fit any class, extra sentences borrow words from other classes, and words go missing as in hurried typing.

```python
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline

CORE = {
    "booking": ["can we book a {u} for two nights from {d}", "is there a free {u} on {d}",
                "we would like to stay from {d} to {e}", "we want the same {u} again in june"],
    "change": ["we need to cancel our {u} for {d}", "can we move our booking from {d} to {e}",
               "can we add one more night to our booking", "we cannot come on {d} any more"],
    "problem": ["the shower near our {u} is cold", "there is no power at our {u}",
                "we were charged twice for our booking", "the gate code does not work"]}
VAGUE = ["can someone ring me about our {u} on {d}", "i have a question about my booking",
         "we have a dog with us on {d}"]
EXTRA = ["we had a lovely stay last year", "the booking page would not load", "no problem if not",
         "we do not want to cancel", "our friends booked a cabin too"]
DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def make_inbox(n, seed):
    rng = np.random.default_rng(seed)
    texts, kinds = [], []
    for _ in range(n):
        kind = str(rng.choice(list(CORE), p=[0.45, 0.3, 0.25]))
        core = str(rng.choice(VAGUE if rng.random() < 0.12 else CORE[kind]))
        d, e = rng.choice(DAYS, 2, replace=False)
        parts = [core.format(d=d, e=e, u=rng.choice(["pitch", "cabin", "caravan spot"]))]
        for _ in range(rng.integers(0, 3)):
            parts.insert(int(rng.integers(0, 2)), str(rng.choice(EXTRA)))
        words = " ".join(parts).split()
        texts.append(" ".join(w for w in words if rng.random() > 0.15))
        kinds.append(kind)
    return np.array(texts), np.array(kinds)


texts, kinds = make_inbox(900, seed=5)
t_train, t_test, k_train, k_test = train_test_split(
    texts, kinds, test_size=300, stratify=kinds, random_state=0)
```

We compare a baseline with two pipelines by cross-validation on the training messages. The vectorizer sits inside each pipeline, so every fold learns its own vocabulary. (`C=10` and word pairs are fixed choices here; tuning them belongs to the previous topic.) The last lines refit the model with the lower log loss and only then open the test set.

```python
candidates = {
    "baseline": DummyClassifier(strategy="prior"),
    "naive Bayes": make_pipeline(CountVectorizer(), MultinomialNB()),
    "logistic": make_pipeline(TfidfVectorizer(ngram_range=(1, 2)),
                              LogisticRegression(C=10, max_iter=1000)),
}
folds = StratifiedKFold(5, shuffle=True, random_state=0)
for name, m in candidates.items():
    s = cross_validate(m, t_train, k_train, cv=folds,
                       scoring=["accuracy", "f1_macro", "neg_log_loss"])
    print(f"{name:12s} accuracy {s['test_accuracy'].mean():.3f}   macro F1 "
          f"{s['test_f1_macro'].mean():.3f}   log loss {-s['test_neg_log_loss'].mean():.3f}")
final = candidates["logistic"].fit(t_train, k_train)
prob = final.predict_proba(t_test)
guess = final.classes_[prob.argmax(axis=1)]
sure = prob.max(axis=1) >= 0.8
print("test accuracy:", round(accuracy_score(k_test, guess), 3))
print(f"handled automatically: {sure.sum()} of 300, of which correct "
      f"{accuracy_score(k_test[sure], guess[sure]):.3f}")
print(f"left to a person: {(~sure).sum()}, where the model is correct on "
      f"{accuracy_score(k_test[~sure], guess[~sure]):.3f}")
```

```text
baseline     accuracy 0.438   macro F1 0.203   log loss 1.069
naive Bayes  accuracy 0.898   macro F1 0.901   log loss 0.286
logistic     accuracy 0.927   macro F1 0.923   log loss 0.205
test accuracy: 0.92
handled automatically: 250 of 300, of which correct 0.992
left to a person: 50, where the model is correct on 0.560
```

Both pipelines are far better than the baseline, and logistic regression has the lower log loss, which matters because unsure messages go to a person. The messages the final model was sure about are almost all correct, and the unsure ones are much harder, so handing them over is worthwhile. The model has learned the templates, though, so these scores say nothing about real inboxes. With real messages you would read the mistakes, and check again after a few months because wording drifts.

## Common mistakes

- **Reading `C` as the penalty strength.** It is the inverse.
- **Forgetting that the default model is regularized** when comparing it with your own gradient descent.
- **Fitting the vectorizer on all texts** before splitting. Keep it in the pipeline.
- **Reading an odds ratio as a probability ratio.**
- **Keeping the 0.5 threshold** when the two kinds of mistake have different costs.
- **Trusting Naive Bayes probabilities** because accuracy is good.

## Why this matters for AI/ML

A weighted sum followed by a sigmoid or softmax is the last layer of most neural network classifiers, trained with the same cross-entropy loss. Logistic regression is a neural network with no hidden layers ([neural network basics](../../deep-learning/neural-network-basics/README.md)).

A language model ends in a [softmax over its vocabulary](../../math/probability-and-statistics/random-variables/README.md#a-softmax-output-is-a-pmf): predicting the next token is classification with tens of thousands of classes. TF-IDF with logistic regression or Naive Bayes is still a serious baseline for text classification, and a large model should beat it by enough to justify its cost.

## Summary

Logistic regression models the log-odds as a weighted sum, so the probability is its sigmoid (softmax for several classes) and the boundary is linear. It is trained by minimizing log loss, whose gradient is error times feature. scikit-learn penalizes the weights by default, with `C` as the inverse strength. Naive Bayes counts features per class and multiplies, assuming independence given the class. It learns from little data and can give extreme probabilities. Turn text into numbers with word counts or TF-IDF, fitted on training data only.

## Further reading

Free books, documentation and a paper are listed in [resources.md](resources.md).

## Practice

- [Notebook](notebook.ipynb): repeat the ideas on invented public library data and change them.

  | Lesson section | Notebook section |
  |---|---|
  | 1 and 2. Sigmoid and boundary | 1. From line to sigmoid, 2. The boundary |
  | 3 and 4. Loss, training, regularization | 3. Log loss and gradient descent, 4. The effect of C |
  | 5 and 6. Odds ratios, thresholds, softmax | 5. Odds ratios and thresholds, 6. Softmax |
  | 7 to 9. Naive Bayes, text, calibration | 7. Naive Bayes by hand, 8. Counts and TF-IDF, 9. Training size and calibration |

- [Exercises](exercises/problems.md) (with [solutions](exercises/solutions.md)): eleven problems, easy to harder.
- [Assignment](assignment.md): flag urgent messages at a veterinary clinic and pass a checker on new ones.

---

[← Previous: Regularization and Hyperparameter Tuning](../regularization-and-hyperparameter-tuning/README.md) | [Next: Data Cleaning →](../data-cleaning/README.md)
