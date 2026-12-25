# What Is Machine Learning

**Course:** [Machine Learning](../README.md) · **Hands-on:** [notebook.ipynb](notebook.ipynb) · **Practice:** [exercises](exercises/problems.md), [assignment](assignment.md)

A nursery grows thousands of seedlings in trays, and each morning someone has to decide which trays to water. You could write that decision down as a rule, or you could show a computer past mornings and let it work the rule out. The second approach is machine learning, and this page follows the watering problem from the first hand-written rule to a tested model. The nursery and all of its numbers are invented.

## Learning goals

By the end of this topic you can:

- say how a hand-written rule differs from a learned one, and learn a simple rule from examples yourself;
- use the words example, feature, target, model, parameter, hyperparameter, training, prediction and loss correctly;
- tell supervised, unsupervised, self-supervised and reinforcement learning apart, and regression from classification;
- explain why a low cost on the training set is not enough, and check a model on held-out data against a baseline;
- turn a vague wish into a framed problem and lay out the steps of a project;
- spot cases where machine learning is the wrong tool or the data would mislead it.

## Prerequisites

- [Python Basics](../../getting-started/python-basics/README.md): [functions](../../getting-started/python-basics/README.md#5-functions), [NumPy arrays](../../getting-started/python-basics/README.md#7-numpy-fast-arithmetic-on-arrays) and [random seeds](../../getting-started/python-basics/README.md#77-random-numbers-and-seeds).
- [Expected value](../../math/probability-and-statistics/expectation-variance-and-covariance/README.md#1-expected-value-the-balance-point) and [conditional probability](../../math/probability-and-statistics/probability-basics/README.md#4-conditional-probability).
- [Gradient descent](../../math/calculus-and-optimization/gradient-descent-and-its-variants/README.md#1-gradient-descent-walk-downhill), mentioned once or twice.
- Python 3.10 or newer with NumPy and Matplotlib. One short example also uses scikit-learn.

## Outline

The idea: [rules and learning](#1-writing-the-rule-or-learning-it), [where it sits in AI](#2-ai-machine-learning-and-deep-learning), [vocabulary](#3-the-words-on-one-table). Kinds of learning: [supervised](#4-supervised-learning-classes-and-numbers), [the others](#5-learning-without-given-answers). Judging it: [cost and generalization](#6-training-and-why-a-low-training-cost-is-not-the-goal), [baselines](#7-baselines). Doing it: [framing](#8-framing-the-problem), [workflow](#9-the-workflow), [wrong tool](#10-when-machine-learning-is-the-wrong-tool), [data and harm](#11-data-problems-and-harm). Then a [mini-project](#12-mini-project-the-watering-helper).

> [!NOTE]
> **Concept ownership.** This topic teaches rules versus learning, the kinds of learning, regression versus classification, the project workflow, problem framing and baselines. It gives only a first look at held-out data. Later topics recap these ideas and link back.

| Left for later | Where |
|---|---|
| pandas and the scikit-learn way of working | [Data Science Stack](../data-science-stack/README.md) |
| Splits, cross-validation and metrics | [KNN and Model Evaluation](../knn-and-model-evaluation/README.md) |
| Fitting weights to predict numbers | [Linear Regression](../linear-regression/README.md) |
| Agents that learn from rewards | [Reinforcement Learning Intro](../reinforcement-learning-intro/README.md) |

## Key intuition

| Word | Meaning |
|---|---|
| example | one thing you make a prediction about, a row of a table |
| feature | a piece of information you have about an example |
| target | the thing you want predicted |
| model | the rule that turns features into a prediction |
| training | using examples to choose the model's numbers |
| baseline | a very simple predictor that a model has to beat |

### 1. Writing the rule, or learning it

Each tray has a soil moisture sensor that reads from 0 to 100, where higher means wetter. A gardening guide says to water below 35, so you write that down:

```python
def hand_rule(moisture):
    return moisture < 35          # True means "water this tray"
```

This is ordinary programming. A person chose every part of the rule, including the number 35.

Now suppose the head gardener has noted, for eight trays, whether each one needed water (1 for yes). You can keep the shape of the rule, "water below some threshold", and let the examples choose the number. Try each threshold halfway between neighbouring readings, count the mistakes, and keep the best.

```python
moisture = [12, 16, 21, 24, 28, 29, 32, 34]
needed   = [ 1,  1,  1,  1,  0,  0,  1,  0]

def mistakes(t, moisture, needed):
    return sum((m < t) != n for m, n in zip(moisture, needed))

candidates = [(a + b) / 2 for a, b in zip(moisture, moisture[1:])]   # readings are sorted
for t in candidates:
    print(f"{t:>4}: {mistakes(t, moisture, needed)}", end="   ")
learned_t = min(candidates, key=lambda t: mistakes(t, moisture, needed))
print(f"\nlearned threshold: {learned_t}")
```

```text
14.0: 4   18.5: 3   22.5: 2   26.0: 1   28.5: 2   30.5: 3   33.0: 2   
learned threshold: 26.0
```

That loop is a complete, if tiny, **machine learning** method: a program improves its rule using examples, and nobody types the number in. The test that matters comes next, on six trays that played no part in choosing it.

```python
new_moisture = [15, 23, 30, 33, 38, 27]
new_needed   = [ 1,  1,  0,  0,  0,  1]
print("hand rule:", mistakes(35, new_moisture, new_needed), "mistakes")
print("learned:  ", mistakes(learned_t, new_moisture, new_needed), "mistake")
```

```text
hand rule: 2 mistakes
learned:   1 mistake
```

Six trays are far too few to prove anything, and section 6 uses hundreds. Notice also that a person still decided to look at moisture and to compare it with a threshold.

**Check yourself:** (1) In the learned rule, what did a person choose and what did the data choose? (2) Why can't the learned rule be judged on the eight trays alone?

<details><summary>Answers</summary>

(1) A person chose the feature (moisture) and the shape (below a threshold), and the data chose the threshold. (2) The threshold was picked to do well on those eight, so the count there is likely to flatter it.

</details>

### 2. AI, machine learning and deep learning

**Artificial intelligence** (AI) is the broad goal of making computers do tasks that seem to need judgement. **Machine learning** (ML) is the part of AI in which the behaviour is learned from data. **Deep learning** is the part of ML that uses neural networks with many layers, which build their own useful features from raw inputs such as pixels or text.

```mermaid
flowchart TB
    subgraph AI["Artificial intelligence, for example route search written by hand"]
        subgraph ML["Machine learning, for example the watering threshold"]
            DL["Deep learning, for example spotting plant disease in photos"]
        end
    end
```

A route planner that searches a road map with a fixed algorithm counts as AI and learns nothing. For a table of a few hundred trays, a small model is usually the place to start, and deep learning earns its cost on large amounts of raw data.

**Check yourself:** (1) Is the hand rule of section 1 machine learning? (2) Is every ML model deep learning?

<details><summary>Answers</summary>

(1) No. No data shaped it. (2) No. The learned threshold is ML and has no neural network.

</details>

### 3. The words, on one table

Here are four trays as the nursery might record them at 07:00.

| Tray | Moisture | Temperature (C) | Hours since watering | Needed water? |
|---|---|---|---|---|
| A | 18 | 29 | 30 | yes |
| B | 41 | 22 | 6 | no |
| C | 23 | 18 | 26 | no |
| D | 25 | 31 | 22 | yes |

Each row is one **example**. The three measurement columns are **features**, and the last column is the **target**, the answer you want predicted. When the target is a category, it is also called the **label**.

In symbols, there are $n$ examples and $p$ features, here $n = 4$ and $p = 3$. The features form an $n$ by $p$ table $X$, one row of it is $x_i$, and the targets form a list $y$. For tray A, $x_1 = (18, 29, 30)$ and $y_1$ is "yes".

A **model** is a function that takes the features of one example and returns a **prediction**, written $`\hat y`$ ("y hat"). Numbers inside the model that are learned from data are **parameters**: the threshold $t$ is one. Settings that you choose before learning starts are **hyperparameters**, such as the width of the moisture bins in section 6. **Training** is the process that sets the parameters.

A **loss** says how bad one prediction was. The simplest loss for yes/no answers is 0 if right and 1 if wrong. On trays C and D, "water below 26" says yes to both, so its loss is 1 for C and 0 for D.

**Check yourself:** (1) The nursery adds a humidity column. What changes, $n$ or $p$? (2) In "water below $`t`$", is $t$ a parameter or a hyperparameter?

<details><summary>Answers</summary>

(1) $p$ becomes 4 and $n$ stays 4. (2) A parameter, because training chooses it from data.

</details>

### 4. Supervised learning: classes and numbers

In **supervised learning** every training example comes with its target, so the learner can compare each prediction with the right answer. It splits in two by the kind of target. **Classification** predicts a category: water or not, or healthy, mildew or rot. **Regression** predicts a number for which "close" means something, such as millilitres of water.

Suppose the gardener logged how much water four trays received. A simple regression model gives water in proportion to how far the moisture is below 40: $`\hat y = w \cdot (40 - \text{moisture})`$. The parameter $w$ is called a **weight**. For a numeric target a common loss is the squared error $`(y - \hat y)^2`$.

| Moisture | Water given, $y$ (ml) | $`\hat y`$ at $w = 10$ | Squared error |
|---|---|---|---|
| 12 | 270 | 280 | 100 |
| 18 | 230 | 220 | 100 |
| 25 | 150 | 150 | 0 |
| 31 | 90 | 90 | 0 |

The average squared error is $(100 + 100 + 0 + 0)/4 = 50$. The same sum gives 413.5 at $w = 9$ and 473.5 at $w = 11$, so of these three, $w = 10$ is best. Trying candidates works for one number. With thousands of weights you follow the slope downhill instead, which is [gradient descent](../../math/calculus-and-optimization/gradient-descent-and-its-variants/README.md), and [Linear Regression](../linear-regression/README.md) develops this model.

**Check yourself:** (1) Predicting which of 12 plant species a leaf belongs to, with species numbered 1 to 12: regression or classification? (2) At $w = 10$, what does the model predict for moisture 20?

<details><summary>Answers</summary>

(1) Classification. The numbers are names, and species 4 is not "between" 3 and 5. (2) $`10 \times (40 - 20) = 200`$ ml.

</details>

### 5. Learning without given answers

Answers are often expensive: someone has to inspect each tray. Three other kinds of learning manage without a person labelling examples.

**Unsupervised learning** gets features only and looks for structure. Below is how many points of moisture each of eight trays lost in a day. Splitting at the biggest gap finds two groups, and nobody said what the groups are.

```python
drop = [12, 4, 5, 13, 3, 11, 4, 12]
v = sorted(drop)
gaps = [b - a for a, b in zip(v, v[1:])]
i = gaps.index(max(gaps))
cut = (v[i] + v[i + 1]) / 2
print("slow:", [d for d in drop if d < cut], " fast:", [d for d in drop if d >= cut])
```

```text
slow: [4, 5, 3, 4]  fast: [12, 13, 11, 12]
```

No answer marks this right or wrong. You judge it by whether the groups are tight, stable and useful. [Clustering](../clustering/README.md) does this properly.

**Self-supervised learning** makes its own targets out of unlabelled data by hiding part of it and predicting that part from the rest. From one tray's hourly readings 41, 39, 36, 34, 31 you get the training examples (41, 39) with target 36, (39, 36) with target 34, and (36, 34) with target 31, and no person labelled anything. Language models learn the same way at a huge scale, by predicting the next piece of text.

In **reinforcement learning** an **agent** takes actions and gets a **reward**, a number saying how well things went. Picture a controller that reads the moisture and chooses "water" or "wait". It is never told the correct action. It might get +1 when the tray ends the day in a healthy range, -1 when it does not, and pay a small cost for each watering. The reward can arrive long after the action that earned it: rot from overwatering shows up days later.

| Kind | What it gets | What plays the role of the answer |
|---|---|---|
| supervised | features and targets | a target supplied with each example |
| unsupervised | features only | nothing |
| self-supervised | unlabelled data | a hidden part of the data itself |
| reinforcement | situations it can act in | a reward for what it did |

**Check yourself:** (1) Grouping customers by what they buy, with no preset groups: which kind? (2) Why is a reward weaker feedback than a label?

<details><summary>Answers</summary>

(1) Unsupervised. (2) A reward scores the action taken but does not say which action would have been best.

</details>

### 6. Training, and why a low training cost is not the goal

The **cost** is the average loss over the training set:

```math
J(t) = \frac{1}{n} \sum_{i=1}^{n} \ell(y_i, \hat y_i),
```

where $`\ell`$ is the loss of one example and $`\hat y_i`$ is the model's prediction for $x_i$ with threshold $t$. (Some pages, including the gradient descent one, write $L$ and call it the average loss.) Training, in its basic form, means picking the parameters with the lowest cost.

Now use more data. The code below invents 900 trays in which warm trays dry out sooner, with some noise, and sets 600 of them aside. Keep this session open, because later blocks reuse these names.

```python
import numpy as np

def make_trays(n, seed):
    """Invented trays: columns moisture and temperature; y is 1 if water was needed."""
    rng = np.random.default_rng(seed)
    moisture = rng.uniform(8, 50, n).round(1)
    temperature = rng.uniform(16, 32, n).round(1)
    limit = 24 + 0.6 * (temperature - 24)
    y = (moisture + rng.normal(0, 3, n) < limit).astype(int)
    return np.column_stack([moisture, temperature]), y

X, y = make_trays(900, seed=5)
X_train, y_train = X[:300], y[:300]          # learn from these
X_val, y_val = X[300:600], y[300:600]        # compare choices on these
X_test, y_test = X[600:], y[600:]            # one final check

def best_threshold(score, y):
    """Predict 1 when score < t. Return (mistakes, t) for the best midpoint t."""
    values = np.unique(score)                # sorted, without repeats
    candidates = (values[:-1] + values[1:]) / 2
    mistakes = [int(np.sum((score < t) != y)) for t in candidates]
    i = int(np.argmin(mistakes))
    return mistakes[i], float(candidates[i])

mistakes_1, t1 = best_threshold(X_train[:, 0], y_train)
print(f"t = {t1:.2f}, training cost = {mistakes_1 / len(y_train):.3f}")
```

```text
t = 23.35, training cost = 0.067
```

NumPy does not promise the same random numbers in every version, so your digits may differ a little. The figure shows the cost at every threshold, and training is a search for the lowest point.

![Line chart of training cost against the threshold. The cost falls from about 0.38 at a threshold of 8 to a minimum of 0.067 at 23.35, then climbs to 0.62 at 50. The hand rule at 35 has cost 0.283.](assets/threshold-cost.png)
*The learned threshold sits at the lowest point, far from the hand rule.*

What you want, though, is few mistakes on trays you have not seen yet: a low [expected loss](../../math/probability-and-statistics/expectation-variance-and-covariance/README.md#a-training-loss-is-a-sample-mean) on new examples. Doing well on new examples is called **generalization**.

To see the gap, take another model: group moisture readings into bins of a chosen width, and let each bin answer with the majority label of its training trays. The answers are parameters. The width is a hyperparameter.

```python
def accuracy(y_hat, y):
    return float(np.mean(y_hat == y))        # share of correct predictions

def bin_model(width):
    def bin_of(X):
        return np.floor(X[:, 0] / width).astype(int)
    keys = bin_of(X_train)
    table = {k: int(y_train[keys == k].mean() >= 0.5) for k in np.unique(keys).tolist()}
    fallback = int(y_train.mean() >= 0.5)    # for a bin never seen in training
    def predict(X):
        return np.array([table.get(k, fallback) for k in bin_of(X).tolist()])
    return len(table), predict

for width in [0.1, 0.5, 5, 50]:
    bins, predict = bin_model(width)
    print(f"width {width:>4}: {bins:3d} bins, training {accuracy(predict(X_train), y_train):.3f},"
          f" held back {accuracy(predict(X_val), y_val):.3f}")
```

```text
width  0.1: 183 bins, training 0.960, held back 0.763
width  0.5:  78 bins, training 0.940, held back 0.870
width    5:  10 bins, training 0.913, held back 0.933
width   50:   2 bins, training 0.623, held back 0.583
```

At width 0.1 most bins hold one or two trays, so the model has nearly **memorized** the training set, noise included. It scores best on training data and much worse on the trays held back. This is **overfitting**. At width 50 the bins are too coarse to follow the pattern even in training, which is **underfitting**.

Data that the model did not learn from, **held-out** data, is how you see this. It comes with a catch: if you pick the width by looking at the held-back score, that score has helped build the model. So the data is often cut three ways. The **training set** fits parameters, the **validation set** compares choices, and the **test set** is used once at the end. [KNN and Model Evaluation](../knn-and-model-evaluation/README.md) teaches this in full.

**Check yourself:** (1) A model has training accuracy 100% and held-out accuracy 55% on a yes/no task. What happened? (2) Why not choose the width with the highest training accuracy?

<details><summary>Answers</summary>

(1) It overfitted: it learned details of the training examples that do not carry over. (2) Training accuracy tends to favour ever narrower bins, which memorize.

</details>

### 7. Baselines

The learned threshold is right on 93% of the training trays. Whether 93% is good depends on what you get with no effort. A **baseline** is a very simple predictor to compare against. For classification, always predict the most common training class. For regression, always predict the mean training target. If people already use a rule, that rule is a baseline too.

scikit-learn, a Python library for machine learning that the next topic teaches, has these built in. Here the from-scratch version and the library agree.

```python
from sklearn.dummy import DummyClassifier

majority = int(y_train.mean() >= 0.5)
print(majority, f"{accuracy(np.full(len(y_val), majority), y_val):.3f}")

dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
print(f"{dummy.score(X_val, y_val):.3f}")
```

```text
0 0.583
0.583
```

Saying "no water" every time is right on 58% of the held-back trays, so a model near 93% is a real gain. Watch out when one class is rare. If only 1 tray in 20 is dry, "never water" scores 95% and misses every dry tray. [Imbalanced Data](../imbalanced-data/README.md) returns to this.

**Check yourself:** (1) What is the baseline for predicting millilitres of water? (2) A model scores 96% where 95% of examples are one class. Impressed?

<details><summary>Answers</summary>

(1) Predict the mean of the training targets for every tray. (2) Not yet. It is one point above doing nothing, and you need to know which examples it gets right.

</details>

### 8. Framing the problem

"Seedlings keep dying, can you use machine learning?" does not yet say what to predict. Before any code, turn a request like this into answers to five questions.

- **What decision will the prediction change?** At 07:00, staff choose which trays to water.
- **What is one example?** One tray on one morning. A tray seen on 30 mornings gives 30 examples.
- **What is the target?** Whether the tray will be too dry before 07:00 tomorrow if it gets no water.
- **What is known at prediction time?** Only what exists at 07:00 today.
- **What does each kind of mistake cost?** A missed dry tray may kill seedlings; an unneeded watering wastes a little and risks rot.

Beginners often slip on the fourth question, so go through the columns you could collect one by one:

| Column | Known at 07:00? | Use as a feature? |
|---|---|---|
| moisture at 07:00 | yes | yes |
| yesterday's highest temperature | yes | yes |
| today's highest temperature | no | no, but today's forecast would do |
| water given today | no | no: it follows the decision and gives the answer away |
| gardener's note written at noon | no | no |

A model trained with "water given today" would look superb in testing and be useless at 07:00, when that column is still empty. Information reaching the model that it could not have in real use is called **data leakage**, and [KNN and Model Evaluation](../knn-and-model-evaluation/README.md) covers more forms of it.

**Check yourself:** (1) A library wants to predict at checkout whether a book will come back late. Name one feature that is known then and one column that would leak. (2) What is one example there?

<details><summary>Answers</summary>

(1) Known: the loan length, or the member's earlier late returns. Leaking: the return date, or a reminder sent after the due date. (2) One loan, which is not the same as one book or one member.

</details>

### 9. The workflow

A project moves through these steps, and it rarely moves in a straight line.

```mermaid
flowchart TD
    Q["1. Question: which decision should improve?"] --> F["2. Frame: example, target, features"]
    F --> D["3. Collect and check data"]
    D --> S["4. Split off validation and test sets"]
    S --> E["5. Explore the training data"]
    E --> B["6. Measure a baseline"]
    B --> M["7. Train a model"]
    M --> V{"8. Good enough on validation?"}
    V -->|"no: study the errors"| E
    V -->|"no: wrong question or data"| F
    V -->|yes| T["9. Test once"]
    T --> P["10. Deploy"]
    P --> W["11. Monitor"]
    W -->|"the world changed"| D
```

Keep the iteration honest. Write down every variant you tried, including the failures, since the best of fifty attempts looks good partly by luck. If the test score disappoints and you go back to adjust the model, that test set is no longer fresh.

**Monitoring** means watching the model after release: are the inputs still like the training data, and are the predictions still right? A new potting mix or a replaced sensor can break a model while the code runs without any error.

**Check yourself:** (1) Why split before exploring? (2) The test score is poor, so you tweak the model until it improves. What does the new score mean?

<details><summary>Answers</summary>

(1) What you notice while exploring shapes your choices, so it should not come from data that will judge them. (2) Less than before. The test set has now guided the model, and the score is likely to be optimistic.

</details>

### 10. When machine learning is the wrong tool

Learned models make mistakes and need data and upkeep. Often something plainer works better.

| Situation | Better choice |
|---|---|
| The rule is exact, such as sales tax or sorting a list | write the code |
| A simple rule is already good enough | keep the rule, and revisit it when you have data |
| There is no data, or no way to learn what the right answer was | start recording, or ask an expert |
| Every decision must follow a stated policy | explicit rules that people can read and contest |
| Errors are unacceptable and nothing checks the output | do not automate the decision |

ML earns its place when the pattern is real but too tangled to write by hand, examples with outcomes exist, and some errors can be tolerated or caught.

**Check yourself:** (1) Should a model compute the area of a tray? (2) The nursery has never recorded which trays needed water. What now?

<details><summary>Answers</summary>

(1) No. Width times length is exact. (2) Water by a sensible rule and start logging readings and outcomes.

</details>

### 11. Data problems and harm

A model learns what the data shows, which may differ from what is true. Three problems are common.

A **biased sample** covers only part of the cases the model will meet. Suppose the records were all collected in a cool spring, below 21 degrees, and the model is then used in a heatwave:

```python
cool = X_train[:, 1] < 21
_, t_cool = best_threshold(X_train[cool, 0], y_train[cool])
hot = X_val[:, 1] > 27
print(f"learned on cool trays: {accuracy(X_val[hot, 0] < t_cool, y_val[hot]):.3f}")
print(f"learned on all trays:  {accuracy(X_val[hot, 0] < t1, y_val[hot]):.3f}")
```

```text
learned on cool trays: 0.835
learned on all trays:  0.912
```

A held-out set drawn from the same cool spring would not have warned you.

A **feedback loop** arises when predictions shape the data collected later. If staff inspect only the trays the model flags, a dry tray that it passes over is never recorded as a mistake, and retraining confirms the blind spot. Inspecting a few trays at random breaks the loop.

A **proxy target** is something recorded that stands in for what you care about. "The gardener watered this tray" is easy to log, but it measures a habit. If the gardener tends to skip the back bench, a model trained on that column learns to skip it too.

When the examples are people, these problems decide who gets a loan, an interview or medical care. Ask who is missing from the data, who pays for each kind of error, and how a wrong decision gets noticed and undone.

**Check yourself:** (1) A shop predicts demand from past sales, and it often sold out by noon. What is the proxy problem? (2) How would you notice the cool-spring problem before summer?

<details><summary>Answers</summary>

(1) Sales are a proxy for demand, and they stop at the stock level, so busy days look quieter than they were. (2) Compare the range of each feature in your data with the range expected in use.

</details>

### 12. Mini-project: the watering helper

The question and framing are done, and `make_trays` stands in for data collection. The split was made in section 6. The candidates so far are the baseline, the hand rule, the learned threshold, and a model that memorizes whole rows.

Study the training errors of the learned threshold before changing anything.

```python
def one_number(X):
    return (X[:, 0] < t1).astype(int)

pred = one_number(X_train)
for low, high in [(16, 21), (21, 27), (27, 33)]:
    group = (X_train[:, 1] >= low) & (X_train[:, 1] < high)
    missed = int(np.sum(group & (pred == 0) & (y_train == 1)))
    extra = int(np.sum(group & (pred == 1) & (y_train == 0)))
    print(f"{low} to {high} C: {group.sum():3d} trays, {missed} missed, {extra} watered for nothing")
```

```text
16 to 21 C: 105 trays, 2 missed, 5 watered for nothing
21 to 27 C:  86 trays, 1 missed, 2 watered for nothing
27 to 33 C: 109 trays, 10 missed, 0 watered for nothing
```

Hot trays are where it goes wrong, with 10 missed and none watered for nothing. Cool trays lean the other way. So let the threshold rise with temperature, by comparing `moisture - k * temperature` with a new threshold. Both numbers are learned.

```python
fits = []
for k in np.arange(16) / 10:                               # k = 0.0, 0.1, ..., 1.5
    score = X_train[:, 0] - k * X_train[:, 1]
    fits.append((*best_threshold(score, y_train), float(k)))
mistakes_2, t2, k = min(fits)                              # fewest mistakes first
print(f"water if moisture < {t2:.2f} + {k} x temperature ({mistakes_2} training mistakes)")

def two_numbers(X):
    return (X[:, 0] - k * X[:, 1] < t2).astype(int)

seen = {tuple(row): label for row, label in zip(X_train.tolist(), y_train.tolist())}
def memorizer(X):
    return np.array([seen.get(tuple(row), majority) for row in X.tolist()])

models = {"baseline": lambda X: np.full(len(X), majority),
          "hand rule": lambda X: (X[:, 0] < 35).astype(int),
          "memorizer": memorizer,
          "one number": one_number,
          "two numbers": two_numbers}
print(f"{'model':<12}training  validation")
for name, model in models.items():
    print(f"{name:<12}{accuracy(model(X_train), y_train):8.3f}"
          f"{accuracy(model(X_val), y_val):12.3f}")
```

```text
water if moisture < 11.68 + 0.5 x temperature (14 training mistakes)
model       training  validation
baseline       0.623       0.583
hand rule      0.717       0.737
memorizer      1.000       0.587
one number     0.933       0.933
two numbers    0.953       0.943
```

![Two scatter plots of the training trays by moisture and temperature. Trays that needed water are blue dots, the rest orange crosses. On the left a vertical line at moisture 23.35 separates them. On the right a tilted line follows the boundary between the two groups more closely.](assets/two-rules.png)
*The boundary between dots and crosses leans, and only the second rule can lean with it.*

The memorizer is perfect on training data and about level with the baseline on validation, since it has almost never seen an identical row before. The two-number rule is ahead of the one-number rule by 0.01, which is 3 trays out of 300 and could easily be luck. We choose it anyway, because the error pattern gave a reason to expect an improvement. Now open the test set, once.

```python
for name in ["baseline", "two numbers"]:
    model = models[name]
    print(f"{name:<12}{accuracy(model(X_test), y_test):.3f}")
```

```text
baseline    0.640
two numbers 0.947
```

On new trays from the same source, expect roughly 94 or 95% correct decisions. That claim says nothing about a different sensor, crop or season, so the next steps would be a trial alongside the gardener, and then monitoring.

## Common mistakes

- **Reporting training accuracy as the result.** The memorizer scores 100% on it.
- **Using a column that is filled in after the decision.** Check each feature against the moment of prediction.
- **Skipping the baseline.** Without one, 90% cannot be read as good or bad.
- **Returning to the test set after adjusting the model.** Each visit makes its score less trustworthy.
- **Treating a learned pattern as a cause.** A model may use a column that merely goes along with the target, and changing that column need not change the outcome.

## Why this matters for AI/ML

### The same recipe at every size

A large neural network is a model with a great many parameters. Like the watering rule, it is trained to lower a cost and judged on held-out data. What changes is that trying candidates becomes [gradient descent](../../math/calculus-and-optimization/gradient-descent-and-its-variants/README.md).

### Language models are self-supervised

Text supplies its own targets: hide the next token (a word or a piece of a word) and predict it. That is why such models can learn from enormous amounts of unlabelled writing before anyone labels an example.

### Projects fail around the model

A wrong target, a leaked column or a changed sensor can sink a project that uses an excellent algorithm. The framing questions and the workflow apply to every later topic in this course.

## Summary

Machine learning chooses the numbers in a rule from examples. A model maps features to a prediction, a loss scores one prediction, and training lowers the average loss on the training set. The aim is to do well on new examples, so hold data out and compare with a baseline. The kinds of learning differ in what stands in for the answer. Most of the judgement in a project lies in framing it and in asking where the data came from. Next comes [Data Science Stack](../data-science-stack/README.md), with the tools for doing this on real tables.

## Further reading

Free books, articles and documentation are listed in [resources.md](resources.md).

## Practice

- [Notebook](notebook.ipynb): build a tiny learner on a fruit-sorting problem and watch a memorizer fail.

  | Lesson section | Notebook section |
  |---|---|
  | 1 and 3. Rules, learning, vocabulary | 1. Data, 2. A hand rule, 3. A learner from scratch |
  | 6 and 7. Cost, generalization, baselines | 4. Held-out data, 5. A memorizer, 6. A hyperparameter |
  | 4 and 5. Kinds of learning | 7. Regression, 8. Without labels, 9. From rewards |
  | 11. Data problems | 10. A biased sample |

- [Exercises](exercises/problems.md) (with [solutions](exercises/solutions.md)): eleven problems, easy to harder.
- [Assignment](assignment.md): write a small learner, check it with a script, and frame a new problem.

---

[← Previous: Docker, Deployment and CI/CD](../../software-engineering/docker-deployment-and-ci-cd/README.md) | [Next: Data Science Stack →](../data-science-stack/README.md)
