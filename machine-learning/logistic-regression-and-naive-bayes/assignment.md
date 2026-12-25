# Assignment: Which Messages Need a Call Today?

A veterinary clinic receives written messages from pet owners. A nurse can phone some of them back the same day. You are asked to give each message a probability that it is urgent, so that the clinic can decide whom to call. Plan on two to three hours. You need NumPy, scikit-learn and Matplotlib. Back to the [topic](README.md).

## The costs

A needless call costs 1 unit. An urgent message that gets no call costs 8. With these costs, a call is worth making when the probability of urgency is at least $1/9$, and the checker uses exactly that threshold, so your probabilities need to be well calibrated.

## The data

The data are invented. Save this as `clinic_data.py`. It contains the rules that made the messages, so try not to study the sentence lists until you have finished. You may of course print as many generated messages as you like.

```python
import numpy as np

URGENT = ["{pet} is not breathing properly", "{pet} ate a whole bar of chocolate",
          "{pet} has been bleeding since lunch", "{pet} cannot stand up",
          "{pet} is not drinking at all", "{pet} keeps vomiting", "{pet} was hit by a bike",
          "{pet} has a swollen face", "{pet} is not eating and very weak"]
ROUTINE = ["{pet} is due for a vaccine", "can i order more food for {pet}",
           "{pet} needs a nail trim", "please send the bill for {pet}",
           "{pet} is eating and drinking well again", "there is no more bleeding from the paw",
           "{pet} is breathing normally now", "can i book a check up for {pet}",
           "{pet} has not vomited since the weekend", "what time do you open on {day}"]
VAGUE = ["can the vet call me about {pet}", "{pet} is not quite right today",
         "i am worried about {pet}", "a question about the tablets for {pet}"]
EXTRA = ["it is not an emergency", "we saw you last month", "i can come in any time",
         "she was fine this morning", "thank you for all your help", "sorry to bother you",
         "he slept well", "our other cat is fine", "this started an hour ago"]
FOOTER = ("this message was sent using the online form on the clinic website "
          "please do not reply directly to this automatic address")
PETS = ["bella", "max", "our cat", "the rabbit", "milo", "our old dog"]
DAYS = ["monday", "friday", "saturday", "sunday"]


def make_messages(n, seed):
    """Return (texts, urgent) with urgent equal to 1 for messages that need a call today."""
    rng = np.random.default_rng(seed)
    texts, urgent = [], []
    for _ in range(n):
        label = int(rng.random() < 0.2)
        if rng.random() < 0.25:
            core = str(rng.choice(VAGUE))
        else:
            core = str(rng.choice(URGENT if label else ROUTINE))
        parts = [core.format(pet=rng.choice(PETS), day=rng.choice(DAYS))]
        for _ in range(rng.integers(0, 3)):
            parts.insert(int(rng.integers(0, 2)), str(rng.choice(EXTRA)))
        if rng.random() < (0.2 if label else 0.6):
            parts.append(FOOTER)
        words = " ".join(parts).split()
        texts.append(" ".join(w for w in words if rng.random() > 0.08))
        urgent.append(label)
    return texts, np.array(urgent)
```

Your training data are `make_messages(1200, seed=17)`. Label 1 means urgent.

## Tasks

1. **Look.** Print 20 messages with their labels. What share is urgent? What makes this harder than counting alarming words?
2. **Baseline.** Using 5-fold stratified cross-validation, report the log loss and the cost at threshold $1/9$ of always predicting the share of urgent messages.
3. **Two models.** Compare a Naive Bayes pipeline with a logistic regression pipeline in the same way. Try counts and TF-IDF, single words and word pairs, and several values of `C`. Keep the vectorizer inside the pipeline.
4. **Weights.** For your best model of each kind, list the ten words or pairs that push hardest toward "urgent" and toward "routine". Does anything there have no business being evidence?
5. **Calibration.** Get out-of-fold probabilities with `cross_val_predict(..., method="predict_proba")` and draw both calibration curves. Explain the difference you see.
6. **Errors.** Read ten urgent messages that your final model puts below $1/9$. Which of them could a person have recognised from the text?
7. **Report.** Write five sentences for the clinic: what the model does, how many needless calls to expect for each missed urgent message, and what it cannot do.

## The checker

Save your final model as `model.py`. It must define one function:

```python
def fit_predict(train_texts, train_labels, new_texts):
    """Fit on the training messages and return P(urgent) for each new message."""
```

Keep every step inside the function, including any choice of settings by cross-validation. Save this as `check.py` in the same folder and run `python check.py`.

```python
import numpy as np
from sklearn.metrics import log_loss

from clinic_data import make_messages
from model import fit_predict

train_texts, train_labels = make_messages(1200, seed=17)
new_texts, truth = make_messages(4000, seed=999)

prob = np.asarray(fit_predict(list(train_texts), train_labels.copy(), list(new_texts)), dtype=float)
if prob.shape != truth.shape or not ((prob >= 0) & (prob <= 1)).all():
    raise SystemExit(f"expected {len(truth)} probabilities between 0 and 1, got shape {prob.shape}")

call = prob >= 1 / 9
needless = int(np.sum(call & (truth == 0)))
missed = int(np.sum(~call & (truth == 1)))
loss, cost = log_loss(truth, prob), needless + 8 * missed
print(f"urgent {truth.sum()} of {len(truth)}: called {call.sum()}, needless {needless}, missed {missed}")
print(f"log loss {loss:.3f} (target 0.170 or less)   cost {cost} (target 1000 or less)")
print("pass" if loss <= 0.170 and cost <= 1000 else "not yet: see tasks 4 and 5")
```

The baseline has a log loss near 0.50 and a cost above 3000. A Naive Bayes model with default settings does far better than that and still misses both targets. A well chosen model passes with some room to spare.

## What to hand in

`model.py`, the checker's output, and a short notebook or report with your comparison table, the two lists of weights, the calibration plot and the answers to tasks 6 and 7.

## Stretch (optional)

- Wrap the Naive Bayes pipeline in `CalibratedClassifierCV`. How much do log loss and cost change, and why can calibration not repair everything?
- Train on 100, 300, 1000 and 3000 messages and plot the log loss of both kinds of model. Which needs less data here?
