# Exercises: What Is Machine Learning

Eleven problems, easy to harder. Answer on paper or in your own file before opening [solutions.md](solutions.md). Problems 8 and 9 need Python and NumPy. All data are invented. Back to the [topic](../README.md).

## Warm up

**1. Rule or learning?** For each task, would you write the rule or learn it from examples? Give one sentence of reasoning.

1. Add the tax to a shopping bill.
2. Decide whether a photo of a leaf shows a disease.
3. Sort a list of names alphabetically.
4. Estimate how long a delivery will take in city traffic.
5. Reject a password that is shorter than 12 characters.

**2. Name the parts.** A courier records four trips.

| Trip | Distance (km) | Parcels in van | Raining | Minutes taken |
|---|---|---|---|---|
| 1 | 4 | 10 | 0 | 14 |
| 2 | 9 | 25 | 1 | 31 |
| 3 | 2 | 5 | 0 | 7 |
| 4 | 6 | 18 | 1 | 22 |

The courier wants to predict the minutes before setting off. The model is $`\hat y = a \cdot \text{distance}`$, and $a$ is picked from the list 2, 3, 4 by comparing costs on these trips.

Give $n$, $p$, the features, the target, $x_2$ and $y_2$. Is this classification or regression? Which number is a parameter, and name one choice in this setup that is a hyperparameter.

**3. Which kind of learning?** Name the kind, and say what plays the role of the answer.

1. Past loan applications, each marked "repaid" or "not repaid", used to predict the next one.
2. Shoppers grouped by their purchases, with no groups defined in advance.
3. A program that learns to fill in words blanked out of news articles.
4. A robot vacuum that tries routes and scores each by floor covered minus battery used.
5. A thousand chest X-rays with a doctor's diagnosis on each.
6. Finding sensor readings that are unlike all the others, with no record of past faults.

**4. Regression or classification?** Decide, and point out any case where both are reasonable.

1. The number of minutes until the next bus.
2. A customer's postcode.
3. A film rating of 1 to 5 stars.
4. Whether a machine will fail this week.

## Core

**5. A threshold by hand.** A shop opens a second till when the queue is long. The rule is "open if queue length is above $`t`$".

| Queue length | 2 | 3 | 5 | 6 | 7 | 9 |
|---|---|---|---|---|---|---|
| Manager opened it? | no | no | no | yes | no | yes |

Count the mistakes for $t = 2.5, 4, 5.5, 6.5, 8$. Which would you pick, and what is its training cost with the 0 or 1 loss? What is unusual here?

**6. Two losses, two winners.** Five repairs took 4, 5, 6, 7 and 28 hours. You must predict one number for every repair. Compute the average squared error and the average absolute error of predicting 6 and of predicting 10. Which number wins under each loss, and why do they disagree?

**7. A score that sounds good.** In a batch of 2,000 light bulbs, 30 are faulty. A model is reported to be "98% accurate" at telling faulty from good. What does the baseline score? What would you ask for before using the model?

## Stretch

**8. Unequal mistakes.** Using `make_trays` from [section 6 of the topic](../README.md#6-training-and-why-a-low-training-cost-is-not-the-goal), suppose that missing a dry tray costs 5 and watering one for nothing costs 1. Before coding, predict whether the best threshold goes up or down. Then change the cost function, find the best threshold on 300 training trays with seed 5, and count both kinds of error at the old and new thresholds.

**9. Learning pure noise.** Make 500 examples with two random features and a label that is a coin flip, so there is nothing to learn. Train a memorizer on 250 of them. Predict its accuracy on those 250 and on the other 250, then run it.

**10. Frame a problem.** A town library says: "Too many books come back late. Use AI." Write down the decision, one example, the target, three features known at prediction time, two columns that must not be used, the cost of each kind of mistake, and a baseline. Is there a solution with no machine learning at all?

**11. Find the flaws.** A company trains a model on five years of its hiring records. The target is "was hired". Applicants the model scores low are no longer interviewed, and the model is retrained every year on the new records. Name the problem with the target, the problem with the sample and the loop that forms. Suggest one change for each.
