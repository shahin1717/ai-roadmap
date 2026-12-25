# Exercises: Imbalanced Data

Ten problems, easy to harder. For problems 1 to 5, work on paper before you run anything. Worked answers are in [solutions.md](solutions.md). Give each problem a real attempt before you open them. All numbers are invented. Back to the [topic](../README.md).

## Warm up

**1. Lost bags.** An airport system checks 20,000 bags, of which 100 are on the wrong route. It flags 300 bags, and 70 of those really are wrong. Write the confusion matrix. Compute accuracy, precision, recall, F1 and balanced accuracy. Then compute accuracy and balanced accuracy for the rule that flags nothing. Which metric ranks the two sensibly?

**2. What would luck do?** A library gets 40,000 books back, 200 of them damaged. Someone picks 800 books at random for a close look. How many damaged books do you expect to be among them, and what are the expected precision, recall and balanced accuracy? A model also picks 800 books and 80 of them are damaged. How many times better than luck is its precision?

**3. The top of the list.** Ten cases are sorted by score, highest first. Their true labels are `1 0 1 1 0 0 0 0 1 0`. Compute precision at 1, at 3 and at 5. Then compute average precision: for each positive, take the precision at its position, and average those values.

**4. Weights and new points.** (a) A table has 1,200 rows, 40 of them positive. What weights does `class_weight="balanced"` give each class, and what is their ratio? (b) The rare points are $(1, 4)$, $(3, 4)$, $(1, 7)$ and $(6, 9)$. SMOTE with $k = 2$ starts from $(1, 4)$. Which neighbours can it choose? Give the new point for the neighbour $(1, 7)$ and $u = 0.6$. Can it produce $(2, 4)$ from this start? Can it produce $(3.5, 6.5)$?

## Core

**5. Costs and weights.** A miss costs 50 and a false alarm 2. (a) Above which true probability should you flag? (b) By what factor $\beta$ would you weight the positives so that the ordinary 0.5 rule flags at that same point? (c) The model trained that way says 0.75 for a case. What is the corrected probability, and should the case be flagged?

**6. Find the mistakes.** Each plan has a flaw. Name it and repair it.

1. Run SMOTE on the whole table, then do 5-fold cross-validation.
2. Undersample the whole table, hold out 20% of what is left, and report precision on it.
3. Train with balanced class weights and tell customers their "risk" is the predicted probability.
4. Try thresholds on the test set and report the best cost.
5. Report 99.7% accuracy for a detector of a fault that occurs in 0.3% of cases.

**7. Undo undersampling.** You keep every positive and each negative with probability $f$. Show that the probability $p$ for the original data and the probability $p_s$ for the reduced data satisfy $`p = f\,p_s / (f\,p_s + 1 - p_s)`$. Explain why this correction cannot change the ROC AUC. Then check the formula by simulation with $f = 0.05$: fit a logistic regression on reduced data and compare the mean corrected probability on fresh data with the real positive rate.

**8. Stratified folds by hand.** Write `stratified_folds(y, k, seed)` in NumPy. It returns a fold number from 0 to $k - 1$ for every row, so that the positives in any two folds differ by at most one, and so do the negatives. The rows within a class should be assigned at random. Test it on 1,000 rows with 23 positives and $k = 5$.

## Harder

**9. What balanced accuracy really charges.** Let there be $P$ positives and $N$ negatives. Show that the threshold with the highest balanced accuracy is the threshold with the lowest cost when a false alarm costs 1 and a miss costs $N/P$. Check it on random labels and scores of your own.

**10. A grid that is too coarse.** Make 100,000 rows with two standard normal features and labels that are positive with probability $1/(1 + e^{-z})$, where $z = -8 + 1.6 x_1 + 1.2 x_2$. A miss costs 500 and a false alarm 1. Tune the threshold of a logistic regression with `TunedThresholdClassifierCV` twice: with the default `thresholds=100`, and with `thresholds=np.logspace(-5, 0, 100)`. Compare both chosen values with the theoretical one and measure the cost on a million fresh rows. Explain the difference.
