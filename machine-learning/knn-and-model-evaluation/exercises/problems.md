# Exercises: KNN and Model Evaluation

Ten problems, easy to harder. For problems 1 to 5, work on paper before you run anything. Worked answers are in [solutions.md](solutions.md). Give each problem a real attempt before you open them. All numbers are invented. Back to the [topic](../README.md).

## Warm up

**1. Neighbours by hand.** A feature $x$ has these training points:

| $x$ | 1 | 2 | 4 | 7 | 11 |
|---|---|---|---|---|---|
| class | A | B | B | A | A |
| target | 10 | 14 | 12 | 20 | 30 |

For the new point $x = 3$, give the predicted class and the predicted target with $k = 1$, $k = 3$ and $k = 5$ (equal weights). Then give both for $k = 3$ with inverse-distance weights.

**2. Which is closest?** The query is $q = (2, 2)$ and there are three points, $a = (6, 2)$, $b = (4.5, 4.5)$ and $c = (10, 11)$. Which is nearest to $q$ in Euclidean, in Manhattan and in cosine distance?

**3. Count the mistakes.** A filter checks 500 parcels, of which 25 are damaged. It flags 40 parcels, and 20 of those are damaged. Write the confusion matrix. Compute accuracy, precision, recall and $F_1$. Compare with the rule that flags nothing. Then compute the cost of both if a missed damaged parcel costs 6 and a false alarm costs 1.

## Core

**4. Find the leak.** For each plan, say whether it leaks and how to repair it.

1. Scale all rows with `StandardScaler`, then run 5-fold cross-validation.
2. Put `StandardScaler` and KNN in a pipeline and cross-validate on the training rows.
3. Predict whether a customer will cancel a subscription, using "number of calls to the cancellation desk" counted up to the end of the year.
4. Predict tomorrow's sales with shuffled 5-fold cross-validation on three years of daily rows.
5. Try 20 values of $k$, keep the one with the best test score and report that score.

**5. Pick the splitter.** Name a splitter for each task and say why.

1. 2,000 X-ray images from 400 patients; the model will see new patients.
2. 900 rows, 30 of them positive, one row per independent item, in random order.
3. Hourly electricity use over two years; predict next week.
4. 5,000 independent house records sorted by price; predict the price.

**6. KNN with scikit-learn's tie rules.** Write `knn_predict(X_train, y_train, X_new, k)` in NumPy for integer class labels `0, 1, 2, ...`. A tied vote must go to the smallest label. Check it against `KNeighborsClassifier` on random data with three classes and an even `k`.

**7. AUC two ways.** Negative cases got scores 1, 3, 4, 6 and positive cases got 4, 7, 9. Compute the AUC by counting pairs. Then write `auc_by_pairs` and compare it with `roc_auc_score`. What happens to the AUC if every score $s$ is replaced by $10s + 3$? By $-s$?

## Harder

**8. Prove the decomposition.** Let $y_0 = f(x_0) + \varepsilon$, where $\varepsilon$ has mean 0, variance $\sigma^2$, and is independent of the training set. Prove that the expected squared error of $\hat f(x_0)$ equals noise plus squared bias plus variance. Then, for KNN regression with **fixed** training inputs, show that the variance is $\sigma^2/k$, assuming independent noise on each training target.

**9. The cheapest threshold.** A model gives the true probability $q$ that a case is positive. A false alarm costs $c_{FP}$, a miss costs $c_{FN}$, and correct decisions cost 0. Show that flagging is cheaper than not flagging exactly when $q$ exceeds $c_{FP}/(c_{FP} + c_{FN})$. Check it by simulation with $c_{FP} = 1$ and $c_{FN} = 9$.

**10. The winner's score.** Make 80 rows with 5 random features and random labels, so the true accuracy of any model is 50%. Cross-validate KNN for every odd $k$ from 1 to 39 on each of these feature subsets: all five, and each single feature. Report the best of the 120 scores, then the accuracy of that winner on 10,000 fresh rows. Repeat with several seeds and explain the gap.
