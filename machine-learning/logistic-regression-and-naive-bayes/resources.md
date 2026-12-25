# Resources: Logistic Regression and Naive Bayes

Titles, authors, chapter pointers, and free links only.

## Read

| Source | Where to look | Covers |
|---|---|---|
| James, Witten, Hastie, Tibshirani and Taylor, *An Introduction to Statistical Learning with Applications in Python* ([free from the authors](https://www.statlearning.com/)) | 4.2 and 4.3 (why not linear regression, logistic regression), 4.4.4 (naive Bayes), 4.5 (comparing classifiers), 4.7 (lab) | Most of this topic, with more statistics |
| Jurafsky and Martin, *Speech and Language Processing*, 3rd ed. draft ([free online](https://web.stanford.edu/~jurafsky/slp3/)) | Chapter 4 (logistic regression, softmax, gradients) and Appendix B (naive Bayes for text) | The text classification view, with worked examples |
| Tom Mitchell, *Generative and Discriminative Classifiers: Naive Bayes and Logistic Regression* ([chapter draft, free from the author](https://www.cs.cmu.edu/~tom/mlbook/NBayesLogReg.pdf)) | Sections 2 to 4 | How the two models are related |
| Ng and Jordan, *On Discriminative vs. Generative Classifiers* ([free from NeurIPS](https://papers.nips.cc/paper/2001/hash/7b7a53e239400a13bd6be6c91c4f6c4e-Abstract.html)) | The whole paper | Why naive Bayes can win with little data and lose with more |
| Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning*, 2nd ed. ([free from the authors](https://hastie.su.domains/ElemStatLearn/)) | 4.4 (logistic regression), 6.6.3 (naive Bayes) | A more advanced treatment |
| Google, Machine Learning Crash Course | [Logistic regression](https://developers.google.com/machine-learning/crash-course/logistic-regression) | A short second explanation of the sigmoid and log loss |

## Look up

- scikit-learn user guide: [linear models](https://scikit-learn.org/stable/modules/linear_model.html) (logistic regression), [naive Bayes](https://scikit-learn.org/stable/modules/naive_bayes.html), [text feature extraction](https://scikit-learn.org/stable/modules/feature_extraction.html) and [probability calibration](https://scikit-learn.org/stable/modules/calibration.html).
- scikit-learn reference: [`LogisticRegression`](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html) and [`calibration_curve`](https://scikit-learn.org/stable/modules/generated/sklearn.calibration.calibration_curve.html).

## Try

- scikit-learn example: [probability calibration curves](https://scikit-learn.org/stable/auto_examples/calibration/plot_calibration_curve.html).
- scikit-learn example: [comparing calibration of classifiers](https://scikit-learn.org/stable/auto_examples/calibration/plot_compare_calibration.html).
- scikit-learn example: [multinomial and one-versus-rest logistic regression](https://scikit-learn.org/stable/auto_examples/linear_model/plot_logistic_multinomial.html).
- Brown University, *Seeing Theory*: [Bayesian inference](https://seeing-theory.brown.edu/bayesian-inference/index.html).

## Where this topic is used later

- [Data cleaning](../data-cleaning/README.md)
- [Imbalanced data](../imbalanced-data/README.md)
- [Neural network basics](../../deep-learning/neural-network-basics/README.md)
- [Text representations](../../deep-learning/text-representations/README.md)
