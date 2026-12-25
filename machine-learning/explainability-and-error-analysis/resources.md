# Resources: Explainability and Error Analysis

Titles, authors, chapter pointers, and free links only.

## Read

| Source | Where to look | Covers |
|---|---|---|
| Christoph Molnar, *Interpretable Machine Learning* ([free online](https://christophm.github.io/interpretable-ml-book/)) | [ICE](https://christophm.github.io/interpretable-ml-book/ice.html), [LIME](https://christophm.github.io/interpretable-ml-book/lime.html), [counterfactuals](https://christophm.github.io/interpretable-ml-book/counterfactual.html), [Shapley values](https://christophm.github.io/interpretable-ml-book/shapley.html), [SHAP](https://christophm.github.io/interpretable-ml-book/shap.html), [partial dependence](https://christophm.github.io/interpretable-ml-book/pdp.html), [permutation importance](https://christophm.github.io/interpretable-ml-book/feature-importance.html) | Every explanation method here, with its problems |
| James, Witten, Hastie, Tibshirani and Taylor, *An Introduction to Statistical Learning with Applications in Python* ([free from the authors](https://www.statlearning.com/)) | 2.1.3 (accuracy against interpretability), 8.2 (bagging and random forests, with variable importance) | Where importance measures come from |
| Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning*, 2nd ed. ([free from the authors](https://hastie.su.domains/ElemStatLearn/)) | 10.13 (relative importance and partial dependence), 15.3.2 (variable importance in random forests) | A more advanced treatment |
| Barocas, Hardt and Narayanan, *Fairness and Machine Learning* ([free online](https://fairmlbook.org/)) | [Chapter 3, Classification](https://fairmlbook.org/classification.html) | Fairness criteria and why they conflict |

## Papers

| Paper | What it adds |
|---|---|
| Leo Breiman, [*Random Forests*](https://www.stat.berkeley.edu/~breiman/randomforest2001.pdf) (2001) | Measuring importance by permuting a variable |
| Fisher, Rudin and Dominici, [*All Models are Wrong, but Many are Useful*](https://arxiv.org/abs/1801.01489) | A careful account of permutation-style importance |
| Goldstein, Kapelner, Bleich and Pitkin, [*Peeking Inside the Black Box*](https://arxiv.org/abs/1309.6392) | ICE curves |
| Ribeiro, Singh and Guestrin, [*"Why Should I Trust You?"*](https://arxiv.org/abs/1602.04938) | LIME |
| Lundberg and Lee, [*A Unified Approach to Interpreting Model Predictions*](https://arxiv.org/abs/1705.07874) | SHAP |
| Lundberg et al., [*Explainable AI for Trees*](https://arxiv.org/abs/1905.04610) | TreeSHAP and global views built from local ones |
| Janzing, Minorics and Blöbaum, [*Feature relevance quantification in explainable AI: a causal problem*](https://arxiv.org/abs/1910.13413) | Interventional against conditional expectations |
| Slack, Hilgard, Jia, Singh and Lakkaraju, [*Fooling LIME and SHAP*](https://arxiv.org/abs/1911.02508) | How explanations can be manipulated |
| Wachter, Mittelstadt and Russell, [*Counterfactual Explanations without Opening the Black Box*](https://arxiv.org/abs/1711.00399) | Counterfactual explanations |
| Northcutt, Athalye and Mueller, [*Pervasive Label Errors in Test Sets*](https://arxiv.org/abs/2103.14749) | Label noise in well-known data sets |
| Kleinberg, Mullainathan and Raghavan, [*Inherent Trade-Offs in the Fair Determination of Risk Scores*](https://arxiv.org/abs/1609.05807) | Why fairness criteria cannot all hold |
| Chouldechova, [*Fair prediction with disparate impact*](https://arxiv.org/abs/1610.07524) | The same conflict for error rates |
| Mitchell et al., [*Model Cards for Model Reporting*](https://arxiv.org/abs/1810.03993) | What to put in a model report |

## Look up

- scikit-learn user guide: [permutation importance](https://scikit-learn.org/stable/modules/permutation_importance.html) and [partial dependence and ICE](https://scikit-learn.org/stable/modules/partial_dependence.html).
- `shap` documentation: [overview](https://shap.readthedocs.io/en/latest/) and [`TreeExplainer`](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html), which describes the two ways of treating correlated features.

## Try

- scikit-learn example: [permutation importance against impurity importance](https://scikit-learn.org/stable/auto_examples/inspection/plot_permutation_importance.html).
- scikit-learn example: [permutation importance with correlated features](https://scikit-learn.org/stable/auto_examples/inspection/plot_permutation_importance_multicollinear.html).
- scikit-learn example: [partial dependence and ICE plots](https://scikit-learn.org/stable/auto_examples/inspection/plot_partial_dependence.html).
- scikit-learn example: [pitfalls in reading coefficients of linear models](https://scikit-learn.org/stable/auto_examples/inspection/plot_linear_model_coefficient_interpretation.html).
- Google, Machine Learning Crash Course: [fairness](https://developers.google.com/machine-learning/crash-course/fairness).

## Where this topic is used later

- [Decision trees](../decision-trees/README.md)
- [Random forests and bagging](../random-forests-and-bagging/README.md)
- [Gradient boosting](../gradient-boosting/README.md)
- [Alignment and responsible AI](../../deep-learning/alignment-and-responsible-ai/README.md)
