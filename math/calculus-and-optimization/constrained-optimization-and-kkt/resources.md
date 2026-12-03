# Resources: Constrained Optimization and KKT

Titles, authors, chapter pointers, and free links only. Items marked *(library)* are good books that are not free to download; borrow or buy them if you can.

## Read

| Source | Where to look | Covers |
|---|---|---|
| Deisenroth, Faisal & Ong, *Mathematics for Machine Learning* ([free PDF](https://mml-book.com)) | Ch. 7 (Continuous Optimization): 7.2 Constrained Optimization and Lagrange Multipliers; 7.3 Convex Optimization | Sections 1 to 6 of this page, in a short and mathematical style |
| Same book ([free PDF](https://mml-book.com)) | Ch. 12 (Classification with Support Vector Machines): 12.2 Primal Support Vector Machine; 12.3 Dual Support Vector Machine | The hard-margin problem, its Lagrangian, and its dual, as used in the AI/ML section |
| Boyd & Vandenberghe, *Convex Optimization* ([free PDF](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf), [book page](https://web.stanford.edu/~boyd/cvxbook/)) | Ch. 2 (Convex sets): 2.1 Affine and convex sets; Ch. 3 (Convex functions): 3.1 Basic properties and examples | Section 2, with many more examples of convex sets and functions |
| Same book ([free PDF](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf)) | Ch. 5 (Duality): 5.1 The Lagrange dual function; 5.2 The Lagrange dual problem; 5.5 Optimality conditions; 5.6 Perturbation and sensitivity analysis | Sections 3 to 5: weak and strong duality, the KKT conditions, and the multiplier as a sensitivity |
| Same book ([free PDF](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf)) | Ch. 11 (Interior-point methods): 11.2 Logarithmic barrier function and central path; 11.3 The barrier method | The barrier idea of section 6, with the full algorithm |
| Aggarwal, *Linear Algebra and Optimization for Machine Learning* *(library)* | Ch. 6 (Constrained Optimization and Duality): 6.2 Primal Gradient Descent Methods (including 6.2.2.1 The Special Case of Box Constraints); 6.4 Lagrangian Relaxation and Duality (including 6.4.1 Kuhn-Tucker Optimality Conditions and 6.4.3 Application: Formulating the SVM Dual); 6.5 Penalty-Based and Primal-Dual Methods (including 6.5.3 Barrier and Interior Point Methods); 6.6 Norm-Constrained Optimization | Projected gradient, KKT, the SVM dual, penalty and barrier methods, and norm constraints |
| Same book *(library)* | Ch. 4 (Optimization Basics: A Machine Learning View): 4.3 Convex Objective Functions | The convexity test of section 2 |
| Hass, Heil & Weir (based on the work of George B. Thomas, Jr.), *Thomas' Calculus: Early Transcendentals*, 13th ed. *(library)* | Ch. 14: 14.8 Lagrange Multipliers | Section 3 with more worked geometry problems and exercises |
| Klein, *Lagrange Multipliers without Permanent Scarring* ([free PDF](http://www.cs.berkeley.edu/~klein/papers/lagrange-multipliers.pdf)) | The whole short tutorial | An intuition-first walk through multipliers, for readers who want a second explanation of sections 3 and 4 |

## Watch and explore

- Boyd, *Convex Optimization I* (EE364A) lectures <https://see.stanford.edu/Course/EE364A>, with the course page and lecture slides at <https://web.stanford.edu/class/ee364a/>. The lectures on convex sets, convex functions, and duality go with sections 2, 4, and 5.
- Khan Academy, the constrained optimization lessons on Lagrange multipliers with a single constraint <https://www.khanacademy.org/math/multivariable-calculus/applications-of-multivariable-derivatives/constrained-optimization/a/lagrange-multipliers-single-constraint> and with multiple constraints <https://www.khanacademy.org/math/multivariable-calculus/applications-of-multivariable-derivatives/constrained-optimization/a/lagrange-multipliers-multiple-constraints>. Extra practice for section 3.

## Try

- SciPy documentation: `scipy.optimize.minimize` <https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html>, with its method pages for `SLSQP` <https://docs.scipy.org/doc/scipy/reference/optimize.minimize-slsqp.html> and `trust-constr` <https://docs.scipy.org/doc/scipy/reference/optimize.minimize-trustconstr.html>. Check how each one describes constraints and bounds.
- SciPy constraint objects: `LinearConstraint` <https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.LinearConstraint.html>, `NonlinearConstraint` <https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.NonlinearConstraint.html>, and `Bounds` <https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.Bounds.html>. Also `scipy.optimize.minimize_scalar` <https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize_scalar.html>, used for the one-variable checks.
- scikit-learn documentation: Support Vector Machines <https://scikit-learn.org/stable/modules/svm.html> and `sklearn.svm.SVC` <https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html>. The library version of the margin problem you solve by hand here.
- NumPy documentation: `numpy.clip` <https://numpy.org/doc/stable/reference/generated/numpy.clip.html>, the projection onto a box, `numpy.linalg.lstsq` <https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html>, used to recover multipliers, `numpy.linalg.eigvalsh` <https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigvalsh.html>, for the Hessian test, and `numpy.isclose` <https://numpy.org/doc/stable/reference/generated/numpy.isclose.html> with `numpy.allclose` <https://numpy.org/doc/stable/reference/generated/numpy.allclose.html>.
- SymPy documentation: the solvers module <https://docs.sympy.org/latest/modules/solvers/solvers.html>, which holds `solve`, used to solve the Lagrange systems exactly.

## Where this topic is used later

- [Applications and project](../applications-and-project/README.md)
- [Support vector machines](../../../machine-learning/support-vector-machines/README.md)
- [Regularization and hyperparameter tuning](../../../machine-learning/regularization-and-hyperparameter-tuning/README.md)
- [Probability distributions](../../probability-and-statistics/probability-distributions/README.md)
