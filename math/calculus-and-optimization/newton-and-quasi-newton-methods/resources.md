# Resources: Newton and Quasi Newton Methods

Titles, authors, chapter pointers, and free links only. Items marked *(library)* are good books that are not free to download; borrow or buy them if you can.

## Read

| Source | Where to look | Covers |
|---|---|---|
| Boyd & Vandenberghe, *Convex Optimization* ([free PDF](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf), [book page](https://web.stanford.edu/~boyd/cvxbook/)) | Ch. 9 (Unconstrained minimization): 9.2 Descent methods (with its backtracking line search), 9.3 Gradient descent method, 9.5 Newton's method | Sections 4 to 7 of this page: the Newton step, line search, and a convergence analysis with worked examples |
| Aggarwal, *Linear Algebra and Optimization for Machine Learning* *(library)* | Ch. 5 (Advanced Optimization Solutions): 5.4 The Newton Method (5.4.1 The Basic Form of the Newton Method; 5.4.2 Importance of Line Search for Non-quadratic Functions; 5.4.3 Example: Newton Method in the Quadratic Bowl; 5.4.4 Example: Newton Method in a Non-quadratic Function); 5.5 Newton Methods in Machine Learning (5.5.3 Newton Method for Logistic Regression); 5.6 Newton Method: Challenges and Solutions (5.6.1 Singular and Indefinite Hessian; 5.6.2 The Saddle-Point Problem); 5.7 Computationally Efficient Variations of Newton Method (5.7.2 Quasi-Newton Methods and BFGS) | Sections 4 to 6 and 8 to 10, and the logistic-regression example |
| Same book *(library)* | Ch. 4 (Optimization Basics: A Machine Learning View): 4.4.3 Line Search (4.4.3.3 Armijo Rule) | Section 7: choosing the step length |
| Deisenroth, Faisal & Ong, *Mathematics for Machine Learning* ([free PDF](https://mml-book.com)) | Ch. 7 (Continuous Optimization): 7.4 Further Reading | A short note on why first-order methods have limits, with pointers to Newton-type and quasi-Newton methods such as L-BFGS |
| Hass, Heil & Weir (based on the work of George B. Thomas, Jr.), *Thomas' Calculus: Early Transcendentals*, 13th ed. *(library)* | Ch. 4: 4.7 Newton's Method | Section 1: Newton's method for roots, with more examples and a discussion of when it fails |
| Strang, *Linear Algebra and Learning from Data* *(library)* | Part VI (Optimization): VI.1 Minimum Problems: Convexity and Newton's Method | Sections 2 and 4, written for people who know linear algebra |
| Nocedal & Wright, *Numerical Optimization* ([book page](https://link.springer.com/book/10.1007/978-0-387-40065-5)) *(library)* | The chapters on line search methods (Wolfe conditions), quasi-Newton methods (BFGS), and large-scale methods (L-BFGS); see the contents on the book page | The standard reference for sections 7 to 10, at a higher level |

## Watch and explore

- 3Blue1Brown, *Newton's Fractal (which Newton knew nothing about)* <https://www.3blue1brown.com/lessons/newtons-fractal>. A visual story about Newton's method for roots of polynomials, and how strongly the starting point decides where it ends up (section 3).
- Paul's Online Math Notes, *Calculus I: Newton's Method* <https://tutorial.math.lamar.edu/Classes/CalcI/NewtonsMethod.aspx>. Short worked examples of the root-finding formula in section 1.

## Go further

- Martens & Grosse, *Optimizing Neural Networks with Kronecker-factored Approximate Curvature* (K-FAC) <https://arxiv.org/abs/1503.05671>, and Gupta, Koren & Singer, *Shampoo: Preconditioned Stochastic Tensor Optimization* <https://arxiv.org/abs/1802.09568>. Two research papers on cheap curvature for deep networks, mentioned in the AI/ML section. They are advanced reading.

## Try

- SciPy documentation: `scipy.optimize.minimize` <https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html>, with the method pages for BFGS <https://docs.scipy.org/doc/scipy/reference/optimize.minimize-bfgs.html> and L-BFGS-B <https://docs.scipy.org/doc/scipy/reference/optimize.minimize-lbfgsb.html>; `scipy.optimize.line_search` <https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.line_search.html>, a library line search for the Wolfe conditions; and `scipy.optimize.rosen` <https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.rosen.html>, the Rosenbrock test function.
- scikit-learn documentation: `LogisticRegression` <https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html>, whose `solver` option lists `lbfgs` and the other solvers, and the user guide on linear models <https://scikit-learn.org/stable/modules/linear_model.html>.
- NumPy documentation: `numpy.linalg.solve` <https://numpy.org/doc/stable/reference/generated/numpy.linalg.solve.html> and `numpy.isclose` <https://numpy.org/doc/stable/reference/generated/numpy.isclose.html>.

## Where this topic is used later

- [Conjugate gradient and trust region](../conjugate-gradient-and-trust-region/README.md)
- [Constrained optimization and KKT](../constrained-optimization-and-kkt/README.md)
- [Logistic regression and naive Bayes](../../../machine-learning/logistic-regression-and-naive-bayes/README.md)
- [Optimization (deep learning)](../../../deep-learning/optimization/README.md)
