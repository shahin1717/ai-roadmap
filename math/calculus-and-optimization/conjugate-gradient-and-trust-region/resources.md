# Resources: Conjugate Gradient and Trust Region

Titles, authors, chapter pointers, and free links only. Items marked *(library)* are good books that are not free to download; borrow or buy them if you can.

## Read

| Source | Where to look | Covers |
|---|---|---|
| Shewchuk, *An Introduction to the Conjugate Gradient Method Without the Agonizing Pain* ([free PDF](https://www.cs.cmu.edu/~quake-papers/painless-conjugate-gradient.pdf)) | 3. The Quadratic Form; 4. The Method of Steepest Descent; 7. The Method of Conjugate Directions; 8. The Method of Conjugate Gradients; 9. Convergence Analysis of Conjugate Gradients; 12. Preconditioning; 14. The Nonlinear Conjugate Gradient Method | Sections 1 to 5 of this page, drawn with many pictures: the bowl, steepest descent, conjugacy, convergence, preconditioning, and nonlinear CG |
| Aggarwal, *Linear Algebra and Optimization for Machine Learning* *(library)* | Ch. 5 (Advanced Optimization Solutions): 5.6 Newton Method: Challenges and Solutions (5.6.2 The Saddle-Point Problem; 5.6.3.1 Trust Region Method); 5.7 Computationally Efficient Variations of Newton Method (5.7.1 Conjugate Gradient Method) | Why Newton's method struggles with saddles, the trust-region idea, and conjugate gradient, in a machine learning setting |
| Nocedal & Wright, *Numerical Optimization*, 2nd ed. ([book page](https://link.springer.com/book/10.1007/978-0-387-40065-5)) *(library)* | The chapters on trust-region methods and on conjugate gradient methods | The standard reference for sections 5 to 8: the Cauchy point, the dogleg method, Steihaug's truncated CG, and nonlinear CG with Fletcher-Reeves and Polak-Ribiere. Advanced, with proofs |
| Strang, *Linear Algebra and Learning from Data* *(library)* | Part II, II.1 Numerical Linear Algebra | A short overview of iterative methods built on Krylov subspaces, including conjugate gradients, from a linear algebra point of view |
| Schulman, Levine, Moritz, Jordan & Abbeel, *Trust Region Policy Optimization* ([arXiv:1502.05477](https://arxiv.org/abs/1502.05477)) | The abstract and the section on the practical algorithm | A trust region applied to reinforcement learning policies |
| Schulman, Wolski, Dhariwal, Radford & Klimov, *Proximal Policy Optimization Algorithms* ([arXiv:1707.06347](https://arxiv.org/abs/1707.06347)) | The abstract and the clipped objective | The cheaper clipping cousin of TRPO |
| Martens, *Deep learning via Hessian-free optimization*, ICML 2010 ([PDF](https://icml.cc/Conferences/2010/papers/458.pdf)) | The sections on the Hessian-free method and on damping | CG applied to curvature-vector products for training deep networks |

## Try

- SciPy documentation: `scipy.sparse.linalg.cg` <https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.cg.html> (the `M` preconditioner and `callback` arguments), `scipy.sparse.linalg.LinearOperator` <https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.LinearOperator.html> for matrix-free solves, and `scipy.sparse.linalg.spsolve` <https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.spsolve.html> as a direct reference.
- SciPy documentation: `scipy.optimize.minimize` <https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html>, with the method pages for `CG` <https://docs.scipy.org/doc/scipy/reference/optimize.minimize-cg.html>, `dogleg` <https://docs.scipy.org/doc/scipy/reference/optimize.minimize-dogleg.html>, `trust-ncg` <https://docs.scipy.org/doc/scipy/reference/optimize.minimize-trustncg.html>, `trust-exact` <https://docs.scipy.org/doc/scipy/reference/optimize.minimize-trustexact.html>, and `trust-krylov` <https://docs.scipy.org/doc/scipy/reference/optimize.minimize-trustkrylov.html>. The tutorial <https://docs.scipy.org/doc/scipy/tutorial/optimize.html> has worked examples on the Rosenbrock function, including the trust-region methods.
- SciPy documentation: `scipy.optimize.line_search` <https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.line_search.html> (the Wolfe line search used in the notebook's nonlinear CG) and `scipy.optimize.rosen` <https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.rosen.html>.
- NumPy documentation: `numpy.linalg.solve` <https://numpy.org/doc/stable/reference/generated/numpy.linalg.solve.html>, `numpy.linalg.cond` <https://numpy.org/doc/stable/reference/generated/numpy.linalg.cond.html>, `numpy.linalg.eigvalsh` <https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigvalsh.html>, and `numpy.allclose` <https://numpy.org/doc/stable/reference/generated/numpy.allclose.html>.
- SymPy documentation: the matrices reference for `hessian` <https://docs.sympy.org/latest/modules/matrices/matrices.html>, used in the assignment.
- Matplotlib documentation: `contour` <https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.contour.html>, for the contour plots in the notebook.

## Where this topic is used later

- [Constrained optimization and KKT](../constrained-optimization-and-kkt/README.md)
- [Applications and project](../applications-and-project/README.md)
- [Optimization](../../../deep-learning/optimization/README.md)
