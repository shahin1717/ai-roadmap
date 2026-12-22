# Assignment: Three Optimisers, Two Problems

You will write three optimisers from scratch (gradient descent, damped Newton, and BFGS, all with a backtracking line search), run them on the Rosenbrock function and on a small logistic-regression loss, and measure iterations, function evaluations, and wall time. Then you check your answers against SciPy and explain the trade-off in a few sentences. It takes about 60-90 minutes and needs NumPy, SciPy, and Matplotlib. Back to the [topic](README.md).

## The two problems

The numbers are invented for this exercise. Problem A is the Rosenbrock function $f(x, y) = (1 - x)^2 + 100(y - x^2)^2$ from the start $(-1.2, 1)$. Problem B is a regularised logistic regression on synthetic data with four features (the last one strongly correlated with the first) and an intercept:

```python
import numpy as np

rng = np.random.default_rng(7)
n = 300
X = rng.normal(size=(n, 4))
X[:, 3] = 0.9 * X[:, 0] + 0.1 * rng.normal(size=n)            # a correlated feature
w_true, b_true = np.array([1.5, -2.0, 0.5, 1.0]), 0.3
y = (rng.uniform(size=n) < 1 / (1 + np.exp(-(X @ w_true + b_true)))).astype(float)
X1 = np.column_stack([X, np.ones(n)])                         # the last column is the intercept
lam = 0.01                                                    # a small L2 penalty on all five parameters
```

The loss is $L(\mathbf{w}) = \frac1n\sum_i\bigl[\ln(1 + e^{z_i}) - y_iz_i\bigr] + \frac\lambda2\lVert\mathbf{w}\rVert^2$ with $\mathbf{z} = X_1\mathbf{w}$. Start from $\mathbf{w} = \mathbf{0}$.

## Tasks

1. **Derivatives.** For problem B write `loss(w)`, `grad(w)`, and `hess(w)`. The gradient is $\frac1nX_1^\top(\mathbf{p} - \mathbf{y}) + \lambda\mathbf{w}$ and the Hessian is $\frac1nX_1^\top WX_1 + \lambda I$ with $W = \operatorname{diag}\bigl(p_i(1 - p_i)\bigr)$ and $\mathbf{p} = \sigma(\mathbf{z})$. Check `grad` against a centered finite difference and `hess` against a finite difference of `grad`, with `np.allclose`. For problem A write the three functions by hand and check them the same way.
2. **Line search.** Write `backtracking(f, x, fx, g, d)` with the Armijo condition ($c_1 = 10^{-4}$, shrink factor $\tfrac12$). Count function evaluations by wrapping `f` in a small class or closure that increments a counter.
3. **Three optimisers.** Write `gradient_descent`, `newton`, and `bfgs`, each taking `f`, `grad` (and `hess` for Newton) and a start, and each stopping when $\lVert\nabla f\rVert < 10^{-6}$ or after an iteration cap. In `newton`, make the Hessian safe: add $\mu I$, doubling $\mu$ from $10^{-3}$, until `np.linalg.cholesky` succeeds. In `bfgs`, start from $C = I$ and skip the update when $\mathbf{s}^\top\mathbf{y} \le 10^{-10}$. Return the whole path of gradient norms.
4. **Run and measure.** For each problem and each method, record the number of iterations, the number of function evaluations, and the wall time (use `time.perf_counter` and take the best of five runs). Put the results in two small tables. Gradient descent may need thousands of iterations on problem A, so allow a cap of $`50\,000`$.
5. **Check.** Run `scipy.optimize.minimize(..., method="BFGS", jac=grad)` on both problems and confirm that all three of your solutions agree with it (use `np.allclose` with `atol=1e-3`). Report SciPy's iteration count next to yours.
6. **Plot.** For each problem draw the gradient norm against the iteration on a log scale, one line per method. Label the axes and check that the legend does not hide a curve.
7. **Explain.** In 5-8 sentences: how do the three methods rank by iterations, and how by time per iteration? Which wins on wall time for each problem, and why does the answer for a model with $10^6$ parameters differ from your tables? What did the condition number of problem B's Hessian (use `np.linalg.cond`) have to do with gradient descent's count?

## What to hand in

A short notebook or script that runs top to bottom with the tables, the plots, and your written explanation. Quote patterns more than exact numbers, because counts and times depend on your machine and your stopping rules.

## Stretch (optional)

Implement L-BFGS with the two-loop recursion and $m = 5$, run it on problem B, and compare its iteration count with BFGS. Then repeat problem A from the start $(-1.2, 1)$ with Newton's method without line search (full steps) and say when it helps and when it hurts. Finally, try problem B again without the penalty ($\lambda = 0$) on a version of the data whose classes are perfectly separable, and describe what happens to the weights.
