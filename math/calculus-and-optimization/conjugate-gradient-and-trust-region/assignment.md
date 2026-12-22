# Assignment: Solve It Two Ways

You will solve a large sparse system with conjugate gradient, with and without a diagonal preconditioner, and count iterations and matrix-vector products. Then you will minimise a test function with a trust-region method that you write yourself, compare it with SciPy, and explain what you see in a few sentences. It takes about 60-90 minutes and needs NumPy, SciPy, SymPy, and Matplotlib. Back to the [topic](README.md).

## Part A: a resistor grid

The numbers are invented for this exercise. A square grid of $40 \times 40$ nodes is joined by wires with conductances between $1$ and $100$. Each node also leaks a little to the ground, and each node's unknown is measured in its own units, which rescales its row and column. The result is a sparse, symmetric positive definite matrix $A$ with $n = 1600$ unknowns, and we want $\mathbf{x}$ with $A\mathbf{x} = \mathbf{b}$.

```python
import numpy as np
import scipy.sparse as sp

m = 40
rng = np.random.default_rng(7)
c_h = 10 ** rng.uniform(0, 2, size=(m, m - 1))            # conductance of each horizontal wire
c_v = 10 ** rng.uniform(0, 2, size=(m - 1, m))            # and of each vertical wire
idx = np.arange(m * m).reshape(m, m)
rows = np.concatenate([idx[:, :-1].ravel(), idx[:-1, :].ravel()])
cols = np.concatenate([idx[:, 1:].ravel(), idx[1:, :].ravel()])
vals = np.concatenate([c_h.ravel(), c_v.ravel()])
W = sp.coo_matrix((vals, (rows, cols)), shape=(m * m, m * m))
W = W + W.T
L = sp.diags(np.asarray(W.sum(axis=1)).ravel() + 0.1) - W   # graph Laplacian plus a small leak
S = sp.diags(10 ** rng.uniform(0, 1.5, size=m * m))         # per-node units
A = (S @ L @ S).tocsr()
A = ((A + A.T) / 2).tocsr()
b = rng.normal(size=m * m)
```

### Tasks

1. **Check the matrix.** Confirm that `A` is symmetric, and compute its eigenvalues with `np.linalg.eigvalsh(A.toarray())` to confirm that it is positive definite. Report the condition number $\kappa$, the number of stored entries (`A.nnz`), and how many a dense matrix would store.
2. **Write CG.** Write `cg(matvec, b, tol, precond=None)` from scratch. It must use $A$ only through `matvec`, stop when $\lVert\mathbf{r}\rVert \le \text{tol}\cdot\lVert\mathbf{b}\rVert$, count calls to `matvec`, and return the solution and the list of residual norms. The preconditioner is a function applying $M^{-1}$.
3. **Solve it twice.** With `tol = 1e-8`, solve with no preconditioner and with the Jacobi preconditioner $M = \operatorname{diag}(A)$. Report iterations, matrix-vector products, and the final relative residual of each. Compare both answers with `scipy.sparse.linalg.spsolve` and with `scipy.sparse.linalg.cg`, using `np.allclose`.
4. **Plot.** Draw the relative residual norm against the iteration (log scale) for both runs on one figure.
5. **Predict.** The lesson's bound suggests about $`\tfrac12\sqrt\kappa\,\ln(2/\varepsilon)`$ iterations to shrink the error by $\varepsilon$. Compute it for $\varepsilon = 10^{-8}$, with $\kappa$ of $A$ and with $\kappa$ of the scaled matrix $D^{-1/2}AD^{-1/2}$, $D = \operatorname{diag}(A)$. Compare with your measured counts.

## Part B: a test function with four valleys

Himmelblau's function is $f(x, y) = (x^2 + y - 11)^2 + (x + y^2 - 7)^2$. It has four minima, so where you start decides where you end. Its Hessian is indefinite in some regions, which is where a trust region helps.

### Tasks

6. **Derivatives.** Use SymPy to get the gradient and the Hessian, and turn them into NumPy functions with `sp.lambdify`. Check the gradient against a centered finite difference with `np.allclose`. Print the eigenvalues of the Hessian at the starts $(0, 0)$, $(-1, 1)$, and $(4, 4)$.
7. **Trust region.** Write `trust_region(f, grad, hess, x0)` with these rules: shrink the radius to a quarter if $\rho < 1/4$; double it if $\rho > 3/4$ and the step touched the boundary; accept the step if $\rho > 0.1$. Take the dogleg step when the Hessian is positive definite (check its eigenvalues) and the Cauchy point otherwise. Start with $\Delta = 1$ and stop when $\lVert\nabla f\rVert < 10^{-8}$.
8. **Run it.** Run from the three starts. For each, report the minimiser found, the number of iterations, and the number of rejected steps. Draw the paths on the contours of $f$, and the radius history for one run with the rejected steps marked.
9. **Compare.** Run `scipy.optimize.minimize` with `method="trust-exact"` (needs the Hessian) and `method="CG"` (gradients only) from the same starts. Report iterations and function evaluations, and whether they reach the same minimum as yours.
10. **Explain.** In 5-8 sentences: how the iteration counts and the cost per iteration compare for CG (Part A) with and without preconditioning, how well the bound predicted them, which minimum each start reached, and what the Cauchy-point fallback did at the starts where the Hessian was not positive definite.

## What to hand in

A short notebook or script that runs top to bottom, with the two figures, the counts, your written answer to task 10, and a line each on the comparisons in tasks 3 and 5. Quote patterns more than exact numbers, because the counts depend on your tolerances.

## Stretch (optional)

Replace the dogleg and Cauchy fallback by Steihaug-CG, which handles indefinite Hessians directly, and compare the iteration counts. Then replace the exact Hessian by finite-difference Hessian-vector products (so the matrix is never formed), the idea behind Hessian-free optimisation.
