# Exercises: Conjugate Gradient and Trust Region

Ten problems, easy to harder. Do the first nine on paper (use a calculator or the [notebook](../notebook.ipynb) only to check), then do the last one in code. Worked answers are in [solutions.md](solutions.md). Give each problem a real attempt before you open them.

Back to the [topic](../README.md).

## Quadratics and conjugacy

**1. The quadratic form.** Let $`A = \begin{pmatrix}3&1\\1&2\end{pmatrix}`$, $\mathbf{b} = (1, -1)$, and $f(\mathbf{x}) = \frac12\mathbf{x}^\top A\mathbf{x} - \mathbf{b}^\top\mathbf{x}$. (a) Write $f(x, y)$ out in full and compute its gradient. (b) Show that $A$ is positive definite using its eigenvalues. (c) Find the minimiser by solving $A\mathbf{x} = \mathbf{b}$. (d) At $`\mathbf{x}_0 = (1, 1)`$ compute the residual $`\mathbf{r} = \mathbf{b} - A\mathbf{x}_0`$ and check that it equals $`-\nabla f(\mathbf{x}_0)`$.

**2. Are they conjugate?** Let $`A = \begin{pmatrix}4&2\\2&3\end{pmatrix}`$. (a) Check whether $\mathbf{u} = (1, 0)$ and $\mathbf{v} = (1, -2)$ are $A$-orthogonal. (b) Find a vector $\mathbf{w}$ that is conjugate to $(1, 1)$. Is it perpendicular to $(1, 1)$ in the ordinary sense? (c) Show that two eigenvectors of $A$ with different eigenvalues are conjugate.

## CG by hand

**3. One iteration.** Let $`A = \begin{pmatrix}2&1\\1&3\end{pmatrix}`$ and $\mathbf{b} = (1, 1)$. Starting from $`\mathbf{x}_0 = \mathbf{0}`$, compute $`\mathbf{r}_0`$, $`\mathbf{p}_0`$, $\alpha_0$, $`\mathbf{x}_1`$, and $`\mathbf{r}_1`$. Check that $`\mathbf{r}_1\cdot\mathbf{r}_0 = 0`$.

**4. The full run.** Let $`A = \begin{pmatrix}2&-1\\-1&2\end{pmatrix}`$ and $\mathbf{b} = (1, 0)$. Run conjugate gradient from $\mathbf{0}$ until the residual is zero, listing $\alpha_k$, $\beta_k$, $`\mathbf{p}_k`$, and $`\mathbf{x}_k`$ each time. Check that $`\mathbf{p}_0^\top A\mathbf{p}_1 = 0`$ and that the final $\mathbf{x}$ solves the system.

**5. Why at most $n$ steps.** (a) A $3\times3$ symmetric positive definite matrix has eigenvalues $2, 2, 7$. What is the largest number of CG steps needed in exact arithmetic, and why? (b) In your own words, explain why exact line searches along $n$ conjugate directions reach the minimum of an $n$-variable quadratic. Mention what happens to the cross terms.

## Speed and preconditioning

**6. Rates for $\kappa = 100$.** (a) Compute the per-step factors $\frac{\kappa-1}{\kappa+1}$ for steepest descent and $\frac{\sqrt\kappa-1}{\sqrt\kappa+1}$ for CG. (b) Using the bound $`\lVert\mathbf{e}_k\rVert_A \le 2\,(\text{factor})^k\lVert\mathbf{e}_0\rVert_A`$ for CG and $(\text{factor})^k$ for steepest descent, how many steps guarantee that the error is reduced by a factor of $10^6$? (c) Repeat for $\kappa = 10^4$ and say how the step counts scale with $\kappa$.

**7. A Jacobi preconditioner.** Let $`A = \begin{pmatrix}400&2\\2&1\end{pmatrix}`$. (a) Estimate its condition number. (b) Form $D^{-1/2}AD^{-1/2}$ with $D = \operatorname{diag}(A)$ and compute the new condition number. (c) Compare the CG convergence factors before and after, and say why the diagonal is a cheap preconditioner.

## Trust regions

**8. Compute $\rho$ and update the radius.** Use the rules: shrink to $\Delta/4$ if $\rho < 1/4$; double if $\rho > 3/4$ and $\lVert\mathbf{p}\rVert = \Delta$; accept the step if $\rho > 0.1$. For each case give $\rho$, whether the step is accepted, and the new radius.

| | $f(\mathbf{x})$ | $f(\mathbf{x} + \mathbf{p})$ | predicted drop | $\lVert\mathbf{p}\rVert$ | $\Delta$ |
|---|---|---|---|---|---|
| (a) | $10$ | $7$ | $8$ | $2$ | $2$ |
| (b) | $10$ | $9.9$ | $4$ | $1$ | $1$ |
| (c) | $10$ | $2$ | $7.6$ | $1.5$ | $1.5$ |
| (d) | $10$ | $2$ | $7.6$ | $0.6$ | $1.5$ |

**9. Cauchy point and dogleg.** The model has $\mathbf{g} = (6, -6)$ and $`B = \begin{pmatrix}2&0\\0&6\end{pmatrix}`$. (a) Compute $\mathbf{p}^U$ and the Newton point $\mathbf{p}^B$. (b) Find the Cauchy point for $\Delta = 1$ and for $\Delta = 3$. (c) Find the dogleg step for $\Delta = 2.5$. (d) For $`B = \begin{pmatrix}2&0\\0&-1\end{pmatrix}`$ and $\mathbf{g} = (1, 2)$, find the Cauchy point for $\Delta = 1$ and explain why the usual formula for $\mathbf{p}^U$ cannot be used.

## Code

**10. CG from scratch.** (a) Write `cg(matvec, b, tol)` that touches the matrix only through `matvec` and returns the solution and the list of residual norms. (b) Test it on the tridiagonal matrix with $2$ on the diagonal and $-1$ next to it, size $n = 200$, with a right-hand side of ones: compare with `np.linalg.solve` using `np.allclose`, and report the number of iterations against $n$. (c) Store the first $10$ residuals as columns of a matrix $R$ and show that $R^\top R$ is nearly diagonal. (d) Add a `precond` argument (a function applying $M^{-1}$), and run it with a Jacobi preconditioner on $S A S$, where $S$ is a diagonal matrix with entries from $1$ to $30$ spaced evenly. Compare the iteration counts.
