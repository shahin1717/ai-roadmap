# Exercises: Newton and Quasi Newton Methods

Ten problems, easy to harder. Do the first nine on paper (use a calculator or the [notebook](../notebook.ipynb) only to check), then do the last one in code. Worked answers are in [solutions.md](solutions.md). Give each problem a real attempt before you open them.

Back to the [topic](../README.md).

## Newton's method in one variable

**1. Roots by hand.** Use Newton's method on $g(x) = x^2 - 7$ to approximate $\sqrt7$. (a) Starting from $x_0 = 3$, compute $x_1$ and $x_2$. (b) Compare each with $\sqrt7 = 2.6457513\ldots$ and say what happens to the error from step to step. (c) What goes wrong if you start at $x_0 = 0$?

**2. A minimisation step.** Let $f(x) = x^2 + 4/x$ for $x > 0$. (a) Write $f'$ and $f''$. (b) From $x_0 = 1$ compute two Newton steps. (c) The exact minimiser solves $f'(x) = 0$, so $x^3 = 2$. How close is $x_2$?

**3. Newton chooses a maximum.** Let $f(x) = x^4 - 2x^2$, which has minima at $\pm1$ and a local maximum at $0$. (a) Compute two Newton steps from $x_0 = 0.2$. (b) Where are the iterates heading, and what is $f''$ there? (c) Suggest a simple rule that would have prevented this.

## Newton's method in many variables

**4. One 2D step.** Let $f(x, y) = x^2 + xy + y^2 + \tfrac14y^4$. (a) Compute $\nabla f$ and the Hessian at $(1, 1)$. (b) Solve $H\mathbf{d} = -\nabla f$ by elimination, without computing $H^{-1}$. (c) Check that $H$ is positive definite, and compare $f$ before and after the step.

**5. Why one step is enough.** Let $f(\mathbf{x}) = \frac12\mathbf{x}^\top A\mathbf{x} - \mathbf{b}^\top\mathbf{x}$ with $`A = \begin{pmatrix}3&1\\1&2\end{pmatrix}`$ and $\mathbf{b} = (1, 1)$. (a) Do one Newton step from $(5, -7)$. (b) Show that the result is the same for every starting point. (c) The function $\frac12(x^2 + 100y^2)$ has condition number $100$. How many steps does Newton need from any start, and about how many does gradient descent with the best constant step need to shrink the distance $1000$ times?

## Line search

**6. Backtracking and Wolfe by hand.** Let $f = \frac12(x^2 + 4y^2)$ at $(4, 1)$ with the direction $\mathbf{d} = (-4, -4)$. (a) Use $c_1 = 0.1$ and $\tau = 0.5$. Which step length does backtracking accept, starting from $\alpha = 1$? (b) Find the exact line-search step. (c) With $c_2 = 0.9$, does the step $\alpha = 0.5$ satisfy the curvature condition? Does $\alpha = 0.01$ (which passes the Armijo test)?

## Quasi-Newton methods

**7. Secant steps.** (a) Do two secant steps for $g(x) = x^3 - x - 1$ from $x_0 = 1$ and $x_1 = 2$. (b) To minimise $f(x) = \frac14x^4 - x$, apply the secant method to $f'(x) = x^3 - 1$ from $x_0 = 2$ and $x_1 = 1.5$ and compute $x_2$. What replaces $f''$?

**8. The curvature condition and a BFGS update.** (a) For $\mathbf{s} = (1, 2)$, decide whether $\mathbf{y} = (2, 3)$ and $\mathbf{y} = (-1, 0)$ satisfy $\mathbf{s}^\top\mathbf{y} > 0$. (b) For the good pair and $C_0 = I$, compute $C_1$ from the BFGS update by hand. (c) Verify the secant equation $C_1\mathbf{y} = \mathbf{s}$ and that $C_1$ is positive definite.

## Judgement

**9. Cost for a million parameters.** A model has $n = 10^6$ parameters stored in double precision ($8$ bytes each). (a) How much memory does a Hessian need? A BFGS inverse-Hessian matrix? L-BFGS with $m = 10$ stored pairs? (b) A Newton step needs about $n^3$ operations to solve. At $10^{12}$ operations per second, how long is that? (c) A gradient costs about $10^8$ operations for one pass over a dataset. How many gradient steps fit in the time of one Newton step?

## Code

**10. Race on a stretched quadratic.** Build $f(\mathbf{x}) = \frac12\mathbf{x}^\top A\mathbf{x}$ in $n = 50$ dimensions, where $A = Q\operatorname{diag}(\lambda)Q^\top$ for a random orthogonal $Q$ and eigenvalues $\lambda$ spaced on a log scale from $1$ to $1000$ (so $\kappa = 1000$). Start at $`\mathbf{x}_0 = (1, \dots, 1)`$. (a) Count the steps gradient descent with the best constant step needs to shrink $\lVert\mathbf{x}\rVert$ by $10^6$. (b) Do one Newton step, using `np.linalg.solve`, and check that it lands on the minimum with `np.allclose`. (c) Run `scipy.optimize.minimize` with `method="BFGS"` and with `method="L-BFGS-B"`, passing the gradient, and report their iteration counts. (d) Write two sentences on what the counts say about curvature information.
