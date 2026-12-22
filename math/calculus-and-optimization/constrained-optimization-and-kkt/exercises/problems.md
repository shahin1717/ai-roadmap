# Exercises: Constrained Optimization and KKT

Ten problems, easy to harder. Do the first nine on paper (use a calculator or the [notebook](../notebook.ipynb) only to check), then do the last one in code. Worked answers are in [solutions.md](solutions.md). Give each problem a real attempt before you open them.

Back to the [topic](../README.md).

## Constraints, convexity, and projection

**1. Feasible set and active constraints.** A problem has the rules $x + y \le 4$, $x \le 3$, $x \ge 0$, and $y \ge 0$. (a) Write them as $g_j(\mathbf{x}) \le 0$. (b) For each of the points $(1, 1)$, $(3, 1)$, $(0, 4)$, $(3, 2)$, and $(4, 0)$, say whether it is feasible and which constraints are active. (c) The feasible region is a four-sided polygon. Evaluate $3x + y$ at its four corners and say which corner maximises it.

**2. Is it convex?** Use the Hessian test. (a) $f(x, y) = x^2 + 3xy + y^2$. (b) $f(x, y) = 2x^2 + 2xy + y^2$. (c) $f(x, y) = x^4 + e^y$. (d) Is the set $`\{(x, y) : y \ge x^2\}`$ convex? Is $`\{(x, y) : y \le x^2\}`$?

**3. Projected gradient by hand.** Let $f(x, y) = (x - 4)^2 + (y + 1)^2$ and constrain $(x, y)$ to the disc $x^2 + y^2 \le 4$. Start at $(1, 1)$ with $\eta = 0.25$ and use the projection $\Pi(\mathbf{z}) = \mathbf{z}\cdot\min(1, 2/\lVert\mathbf{z}\rVert)$. (a) Compute the first two iterates. (b) Where do the iterates end up? (Hint: for this $f$, the answer is the point of the disc nearest to $(4, -1)$.)

## Lagrange multipliers

**4. Two variables.** Maximise $x + 2y$ subject to $x^2 + y^2 = 5$. Find all critical points of the Lagrangian and their values. Which one is the maximum, and what is $\lambda$ there?

**5. A shadow price.** You have $P$ metres of fence for a rectangle with sides $x$ and $y$, so $2x + 2y = P$, and you want the largest area $xy$. (a) For $P = 40$ find the best rectangle and $\lambda$ (use $`L = xy + \lambda(2x + 2y - P)`$). (b) Say in words what $\lambda$ tells the farmer. (c) Predict the best area for $P = 41$ from $\lambda$, then compute it exactly.

**6. Three variables.** Minimise $x^2 + 2y^2 + 3z^2$ subject to $x + y + z = 1$. Find the point, $\lambda$, and the minimum value. Then predict the minimum value if the right-hand side $1$ is changed to $1.1$, and compare with the exact value.

## KKT and duality

**7. KKT by cases.** Minimise $(x - 3)^2 + (y - 1)^2$ subject to (a) $x + y \le 2$; (b) $x + y \le 5$; (c) $x + y \le 2$ and $y \ge 0.5$. In each, decide which constraints are active, solve, and check that all four KKT conditions hold. Give the multipliers.

**8. Reading multipliers.** A solver reports an optimum of a problem with three constraints $g_1, g_2, g_3 \le 0$, with values $\mathbf{g}(\mathbf{x}^\star) = (-0.5, 0, -2)$ and multipliers $\boldsymbol\mu = (0, 3, 0)$. (a) Which constraints are active? (b) Which could you delete without changing the solution? (c) Estimate how the optimal value changes if the second rule is loosened to $g_2 \le 0.1$. (d) Someone claims a solution has $\mu_1 = 2$ and $g_1 = -0.5$. Why is that impossible? (e) A hard-margin SVM on five points with labels $y = (1, 1, -1, -1, 1)$ has multipliers $\boldsymbol\alpha = (0, 0.5, 0, 0.5, 0)$. Which points are support vectors, what do you know about the margin of the other three, and does $\sum_i\alpha_i y_i = 0$ hold?

**9. A small dual.** Minimise $x^2 + y^2$ subject to $x + y \ge 4$, that is, $g = 4 - x - y \le 0$. (a) Write the Lagrangian, minimise it over $x$ and $y$ for a fixed $\mu \ge 0$, and find the dual function $d(\mu)$. (b) Maximise $d$. (c) Solve the primal directly and compare the two optimal values. (d) Check weak duality at $\mu = 1$.

## Code

**10. Constrained optimisation with SciPy.** Minimise $f(x, y) = (x - 2)^2 + (y - 3)^2$ subject to $x + y \le 4$, $x - y \le 1$, $x \ge 0$, and $y \ge 0$. (a) Solve it with `scipy.optimize.minimize(method="SLSQP")`, remembering that SciPy's `"ineq"` means "$`\ge 0`$". (b) Find the active constraints and recover the multipliers by solving the stationarity equation over them with `np.linalg.lstsq`. (c) Check the KKT conditions with `np.isclose` or `np.allclose`. (d) Loosen $x + y \le 4$ to $x + y \le 4.1$ and compare the change in the best value with what the multiplier predicts. (e) Solve the problem again with a penalty method for $\rho = 10, 100, 1000$ (warm-start each solve) and print the violation of $x + y \le 4$ and the multiplier estimate $2\rho\max(0, g)$.
