# Assignment: Split a Budget, Then Draw a Margin

You will split a fixed budget across five channels so that the total return is as large as possible. You solve a small version by hand with the KKT conditions, then the full version with a projected gradient method and a penalty method that you write yourself, and check both against `scipy.optimize.minimize`. In the second part you fit a hard-margin support vector machine to invented points and read the support vectors off the multipliers. It takes about 60-90 minutes and needs NumPy, SciPy, and Matplotlib. Back to the [topic](README.md).

## Part A: a budget with diminishing returns

The numbers are invented for this exercise. Channel $i$ turns an amount $x_i$ of budget into a return of $a_i\ln(1 + x_i)$, so each extra unit helps less than the one before. The total budget is $B$ and no channel can get a negative amount. We minimise the negative total return:

$$\min_{\mathbf{x}}\ f(\mathbf{x}) = -\sum_i a_i\ln(1 + x_i) \quad\text{subject to}\quad \sum_i x_i = B, \quad x_i \ge 0.$$

```python
import numpy as np

a = np.array([5.0, 3.5, 2.0, 1.0, 0.6])      # how productive each channel is
B = 6.0                                      # total budget
f = lambda x, a: -np.sum(a * np.log1p(x))
grad = lambda x: -a / (1 + x)                # gradient of f for the five-channel problem


def project_simplex(v, B=1.0):
    # Nearest point to v with all entries >= 0 that sum to B (sorting method).
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - B
    k = np.arange(1, len(v) + 1)
    r = np.nonzero(u - css / k > 0)[0][-1]
    return np.maximum(v - css[r] / (r + 1), 0)
```

### Tasks

1. **By hand, a small case.** Take three channels with $\mathbf{a} = (4, 2, 1)$ and $B = 3$. Write the Lagrangian with a multiplier $\lambda$ for the budget rule and $\nu_i \ge 0$ for the rules $-x_i \le 0$. Show that stationarity gives $-a_i/(1 + x_i) + \lambda - \nu_i = 0$, so a channel with $x_i > 0$ has $1 + x_i = a_i/\lambda$, and a channel with $x_i = 0$ needs $a_i \le \lambda$. Then check the active-set cases: first assume all three channels get money, see what goes wrong, then assume the weakest gets nothing. Give $\mathbf{x}$, $\lambda$, and the $\nu_i$.
2. **Check it.** Solve the same three-channel problem with `scipy.optimize.minimize(method="SLSQP")`, with `bounds` for $x_i \ge 0$ and an `"eq"` constraint for the budget, and compare with your hand answer using `np.allclose`.
3. **Projected gradient.** For the five-channel problem, write projected gradient descent with step $\eta = 0.2$ (the largest curvature of $f$ is $\max_i a_i = 5$, so $1/5$ is a safe step) and the given `project_simplex(v, B)`. Start from the equal split $\mathbf{x} = (B/5, \dots, B/5)$. Stop when an iterate moves by less than $10^{-10}$ and report the number of steps.
4. **Penalty method.** Write a penalty method for the same problem with the penalty $\rho(\sum_i x_i - B)^2 + \rho\sum_i\min(0, x_i)^2$ added to $f$. Run gradient descent on it for $\rho = 1, 10, 100, 1000$, warm-starting each solve from the last and using a step of $1/(5 + 8\rho)$ (the penalty makes the valley steeper, so the step must shrink). For each $\rho$, print the budget violation $\sum_i x_i - B$, the most negative entry of $\mathbf{x}$, and the distance to the reference solution from task 5.
5. **Reference and KKT.** Solve the five-channel problem with `SLSQP`. Compare it with your two methods using `np.allclose` (with a loose tolerance for the penalty method). Then recover $\lambda$ from the channels with $x_i > 0$ (stationarity says $\lambda = a_i/(1 + x_i)$ for them) and compute $\nu_i = \lambda - a_i/(1 + x_i)$ for the others. Check that all $\nu_i \ge 0$ and that $\nu_i x_i = 0$.
6. **A price check.** Perturb the budget to $B \pm 0.01$, re-solve with `SLSQP`, and estimate $df^\star/dB$ by a centred difference. It should be close to $-\lambda$. Say in one sentence what this tells a manager who can raise the budget.

## Part B: a hard-margin SVM

The ten points below are invented. The label $+1$ marks one class and $-1$ the other, and the classes can be separated by a line.

```python
Xs = np.array([[1.0, 4.0], [2.0, 5.5], [1.5, 3.0], [3.0, 1.5], [4.5, 2.0],
               [5.0, 4.0], [4.0, 5.0], [3.5, 3.5], [0.5, 1.0], [2.0, 2.0]])
ys = np.array([1, 1, 1, -1, -1, -1, 1, -1, -1, -1.0])
```

### Tasks

7. **Primal.** Minimise $\frac12\lVert\mathbf{w}\rVert^2$ over $(\mathbf{w}, b)$ with the ten constraints $`y_i(\mathbf{w}\cdot\mathbf{x}_i + b) \ge 1`$, using `SLSQP` (the constraints are already in SciPy's "$`\ge 0`$" form after subtracting $1$). Print $\mathbf{w}$, $b$, the margin width $2/\lVert\mathbf{w}\rVert$, and every margin $`y_i(\mathbf{w}\cdot\mathbf{x}_i + b)`$.
8. **Dual.** Solve the dual: minimise $\frac12\boldsymbol\alpha^\top K\boldsymbol\alpha - \sum_i\alpha_i$ over $\boldsymbol\alpha \ge \mathbf{0}$ with $\sum_i\alpha_i y_i = 0$, where $`K_{ij} = y_i y_j\,\mathbf{x}_i\cdot\mathbf{x}_j`$. Check that $`\mathbf{w} = \sum_i\alpha_i y_i\mathbf{x}_i`$ matches task 7 and that the dual value equals the primal value (strong duality).
9. **Support vectors.** List the points with $\alpha_i > 10^{-6}$. For each, print its margin. Check complementary slackness: every point with $\alpha_i > 0$ must have margin $1$, and points with margin above $1$ must have $\alpha_i = 0$.
10. **Remove points.** Delete one point that is not a support vector and refit: does the line change? Delete one support vector and refit: does it change? Compare with `np.allclose`.
11. **Plot.** Draw the points, the separating line, the two margin lines, and circle the support vectors with their $\alpha_i$ written next to them.

## Part C: explain it

12. In 5-8 sentences: which channels received nothing in Part A and what do the $\nu_i$ say about them; what $\lambda$ means for the budget and how you checked it; why projected gradient ended exactly on the constraint while the penalty method never quite did; and, for Part B, which points are the support vectors, why the other points can be moved or removed without changing the line, and what the multipliers add up to.

## What to hand in

A short notebook or script that runs top to bottom with the tables, one figure, and your written answers. Quote patterns more than exact numbers, because your step counts depend on your stopping rule and tolerances.

## Stretch (optional)

Add a sixth channel with $a_6 = 1.5$ (and a sixth entry in the start point) and see what happens to the allocation, to $\lambda$, and to the set of channels that get nothing. Then change Part B so that two points of opposite classes swap labels, for example points $2$ and $9$ (counting from $0$), and look at `res.success` and `res.message`: the hard-margin problem now has no feasible line, and the solver says so.
