# Constrained Optimization and KKT

**Course:** [Calculus and Optimization](../README.md) · **Hands-on:** [notebook.ipynb](notebook.ipynb) · **Practice:** [exercises](exercises/problems.md), [assignment](assignment.md)

Real problems come with rules. A budget cannot be exceeded, probabilities must add up to 1, a weight vector has to stay inside a ball, and a pixel value lives between 0 and 1. Gradient descent knows nothing about rules, and at the best allowed point the gradient is usually not even zero. This topic shows how to handle rules: write them down in a standard form, understand the picture (at the best point the gradient of the objective is balanced by the gradient of the constraint), turn it into equations with **Lagrange multipliers** and the **KKT conditions**, and then look at the dual problem and at the algorithms that solve such problems in practice. Along the way you will see why a support vector machine only cares about a few of its training points and why L1 regularisation produces zeros.

## Learning goals

By the end of this topic you can:

- write a problem in standard form, describe its feasible set, tell which constraints are active at a point, and explain why "gradient equals zero" fails at a boundary;
- solve simple constrained problems by substitution and by projected gradient descent onto a box or a ball;
- decide whether a set or a function is convex (with the Hessian test) and explain why a convex problem has no bad local minima;
- solve equality-constrained problems with Lagrange multipliers, draw the tangency picture, and read a multiplier as a shadow price;
- state the four KKT conditions, solve a small problem by checking the active-set cases, and explain why $\mu \ge 0$ and what complementary slackness says;
- build the dual function of a small problem, state weak and strong duality, and describe penalty and barrier methods and the `scipy.optimize.minimize` calls used in practice.

## Prerequisites

- Gradients, why the gradient is perpendicular to the contour lines ([section 3](../multivariable-calculus/README.md#3-the-gradient-and-directional-derivatives)), the Hessian, and critical points ([section 5](../multivariable-calculus/README.md#5-the-hessian-approximations-and-critical-points)) from [Multivariable calculus](../multivariable-calculus/README.md).
- Gradient descent and the learning rate $\eta$ from [Gradient descent and its variants](../gradient-descent-and-its-variants/README.md), and eigenvalues of symmetric matrices from [Eigenvalues and eigenvectors](../../linear-algebra/eigenvalues-and-eigenvectors/README.md).
- Basic Python and NumPy from [Python Basics](../../../getting-started/python-basics/README.md), for the code blocks and the notebook.

## Outline

- [Notation at a glance](#notation-at-a-glance)
- [1. Constrained problems, the feasible set, and two easy tricks](#1-constrained-problems-the-feasible-set-and-two-easy-tricks)
- [2. Convex sets and convex functions](#2-convex-sets-and-convex-functions)
- [3. Lagrange multipliers: equality constraints](#3-lagrange-multipliers-equality-constraints)
- [4. Inequality constraints and the KKT conditions](#4-inequality-constraints-and-the-kkt-conditions)
- [5. Duality, gently](#5-duality-gently)
- [6. Algorithms in brief](#6-algorithms-in-brief)
- [The same ideas in Python/NumPy](#the-same-ideas-in-pythonnumpy)
- [Common mistakes](#common-mistakes)
- [Why this matters for AI/ML](#why-this-matters-for-aiml)

> [!NOTE]
> **Concept ownership.** This topic teaches the standard form of a constrained problem, the feasible set, projected gradient descent, convex sets and functions, Lagrange multipliers, the KKT conditions, complementary slackness, basic Lagrangian duality, and penalty and barrier methods in full. [Support vector machines](../../../machine-learning/support-vector-machines/README.md) only recaps them (see the [ownership map](../../../docs/design-notes.md)).

**What this topic leaves for later.**

| Question | Where it is answered |
|---|---|
| How are the SVM's margin, slack, kernels, and dual used in a full classifier? | [Support vector machines](../../../machine-learning/support-vector-machines/README.md) |
| How do L1 and L2 penalties get tuned and used in real models? | [Regularization and hyperparameter tuning](../../../machine-learning/regularization-and-hyperparameter-tuning/README.md) |
| How do second-order methods, which sit inside many constrained solvers, work? | [Newton and quasi-Newton methods](../newton-and-quasi-newton-methods/README.md) |
| How do these tools come together in a project? | [Applications and project](../applications-and-project/README.md) |

## Key intuition

### Notation at a glance

| You see | It means |
|---|---|
| $h_i(\mathbf{x}) = 0$, $g_j(\mathbf{x}) \le 0$ | an equality constraint and an inequality constraint, written in the standard form of section 1 |
| $\mathcal{F}$ | the feasible set: all points that satisfy every constraint |
| $\Pi_C(\mathbf{z})$ | the projection of $\mathbf{z}$ onto a set $C$: the nearest point of $C$ |
| $\lambda_i$, $\mu_j$ | Lagrange multipliers, one per equality constraint ($\lambda$) and per inequality constraint ($\mu$) |
| $L(\mathbf{x}, \boldsymbol\lambda, \boldsymbol\mu)$ | the Lagrangian: the objective plus each constraint times its multiplier |
| $\mathbf{x}^\star$, $p^\star$ | the best feasible point and its objective value (the primal optimum) |
| $d(\boldsymbol\lambda, \boldsymbol\mu)$, $d^\star$ | the dual function, and its best value |
| $\rho$, $t$ | the weight of a penalty term, and the sharpness of a log barrier (section 6) |

### 1. Constrained problems, the feasible set, and two easy tricks

Until now we minimised a function over all of space. A **constraint** is a rule that limits which points are allowed. It comes in three kinds: an **equality** such as $x_1 + x_2 + x_3 = 1$ (probabilities that sum to one), an **inequality** such as $\lVert\mathbf{w}\rVert^2 \le r^2$ (a norm limit) or $\sum_i x_i \le B$ (a budget), and a **bound** such as $0 \le x_i \le 1$ (a pixel value), which is just an inequality for one coordinate. Every such problem can be written in one standard form:

$$\min_{\mathbf{x}} f(\mathbf{x}) \quad\text{subject to}\quad h_i(\mathbf{x}) = 0 \ (i = 1,\dots,m), \qquad g_j(\mathbf{x}) \le 0 \ (j = 1,\dots,p).$$

To get there, move everything to one side and flip signs: "$`x + y \ge 2`$" becomes $2 - x - y \le 0$, and "maximise $`f`$" becomes "minimise $`-f`$". The **feasible set** $\mathcal{F}$ is the set of points that satisfy all the rules, and a point in it is **feasible**. At a feasible point, an inequality with $g_j = 0$ is **active** (the point sits on that edge) and one with $g_j < 0$ is **inactive** (there is slack). Equalities are always active. Take $g_1 = x + y - 2 \le 0$ and $g_2 = x - 1.5 \le 0$. At $(1, 1)$ we get $g_1 = 0$ and $g_2 = -0.5$, so $g_1$ is active and $g_2$ inactive. The point $(2, 0)$ has $g_1 = 0$ but $g_2 = 0.5 > 0$, so it is not feasible.

**Why "gradient equals zero" fails.** Minimise $(x - 3)^2$ with the rule $x \le 1$. The free minimum $x = 3$ is not allowed, so the best allowed point is $x = 1$, the edge. There $f'(1) = -4$, not zero: the ground still slopes down toward the forbidden zone, and the wall is what stops you. The same thing happens in two dimensions, where the best point sits on the boundary and the contour lines of $f$ cut across it.

![Left: circular contours of (x-2)^2+(y-2)^2, a shaded feasible region bounded by the lines x+y=2 and x=1.5, the free minimum outside it and the constrained optimum at (1,1) on the edge. Right: the parabola (x-3)^2 with the region x at most 1 shaded and a tangent of slope minus 4 at x=1.](assets/feasible-region.png)
*The best allowed point sits on the edge, where the slope of $`f`$ is not zero. Section 4 turns this picture into a rule.*

Two easy tricks come before any new theory.

**Trick 1: substitute the constraint away.** Minimise $x^2 + y^2$ with $x + y = 2$. Solve the rule for $y = 2 - x$ and the problem becomes one variable: $f = x^2 + (2 - x)^2 = 2x^2 - 4x + 4$, with $f' = 4x - 4 = 0$ at $x = 1$. So $(x, y) = (1, 1)$ and $f = 2$. This works when the constraint can be solved for a variable. For $x^2 + y^2 = 2$ you would get $y = \pm\sqrt{2 - x^2}$, two branches with a square root, and inequalities cannot be substituted at all.

**Trick 2: projected gradient descent.** If you can compute the **projection** $\Pi_{\mathcal{F}}(\mathbf{z})$ (the nearest feasible point to $\mathbf{z}$), take an ordinary gradient step and then project back. For a box, projecting means clipping each coordinate into its range. For a ball of radius $r$ around the origin, it means scaling a point that is too far out back onto the sphere: $\Pi(\mathbf{z}) = \mathbf{z}\cdot\min(1, r/\lVert\mathbf{z}\rVert)$.

```text
projected gradient descent
  pick a feasible starting point x and a learning rate eta
  repeat until a stopping rule says stop:
      g = gradient of f at x
      x = project(x - eta * g)        # step downhill, then return to the feasible set
```

*Example.* $f(x, y) = (x - 3)^2 + (y - 2)^2$ on the box $[0, 2]\times[0, 2]$, with $\eta = 0.25$, starting at $(0, 0)$. The gradient is $(2(x-3), 2(y-2))$. Step 1: $(0,0) - 0.25(-6, -4) = (1.5, 1)$, which is inside. Step 2: $(1.5, 1) - 0.25(-3, -2) = (2.25, 1.5)$, and clipping $x$ to $2$ gives $(2, 1.5)$. Step 3: $(2, 1.5) - 0.25(-2, -1) = (2.5, 1.75) \to (2, 1.75)$. The $y$ gap to $2$ halves each step ($1, 0.5, 0.25, 0.125$), so the iterates head for $(2, 2)$. Here that corner is the point of the box nearest the free minimum $(3, 2)$, and it is the answer. The only limit of this method is that you need a projection that is cheap to compute, which holds for boxes, balls, and a few other shapes.

![Two contour plots of the same bowl. Left: a box with a green path that moves right and up and is clipped at the right edge. Right: a disc with a green path that ends on the circle.](assets/projected-gradient.png)
*The gray crosses mark where a plain gradient step would land. Projection pulls each one back into the allowed region.*

**Check yourself**

1. Write "maximise $3x + y$ subject to $x + 2y \ge 4$ and $`x \le 5`$" in standard form. Which constraints are active at $(4, 0)$?
2. Take one projected step for $f = x^2 + y^2$ on $[1, 3]\times[1, 3]$ from $(2, 2)$ with $\eta = 0.4$.

<details>
<summary>Answers</summary>

1. Minimise $-3x - y$ subject to $4 - x - 2y \le 0$ and $x - 5 \le 0$. At $(4, 0)$ the first gives $0$ (active) and the second gives $-1$ (inactive).
2. The gradient is $(4, 4)$, so the raw step is $(2 - 1.6, 2 - 1.6) = (0.4, 0.4)$. Clipping to the box gives $(1, 1)$, which is also the constrained optimum.

</details>

### 2. Convex sets and convex functions

Two shapes make optimisation easy, and both are defined by one picture. A set is **convex** if the straight segment between any two of its points stays inside the set. A disc is convex, and so is a box or a half-plane. A crescent or a ring is not, because a segment can cross the hole. A function is **convex** if the chord joining any two points of its graph lies on or above the graph:

```math
f\big(t\mathbf{a} + (1-t)\mathbf{b}\big) \le t\,f(\mathbf{a}) + (1-t)\,f(\mathbf{b}) \quad\text{for all } 0 \le t \le 1.
```

For $f(x) = x^2$ with $a = -1.5$, $b = 1$, and $t = \tfrac12$, the midpoint is $-0.25$ with $f = 0.0625$, below the chord height $(2.25 + 1)/2 = 1.625$.

![Four small panels: a parabola with a chord above it, a double-well curve with a chord below part of it, an ellipse with a segment inside, and a C-shaped region with a segment that leaves it.](assets/convex-vs-nonconvex.png)
*Convex: the chord stays above the graph, or the segment stays in the set. Non-convex: it does not.*

**Why convexity matters.** A **local minimum** has no better point nearby, and a **global minimum** has no better point anywhere. For a convex function on a convex set, they are the same thing. Suppose $\mathbf{x}$ were a local minimum and some feasible $\mathbf{y}$ had $f(\mathbf{y}) < f(\mathbf{x})$. Every point on the segment from $\mathbf{x}$ to $\mathbf{y}$ is feasible (the set is convex) and has value at most $(1-t)f(\mathbf{x}) + t f(\mathbf{y}) < f(\mathbf{x})$. Taking $t$ tiny puts such points as close to $\mathbf{x}$ as you like, which contradicts the local minimum. So a convex problem has no bad local minima: a descent method that gets stuck has stopped at a global minimum. A **convex problem** has a convex $f$, convex inequality functions $g_j$ (each set $`\{g_j \le 0\}`$ is convex, and intersections of convex sets are convex), and equality constraints that are linear (a line or plane is convex, a circle is not).

**The Hessian test.** A twice-differentiable function is convex exactly when its Hessian is **positive semidefinite** (PSD) everywhere: $\mathbf{v}^\top H \mathbf{v} \ge 0$ for every vector $\mathbf{v}$, which for a symmetric matrix means all [eigenvalues](../../linear-algebra/eigenvalues-and-eigenvectors/README.md) are $\ge 0$. In one variable this is $f'' \ge 0$. Compare with the [critical-point test](../multivariable-calculus/README.md#5-the-hessian-approximations-and-critical-points): a bowl at one point needs positive eigenvalues there, and convexity asks for that at every point.

- $f = x^2 + xy + y^2$ has $`H = \begin{pmatrix}2&1\\1&2\end{pmatrix}`$ with eigenvalues $1$ and $3$, so it is convex.
- $f = x^2 + 4xy + y^2$ has $`H = \begin{pmatrix}2&4\\4&2\end{pmatrix}`$ with eigenvalues $6$ and $-2$, so it is not convex (a saddle).
- $f = x^4$ has $f'' = 12x^2 \ge 0$, so it is convex even though it is flat at $0$. And $\sin x$ is not, since $f'' = -\sin x$ changes sign.

| Function | Why it is convex |
|---|---|
| $\tfrac12\mathbf{x}^\top A\mathbf{x} + \mathbf{b}^\top\mathbf{x} + c$ with $A$ PSD | its Hessian is $A$ |
| any norm $\lVert\mathbf{x}\rVert$, and $\lVert\mathbf{x}\rVert^2$ | the triangle inequality; the second has Hessian $2I$ |
| log-sum-exp, $\log\sum_i e^{x_i}$ | a smooth maximum; its Hessian is PSD |
| logistic loss $`\sum_i \log(1 + e^{-y_i\,\mathbf{w}\cdot\mathbf{x}_i})`$ | Hessian $X^\top D X$ with $D$ diagonal and nonnegative |
| a sum of convex functions, or a positive multiple of one | the chord inequality adds up |

The least-squares and logistic-regression losses are convex in the weights, which is why those models train reliably. Neural-network losses are not convex.

**Check yourself**

1. Is $f(x, y) = (x - y)^2$ convex?
2. Is the set $`\{(x, y) : x^2 + y^2 \ge 1\}`$ convex?

<details>
<summary>Answers</summary>

1. Yes. $`H = \begin{pmatrix}2&-2\\-2&2\end{pmatrix}`$ has eigenvalues $0$ and $4$, both $\ge 0$. It is flat along $x = y$, so the minimum is not unique.
2. No. The points $(-1, 0)$ and $(1, 0)$ are in it, but their midpoint $(0, 0)$ is not.

</details>

### 3. Lagrange multipliers: equality constraints

Take one equality constraint $h(\mathbf{x}) = 0$ in two variables. It is a curve, and you are only allowed to walk along it. As you walk, $f$ changes, and at the best point it stops changing to first order, because otherwise you would keep walking the way it improves. So at the best point the curve runs along a contour of $f$: **the constraint curve is tangent to a level curve of $f$.**

Now use what the [multivariable topic](../multivariable-calculus/README.md#3-the-gradient-and-directional-derivatives) showed. The gradient of any function is perpendicular to its level curves. The constraint curve is a level curve of $h$, so $\nabla h$ is perpendicular to it, and $\nabla f$ is perpendicular to the contour of $f$ that it touches. Two vectors perpendicular to the same direction in the plane are parallel:

```math
\nabla f(\mathbf{x}^\star) = -\lambda\,\nabla h(\mathbf{x}^\star), \qquad\text{that is,}\qquad \nabla f + \lambda\nabla h = \mathbf{0}.
```

The number $\lambda$ is the **Lagrange multiplier**. This needs $\nabla h \ne \mathbf{0}$ there. A bookkeeping device packs everything into the **Lagrangian**

```math
L(\mathbf{x}, \lambda) = f(\mathbf{x}) + \lambda\,h(\mathbf{x}).
```

Setting all partial derivatives of $L$ to zero gives $\nabla_{\mathbf{x}} L = \nabla f + \lambda\nabla h = \mathbf{0}$ (the tangency) and $\partial L/\partial\lambda = h = 0$ (the constraint itself). That is $n + 1$ equations for the $n + 1$ unknowns $\mathbf{x}$ and $\lambda$.

![Left: parallel diagonal contour lines of x+y and a circle of radius root 2, with the minimum at (-1,-1) and the maximum at (1,1) marked, and arrows for the two gradients at the minimum pointing in opposite directions. Right: circles centered at the origin and the line x+y=2 touching one of them at (1,1) with two opposite arrows.](assets/lagrange-tangency.png)
*At the optimum the gradient of $`f`$ and the gradient of $`h`$ lie on one line. They can point the same way or opposite ways, and $`\lambda`$ carries the sign and the size.*

*Example 1: a line.* Minimise $x^2 + y^2$ subject to $x + y - 2 = 0$. With $L = x^2 + y^2 + \lambda(x + y - 2)$: $\partial_x L = 2x + \lambda = 0$, $\partial_y L = 2y + \lambda = 0$, and $x + y = 2$. The first two give $x = y = -\lambda/2$, and the third gives $-\lambda = 2$, so $\lambda = -2$ and $(x, y) = (1, 1)$ with $f = 2$, the same answer as substitution.

*Example 2: a circle.* Minimise $f = x + y$ on the circle $h = x^2 + y^2 - 2 = 0$. With $L = x + y + \lambda(x^2 + y^2 - 2)$: $1 + 2\lambda x = 0$ and $1 + 2\lambda y = 0$, so $x = y = -1/(2\lambda)$. The constraint gives $2/(4\lambda^2) = 2$, so $\lambda = \pm\tfrac12$. For $\lambda = \tfrac12$ we get $(-1, -1)$ with $f = -2$, and for $\lambda = -\tfrac12$ we get $(1, 1)$ with $f = 2$. Both are critical points of $L$, and you must **compare the values**: the first is the minimum and the second the maximum.

**Several equality constraints.** Use one multiplier per constraint: $L = f + \sum_i\lambda_i h_i$, and the condition is $\nabla f + \sum_i\lambda_i\nabla h_i = \mathbf{0}$ together with all $h_i = 0$. The constraint gradients must be linearly independent at the solution. *Example.* Minimise $x_1^2 + x_2^2 + x_3^2$ subject to $x_1 + x_2 + x_3 = 3$ and $x_1 + 2x_2 + 3x_3 = 2$ (the point nearest the origin on a line in 3D). The stationarity equations give $x_k = -(\lambda_1 + k\lambda_2)/2$, and the two constraints become $\lambda_1 + 2\lambda_2 = -2$ and $3\lambda_1 + 7\lambda_2 = -2$. So $\lambda_2 = 4$, $\lambda_1 = -10$, and $\mathbf{x} = (3, 1, -1)$ with $f = 11$. The Python section solves this system with SymPy.

**What $\lambda$ means: a shadow price.** Loosen the constraint of Example 1 to $x + y = c$. The best value is then $f^\star(c) = c^2/2$ (the point is $`(c/2, c/2)`$). At $c = 2$, $\dfrac{df^\star}{dc} = c = 2 = -\lambda$. In general, if you write the constraint as $h(\mathbf{x}) = c$ and use $L = f + \lambda(h - c)$, then $\dfrac{df^\star}{dc} = -\lambda$. So $\lambda$ is the price of the rule: how much the best value moves per unit of loosening. Check: $c = 2.01$ gives $f^\star = 2.02005$, up $0.02005$, about $2\times 0.01$. A multiplier near zero says the constraint hardly matters, and a large one says it is costing a lot. Some books write $L = f - \lambda h$, which flips the sign of $\lambda$ and leaves its size alone.

**Second-order check, in one paragraph.** Solving the equations gives candidates, and a candidate might be a minimum, a maximum, or neither. The rigorous test looks at the Hessian of $L$ restricted to directions that slide along the constraint (perpendicular to $\nabla h$), and it needs that restricted matrix to be positive definite for a minimum. The **bordered Hessian** is the name of the matrix that packages this test, and we do not derive it. In practice you compare values at all candidates as in Example 2, or rely on convexity (section 2).

**Check yourself**

1. Minimise $x^2 + 2y^2$ subject to $x + y = 3$. Give the point, $\lambda$, and the value.
2. Maximise $xy$ subject to $x + y = 10$. What is $\lambda$, and what does it predict for the maximum if the sum becomes $10.2$?

<details>
<summary>Answers</summary>

1. $L = x^2 + 2y^2 + \lambda(x + y - 3)$ gives $2x + \lambda = 0$ and $4y + \lambda = 0$, so $x = -\lambda/2$, $y = -\lambda/4$, and $-3\lambda/4 = 3$ gives $\lambda = -4$. The point is $(2, 1)$ and $f = 4 + 2 = 6$.
2. $L = xy + \lambda(x + y - 10)$ gives $y + \lambda = 0$ and $x + \lambda = 0$, so $x = y = 5$, $\lambda = -5$, and the maximum is $25$. Since $df^\star/dc = -\lambda = 5$, the prediction is $25 + 5(0.2) = 26$ (the exact value is $5.1^2 = 26.01$).

</details>

### 4. Inequality constraints and the KKT conditions

Now take one rule $g(\mathbf{x}) \le 0$. There are two possible situations at the best point, and the picture below shows both for the same kind of problem.

- **Inactive.** The best point lies strictly inside the region. The rule is not touching it, so locally it is as if the rule did not exist: $\nabla f = \mathbf{0}$ there, and we give the rule the multiplier $\mu = 0$.
- **Active.** The best point lies on the edge, and it behaves like an equality constraint, with one extra fact about the sign of $\mu$.

![Three contour plots with the same shaded half-plane below the line x+y=2. Left: the free minimum is inside the region, so the optimum is inside. Middle: the free minimum is outside, the optimum is on the edge, and the arrows minus gradient of f and gradient of g point the same way. Right: a boundary point where minus gradient of f points into the region, so it can be improved.](assets/active-inactive.png)
*Left: the rule is inactive. Middle: active, with both arrows pointing outward. Right: the same edge point for a function whose minimum is inside, where the arrows disagree.*

**Why $\mu \ge 0$.** At the edge, $-\nabla f$ is the downhill direction. If it pointed into the feasible region, you could step that way, stay feasible, and lower $f$, so you would not be at the best point. It must therefore point out of the region (or along the edge). The vector $\nabla g$ is the direction in which $g$ increases, which leaves the region. So $-\nabla f$ and $\nabla g$ point the same way: $-\nabla f = \mu\nabla g$ with $\mu \ge 0$. For an equality, you cannot step to either side, so the sign of $\lambda$ is free.

With all kinds of constraints, the Lagrangian is $L(\mathbf{x}, \boldsymbol\lambda, \boldsymbol\mu) = f + \sum_i\lambda_i h_i + \sum_j\mu_j g_j$. The **KKT conditions** (named for Karush, Kuhn, and Tucker) for a candidate $\mathbf{x}^\star$ with multipliers are:

```math
\begin{aligned}
&\text{1. Stationarity:} && \nabla f(\mathbf{x}^\star) + \sum_i \lambda_i \nabla h_i(\mathbf{x}^\star) + \sum_j \mu_j \nabla g_j(\mathbf{x}^\star) = \mathbf{0},\\
&\text{2. Primal feasibility:} && h_i(\mathbf{x}^\star) = 0, \quad g_j(\mathbf{x}^\star) \le 0,\\
&\text{3. Dual feasibility:} && \mu_j \ge 0 \ \text{ for every } j,\\
&\text{4. Complementary slackness:} && \mu_j\, g_j(\mathbf{x}^\star) = 0 \ \text{ for every } j.
\end{aligned}
```

In words: (1) the forces balance, the pull of $f$ against the pushes of the active constraints; (2) the point obeys the rules; (3) inequality multipliers push the right way; (4) each inequality is either tight or has multiplier zero (or both). The last one says an untouched rule exerts no force, which is why only constraints on the boundary appear in the balance.

**Solving by cases.** Complementary slackness splits the search: for each inequality, decide whether it is active, set the multipliers of the inactive ones to zero, solve, and keep the candidate only if it is feasible and every $\mu_j \ge 0$. *Example.* Minimise $f = (x - 2)^2 + (y - 2)^2$ with $g_1 = x + y - 2 \le 0$ and $g_2 = x - 1.5 \le 0$. Here $\nabla f = (2(x-2), 2(y-2))$, $\nabla g_1 = (1, 1)$, and $\nabla g_2 = (1, 0)$.

| Active set | Result |
|---|---|
| none | $\nabla f = \mathbf{0}$ gives $(2, 2)$, and $g_1 = 2 > 0$: infeasible |
| $g_2$ only | $x = 1.5$ and $y = 2$, then $g_1 = 1.5 > 0$: infeasible |
| both | $(x, y) = (1.5, 0.5)$; the $y$ equation gives $\mu_1 = 3$, the $x$ equation then gives $\mu_2 = -2 < 0$: rejected |
| $g_1$ only | $x = y$ and $x + y = 2$ give $(1, 1)$; $\mu_1 = 2 \ge 0$ and $g_2 = -0.5 \le 0$: **all four conditions hold** |

The answer is $(1, 1)$ with $f = 2$. The rejected row is the corner $(1.5, 0.5)$. Its negative $\mu_2$ says that releasing $g_2$ (sliding along $x + y = 2$ toward smaller $x$) lowers $f$, so the corner is not optimal. With $p$ inequalities there are $2^p$ cases, so real solvers search the active sets cleverly, but the logic is the same.

**Constraint qualifications.** KKT is a *necessary* condition only if the constraints are well behaved at the optimum. A bad case: minimise $x$ subject to $x^2 \le 0$. The only feasible point is $0$, so it is optimal, but there $\nabla g = 0$ and stationarity reads $1 + \mu\cdot 0 = 0$, which no $\mu$ satisfies. Conditions that rule out such trouble are called **constraint qualifications**. Two common ones: the gradients of the active constraints are linearly independent, and, for convex problems, **Slater's condition**, which asks for a point strictly inside every inequality ($g_j < 0$) with equality constraints linear. Linear constraints are always fine. Most real problems satisfy one of them, so you can usually proceed, but it is why theorems say "under a constraint qualification". In short, KKT is **necessary** for a local minimum when a constraint qualification holds, and **sufficient** for a global minimum when the problem is convex. Without convexity, a KKT point may be a saddle or a maximum.

**Check yourself**

1. Solve $\min x^2$ subject to $x \ge 1$ with KKT. (Write $g = 1 - x \le 0$.)
2. Solve $\min x^2$ subject to $x \ge -1$. Compare the two multipliers.

<details>
<summary>Answers</summary>

1. Stationarity: $2x - \mu = 0$. If $g$ is inactive, $\mu = 0$ gives $x = 0$, which violates $x \ge 1$. If active, $x = 1$ and $\mu = 2 \ge 0$. So $x^\star = 1$ with $\mu = 2$.
2. Inactive: $\mu = 0$, $x = 0$, and $g = -1 - 0 = -1 < 0$ holds. So $x^\star = 0$ and $\mu = 0$, because the rule is not touching the optimum. In the first version the rule has price $2$, in the second it is free.

</details>

### 5. Duality, gently

Duality turns a constrained problem into a second problem whose answers bound the first. Keep the inequality case: $L(\mathbf{x}, \boldsymbol\mu) = f(\mathbf{x}) + \sum_j\mu_j g_j(\mathbf{x})$ with $\mu_j \ge 0$. The **dual function** minimises the Lagrangian over $\mathbf{x}$ with no constraints, leaving a function of the multipliers only: $d(\boldsymbol\mu) = \min_{\mathbf{x}} L(\mathbf{x}, \boldsymbol\mu)$.

**Weak duality: every $d(\boldsymbol\mu)$ is a lower bound.** Take any feasible $\mathbf{y}$ and any $\boldsymbol\mu \ge \mathbf{0}$. Then $g_j(\mathbf{y}) \le 0$ makes $\mu_j g_j(\mathbf{y}) \le 0$, so $d(\boldsymbol\mu) \le L(\mathbf{y}, \boldsymbol\mu) \le f(\mathbf{y})$. Hence $d(\boldsymbol\mu) \le p^\star$ for every $\boldsymbol\mu \ge \mathbf{0}$. The **dual problem** looks for the best bound, $d^\star = \max_{\boldsymbol\mu \ge \mathbf{0}} d(\boldsymbol\mu)$, and weak duality says $d^\star \le p^\star$. The difference $p^\star - d^\star$ is the **duality gap**. Equality constraints add multipliers $\lambda_i$ of any sign. **Strong duality** means the gap is zero, and it holds for convex problems that satisfy Slater's condition. For non-convex problems, a positive gap is possible.

*Worked example.* Minimise $x^2$ subject to $x \ge 1$, that is, $g = 1 - x \le 0$, whose answer is $p^\star = 1$ at $x = 1$. The Lagrangian is $L = x^2 + \mu(1 - x)$. For a fixed $\mu$, the minimum over $x$ is at $2x - \mu = 0$, so $x = \mu/2$, and $d(\mu) = \mu^2/4 + \mu - \mu^2/2 = \mu - \mu^2/4$. Trying values: $d(0) = 0$, $d(1) = 0.75$, $d(2) = 1$, $d(3) = 0.75$. Every one is below $p^\star = 1$, as weak duality promises. The maximum is at $1 - \mu/2 = 0$, so $\mu = 2$ and $d^\star = 1 = p^\star$. The gap is zero, and the best $\mu = 2$ is the same multiplier KKT found in section 4.

![A downward parabola d of mu peaking at mu equals 2 with height 1, touching a dashed horizontal line at the primal optimum 1.](assets/dual-bound.png)
*Every point of the curve is a valid lower bound on the answer. The best bound, at $`\mu = 2`$, is exact.*

**Why use the dual?** The dual function is always concave (a minimum of functions that are linear in $\boldsymbol\mu$), so the dual is a friendlier problem even when the primal is awkward, and its constraints are only $\boldsymbol\mu \ge \mathbf{0}$. The dual can also have far fewer variables. For a support vector machine, the dual has one multiplier per training point, and the data enters only through dot products between points, which is what makes kernels possible (see [support vector machines](../../../machine-learning/support-vector-machines/README.md)). And a duality gap near zero is a certificate that a candidate is nearly optimal.

**Check yourself**

1. For Example 1 of section 3 ($\min x^2 + y^2$ with $x + y = 2$), the dual function is $d(\lambda) = -\lambda^2/2 - 2\lambda$. Find $d^\star$ and compare it with $p^\star$.
2. Why can a dual value never exceed the primal optimum?

<details>
<summary>Answers</summary>

1. $d'(\lambda) = -\lambda - 2 = 0$ at $\lambda = -2$, and $d(-2) = -2 + 4 = 2 = p^\star$. Zero gap, and the best $\lambda$ equals the multiplier from section 3.
2. For a feasible point and $\mu \ge 0$, the added term $\mu g$ is $\le 0$, so $L$ is at most $f$ there. The dual takes a minimum of $L$ over all $\mathbf{x}$, which is smaller still.

</details>

### 6. Algorithms in brief

**Penalty methods.** Replace the constrained problem by an unconstrained one that charges for breaking the rule: minimise $f(\mathbf{x}) + \rho\sum_i h_i(\mathbf{x})^2 + \rho\sum_j\max(0, g_j(\mathbf{x}))^2$. A larger $\rho$ makes violation more costly. *Example.* For $x^2$ with $x \ge 1$, minimise $x^2 + \rho\max(0, 1 - x)^2$. For $x < 1$ the derivative is $2x - 2\rho(1 - x) = 0$, so $x = \rho/(1 + \rho)$: $0.5$, $0.909$, $0.990$ for $\rho = 1, 10, 100$. The answer creeps toward $1$ from the forbidden side and is never exactly feasible. As a bonus, $2\rho\max(0, 1 - x)$ estimates the multiplier and tends to $2$. The drawback: the penalty term makes the Hessian huge in one direction, so the problem becomes an ill-conditioned narrow valley, as in [gradient descent](../gradient-descent-and-its-variants/README.md#3-valleys-the-condition-number-and-feature-scaling). The usual remedy is to raise $\rho$ in stages and start each solve where the last one ended (a warm start).

**Barrier and interior-point methods.** Stay strictly inside and add a barrier that blows up at the edge: minimise $f(\mathbf{x}) - \frac1t\sum_j\log(-g_j(\mathbf{x}))$. For $x^2$ with $x \ge 1$ this is $x^2 - \frac1t\log(x - 1)$, whose minimiser solves $x^2 - x - \frac{1}{2t} = 0$, giving $x = (1 + \sqrt{1 + 2/t})/2$: $1.366$, $1.048$, $1.005$ for $t = 1, 10, 100$. The path of minimisers as $t$ grows is the **central path**, and **interior-point methods** follow it with Newton-type steps. It needs a strictly feasible start, which is Slater's condition again.

![Left: curves x squared plus rho times the squared violation for three values of rho with dots at their minimisers to the left of x equals 1, moving toward it. Right: curves x squared minus log of x minus 1 over t for three values of t with dots at their minimisers to the right of x equals 1, moving toward it.](assets/penalty-and-barrier.png)
*A penalty approaches the boundary from outside and a barrier from inside.*

**Other tools, by name.** Projected gradient (section 1) is the simplest when a projection is cheap. The **augmented Lagrangian** adds a penalty term to the Lagrangian and updates the multipliers as it goes, so $\rho$ need not grow without limit, and **ADMM** uses it to split a large problem into small pieces.

**What you use in practice.** `scipy.optimize.minimize` accepts `bounds=` and `constraints=` for methods including `SLSQP` (Sequential Least SQuares Programming) and `trust-constr`, which find constrained minima of smooth functions. A constraint can be a dictionary `{"type": "eq" or "ineq", "fun": c}` or a `LinearConstraint` or `NonlinearConstraint` object. **Watch the convention:** SciPy's `"ineq"` means $c(\mathbf{x}) \ge 0$, the opposite of our $g \le 0$, so pass $c = -g$. The result of `trust-constr` stores the multipliers in `res.v`, and for `SLSQP` you can recover them from stationarity as in the code below.

## The same ideas in Python/NumPy

SymPy solves the Lagrange systems of section 3 exactly. One helper builds $L$ with a multiplier per constraint and solves "all partials equal zero": first for the circle (both critical points appear), then for the three-variable problem with two constraints.

```python
import numpy as np
import sympy as sp

np.set_printoptions(precision=4, suppress=True)

def solve_lagrange(f, constraints, variables):         # one multiplier per constraint
    lams = sp.symbols(f"lam0:{len(constraints)}", real=True)
    L = f + sum(l * c for l, c in zip(lams, constraints))
    unknowns = list(variables) + list(lams)
    return sp.solve([sp.diff(L, v) for v in unknowns], unknowns, dict=True)

x, y = sp.symbols("x y", real=True)                    # the circle of section 3: two solutions
for s in solve_lagrange(x + y, [x**2 + y**2 - 2], [x, y]):
    print(s, "  f =", (x + y).subs(s))

a, b, c = sp.symbols("a b c", real=True)               # two constraints in three variables
s = solve_lagrange(a**2 + b**2 + c**2, [a + b + c - 3, a + 2 * b + 3 * c - 2], [a, b, c])[0]
print(s, "  f =", (a**2 + b**2 + c**2).subs(s))
```

```text
{lam0: -1/2, x: 1, y: 1}   f = 2
{lam0: 1/2, x: -1, y: -1}   f = -2
{a: 3, b: 1, c: -1, lam0: -10, lam1: 4}   f = 11
```

Next, the case-analysis problem of section 4. We let `SLSQP` find the solution, recover the multipliers from stationarity (a small least-squares solve over the active constraints), and check the KKT conditions numerically.

```python
from scipy.optimize import minimize

f_obj = lambda p: (p[0] - 2) ** 2 + (p[1] - 2) ** 2
grad_f = lambda p: 2 * (p - 2)
cons = [{"type": "ineq", "fun": lambda p: -(p[0] + p[1] - 2)},     # scipy wants c(p) >= 0, so c = -g1
        {"type": "ineq", "fun": lambda p: -(p[0] - 1.5)}]
res = minimize(f_obj, [0.0, 0.0], method="SLSQP", constraints=cons, options={"ftol": 1e-12})
p_star = res.x
grad_g = np.array([[1.0, 1.0], [1.0, 0.0]])                          # rows: gradients of g1 and g2
g_vals = np.array([p_star.sum() - 2, p_star[0] - 1.5])
active = np.isclose(g_vals, 0, atol=1e-6)
mu = np.zeros(2)
mu[active] = np.linalg.lstsq(grad_g[active].T, -grad_f(p_star), rcond=None)[0]
print("solution", p_star.round(4), " g =", g_vals.round(4) + 0.0, " mu =", mu.round(4))
print("stationarity residual:", np.linalg.norm(grad_f(p_star) + grad_g.T @ mu) < 1e-6)
print("mu >= 0:", bool(np.all(mu >= -1e-8)), "  complementary slackness:", np.allclose(mu * g_vals, 0, atol=1e-6))
```

```text
solution [1. 1.]  g = [ 0.  -0.5]  mu = [2. 0.]
stationarity residual: True
mu >= 0: True   complementary slackness: True
```

Last, the one-variable problem $\min x^2$ with $x \ge 1$ from sections 5 and 6: some dual values (all at most $p^\star = 1$) and the penalty minimisers with their multiplier estimates. The closed forms from the text match the numerical minimiser. (The notebook follows the log-barrier path for a two-variable problem.)

```python
from scipy.optimize import minimize_scalar

d = lambda m: m - m**2 / 4                          # d(mu) = min over x of  x^2 + mu (1 - x)
print("dual values at mu = 0, 1, 2, 3:", d(np.array([0.0, 1.0, 2.0, 3.0])))
for rho in [1, 10, 100, 1000]:                      # penalty: minimise x^2 + rho * max(0, 1 - x)^2
    r = minimize_scalar(lambda v: v**2 + rho * max(0.0, 1 - v) ** 2, bracket=(0.0, 1.0), tol=1e-12)
    print(f"rho = {rho:4d}: x = {r.x:.4f} (rho/(1+rho) = {rho / (1 + rho):.4f}),  multiplier estimate = {2 * rho * (1 - r.x):.4f}")
```

```text
dual values at mu = 0, 1, 2, 3: [0.   0.75 1.   0.75]
rho =    1: x = 0.5000 (rho/(1+rho) = 0.5000),  multiplier estimate = 1.0000
rho =   10: x = 0.9091 (rho/(1+rho) = 0.9091),  multiplier estimate = 1.8182
rho =  100: x = 0.9901 (rho/(1+rho) = 0.9901),  multiplier estimate = 1.9802
rho = 1000: x = 0.9990 (rho/(1+rho) = 0.9990),  multiplier estimate = 1.9980
```

## Common mistakes

- **Mixing up sign conventions.** Books write constraints as $g \le 0$ or $g \ge 0$ and the Lagrangian as $f + \lambda h$ or $f - \lambda h$, and SciPy's `"ineq"` means $\ge 0$. Before reading a sign of $\mu$ or $\lambda$, check which convention is in force.
- **Treating the Lagrangian's critical point as a minimum of $L$.** The solution is a critical point of $L$ but not a minimum of it: for a convex problem $L$ curves upward in $\mathbf{x}$ and is linear in $\lambda$, so it is a saddle. Running gradient descent on $L$ over both $\mathbf{x}$ and $\lambda$ does not work.
- **Accepting a candidate without comparing it.** Lagrange's equations return the minimum, the maximum, and any other critical points together (Example 2 gave $-2$ and $2$). In a case analysis, check feasibility and $\mu_j \ge 0$ before accepting a candidate, and remember that an inactive rule ($g_j < 0$) has $\mu_j = 0$.
- **Assuming a KKT point is a global minimum.** That is guaranteed only for convex problems. Otherwise it may be a saddle, a maximum, or a poor local minimum.
- **Clipping when the set is not a box.** Clipping coordinates is the projection onto a box only. For a ball, a simplex, or anything else, you need that set's own projection.
- **Setting a huge penalty weight at once.** The inner problem becomes extremely ill-conditioned. Raise $\rho$ in stages with warm starts.

## Why this matters for AI/ML

- **Many models are constrained optimisation in disguise.** A support vector machine maximises a margin subject to every point being classified correctly, regularised models bound the size of the weights, and a probability vector is a constrained variable. KKT and duality explain what these solutions look like.
- **Constraints also appear in modern training.** Trust-region style policy updates in reinforcement learning limit how far a policy may move per step, and some fairness methods train a model while constraining a group-level error rate. Each is a field of its own, and the penalty, projection, and multiplier ideas of this page are the common ingredients.
- **Weights are often kept in a box or on the simplex** (nonnegative and summing to one, as for mixture weights or portfolio weights) by projected gradient descent, and `scipy.optimize.minimize` is the practical entry point for small constrained problems.

### Hard-margin SVM: complementary slackness picks the support vectors

Given points $`\mathbf{x}_i`$ with labels $`y_i \in \{-1, +1\}`$ that can be split by a line, the **hard-margin SVM** finds the line $\mathbf{w}\cdot\mathbf{x} + b = 0$ with the widest empty strip around it:

$$\min_{\mathbf{w}, b}\ \tfrac12\lVert\mathbf{w}\rVert^2 \quad\text{subject to}\quad g_i = 1 - y_i(\mathbf{w}\cdot\mathbf{x}_i + b) \le 0 \ \text{ for every point } i.$$

The strip has width $2/\lVert\mathbf{w}\rVert$, so shrinking $\lVert\mathbf{w}\rVert$ widens it. The Lagrangian is $`L = \tfrac12\lVert\mathbf{w}\rVert^2 + \sum_i\alpha_i\,(1 - y_i(\mathbf{w}\cdot\mathbf{x}_i + b))`$ with $\alpha_i = \mu_i \ge 0$. Stationarity in $\mathbf{w}$ and $b$ gives $`\mathbf{w} = \sum_i\alpha_i y_i\mathbf{x}_i`$ and $\sum_i\alpha_i y_i = 0$. Complementary slackness says $\alpha_i > 0$ only if $`y_i(\mathbf{w}\cdot\mathbf{x}_i + b) = 1`$, so **only points exactly on the edge of the strip get a nonzero multiplier**. Those are the **support vectors**, and $\mathbf{w}$ is built from them alone. The notebook solves this with `SLSQP` for eight invented points in the plane and recovers the multipliers from stationarity. Exactly three points end up on the margin, and only they get a nonzero $\alpha_i$ (about $0.84$, $0.10$, and $0.74$, which satisfy $\sum_i\alpha_i y_i = 0$ and rebuild $`\mathbf{w} = \sum_i\alpha_i y_i\mathbf{x}_i`$ exactly). Deleting any of the other five points, or nudging one without letting it cross the strip, leaves the line unchanged. The dual problem, which has one $\alpha_i$ per point and uses only dot products $`\mathbf{x}_i\cdot\mathbf{x}_j`$, is what the [SVM topic](../../../machine-learning/support-vector-machines/README.md) builds kernels on.

![Two classes of points in the plane, a solid separating line, two dashed margin lines, and three circled support vectors on the dashed lines.](assets/svm-margin.png)
*The three circled points have nonzero multipliers. The other five are strictly outside the strip.*

### Regularisation is a constraint in disguise

Fit a model by minimising a loss $\ell(\mathbf{w})$ with the rule $\lVert\mathbf{w}\rVert_2^2 \le r^2$ (a ball), and the Lagrangian is $\ell(\mathbf{w}) + \mu(\lVert\mathbf{w}\rVert_2^2 - r^2)$. For a fixed $\mu$, minimising it over $\mathbf{w}$ is exactly the **ridge** (L2) penalised problem with penalty weight $\mu$, and a bigger $\mu$ goes with a smaller $r$. So the penalty weight you tune is the shadow price of the size budget. Using $\lVert\mathbf{w}\rVert_1 = \sum_i\lvert w_i\rvert \le r$ instead (a diamond in two dimensions) gives the **lasso** (L1). The picture shows why the difference matters: the loss contours grow outward from the unconstrained best fit until they first touch the allowed region. A ball has no corners, so the touching point is a generic point with both weights nonzero. A diamond has corners on the axes, and for a typical best fit the contours touch a corner first, where some weights are exactly zero. That is why lasso tends to give sparse models. (The notebook solves both with `SLSQP` and confirms it.)

![Two contour plots of an elongated loss with its unconstrained minimum at the upper right. Left: a circle, touched by a contour at a point with both weights nonzero. Right: a diamond, touched at its corner on the horizontal axis.](assets/ridge-vs-lasso.png)
*Same loss, same radius. The circle's solution has two nonzero weights, and the diamond's solution is a corner with $`w_2 = 0`$.*

### Maximum entropy and softmax

Which probability vector $\mathbf{p}$ is the least committal one, knowing only that the probabilities sum to 1? Measure commitment by negative entropy and minimise $\sum_i p_i\ln p_i$ subject to $\sum_i p_i = 1$. The Lagrangian is $L = \sum_i p_i\ln p_i + \lambda(\sum_i p_i - 1)$, and $\partial L/\partial p_i = \ln p_i + 1 + \lambda = 0$ gives $p_i = e^{-1-\lambda}$, the same value for every $i$. The constraint then forces $p_i = 1/n$: the **uniform distribution**. (The condition $p_i \ge 0$ never has to be imposed, since $\ln p_i$ blows up at $0$ like a barrier.) If you add a second rule that fixes the average score $\sum_i p_i s_i$, the same steps give $p_i \propto e^{-\beta s_i}$, a softmax of the scores, with $\beta$ as the multiplier of the new rule (the notebook checks this numerically). This is one reason softmax appears wherever a distribution must match some averages and assume nothing more. These ideas return in the [probability topics](../../probability-and-statistics/probability-distributions/README.md).

### From-scratch penalty and projected gradient methods, checked against SLSQP

Here is a small problem: minimise $f(\mathbf{x}) = \tfrac12\mathbf{x}^\top Q\mathbf{x} - \mathbf{c}^\top\mathbf{x}$ with $`Q = \begin{pmatrix}2&0.5&0\\0.5&3&0.5\\0&0.5&1\end{pmatrix}`$ and $\mathbf{c} = (1, -0.2, 0.2)$ over the **simplex** ($x_i \ge 0$ and $\sum_i x_i = 1$). We write both methods ourselves, with the sorting-based projection onto the simplex, and compare them with `SLSQP`. The penalty loop warm-starts each stage and shrinks its step as $\rho$ grows, because of the ill-conditioning mentioned in section 6.

```python
Q = np.array([[2.0, 0.5, 0.0], [0.5, 3.0, 0.5], [0.0, 0.5, 1.0]])
c_lin = np.array([1.0, -0.2, 0.2])
grad_q = lambda v: Q @ v - c_lin

def project_simplex(v):                       # nearest point with v >= 0 and sum(v) = 1 (sorting method)
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - 1
    k = np.arange(1, len(v) + 1)
    r = np.nonzero(u - css / k > 0)[0][-1]
    return np.maximum(v - css[r] / (r + 1), 0)

x0 = np.ones(3) / 3
x_pg = x0.copy()                              # projected gradient: step, then project
for _ in range(500):
    x_pg = project_simplex(x_pg - 0.2 * grad_q(x_pg))

x_pen = x0.copy()                             # penalty method with warm starts
for rho in [1, 10, 100, 1000]:
    eta = 1.0 / (np.linalg.eigvalsh(Q).max() + 8 * rho)         # smaller steps as rho grows
    for _ in range(5000):
        x_pen = x_pen - eta * (grad_q(x_pen) + 2 * rho * (x_pen.sum() - 1) + 2 * rho * np.minimum(x_pen, 0))

ref = minimize(lambda v: 0.5 * v @ Q @ v - c_lin @ v, x0, method="SLSQP", bounds=[(0, None)] * 3,
               constraints=[{"type": "eq", "fun": lambda v: v.sum() - 1}], options={"ftol": 1e-14})
print("projected gradient:", x_pg, "\npenalty (rho=1000):", x_pen, "\nSLSQP:             ", ref.x)
print("projected gradient matches SLSQP:", np.allclose(x_pg, ref.x, atol=1e-4),
      "  penalty matches (loosely):", np.allclose(x_pen, ref.x, atol=1e-3))
```

```text
projected gradient: [0.6 0.  0.4] 
penalty (rho=1000): [ 0.6    -0.0002  0.4002] 
SLSQP:              [0.6 0.  0.4]
projected gradient matches SLSQP: True   penalty matches (loosely): True
```

All three agree. The second coordinate is pinned at the bound $0$, an active constraint. Projected gradient lands on it exactly because every iterate is feasible. The penalty iterate sits slightly outside ($x_2 \approx -0.0002$), as the theory says, and the gap shrinks as $\rho$ grows.

## Summary

- A constrained problem is $\min f$ subject to $h_i = 0$ and $g_j \le 0$. The best point is often on the boundary, where $\nabla f \ne \mathbf{0}$. Substitution and projected gradient descent handle the easy cases.
- A convex problem (convex $f$ and $g_j$, linear $h_i$) has no bad local minima. Test a function with a PSD Hessian.
- For equalities, the tangency picture gives $\nabla f + \lambda\nabla h = \mathbf{0}$, and "set all partial derivatives of $L = f + \lambda h$ to zero" solves it. The multiplier $\lambda$ is the shadow price of the constraint.
- The KKT conditions are stationarity, primal feasibility, $\mu \ge 0$, and complementary slackness $\mu_j g_j = 0$. They are necessary under a constraint qualification and sufficient for convex problems. Small problems are solved by checking active-set cases.
- The dual function lower-bounds the answer (weak duality), with zero gap for convex problems under Slater's condition. Penalty methods, log barriers, projection, and `scipy.optimize.minimize` are the practical tools. In AI: complementary slackness picks out an SVM's support vectors, a norm constraint is ridge or lasso (corners give zeros), maximum entropy gives the uniform distribution and softmax, and projected gradient keeps weights in a box or on the simplex.

## Further reading

Chapter pointers and free links are in [resources.md](resources.md).

## Practice

- [Notebook](notebook.ipynb): feasible regions and constrained optima, substitution, projected gradient on a box and a disc, convex and non-convex pictures with the Hessian test, the tangency picture, SymPy solving Lagrange systems, $\lambda$ as sensitivity, active and inactive versions of one problem, a numerical KKT check, a dual with zero gap, penalty and barrier paths, ridge versus lasso, a hard-margin SVM with support vectors, maximum entropy, and from-scratch methods against `SLSQP`. It follows the lesson:

  | Lesson section | Notebook section |
  |---|---|
  | 1. Constrained problems and two easy tricks | 1. Feasible region and optimum, 2. Substitution, 3. Projected gradient |
  | 2. Convexity; 3. Lagrange multipliers | 4. Convex or not, 5. Tangency picture, 6. SymPy and Lagrange systems, 7. The multiplier as a price |
  | 4. KKT; 5. Duality | 8. Active and inactive, 9. Checking KKT numerically, 10. A dual with zero gap |
  | 6. Algorithms; AI/ML | 11. Penalty path, 12. Log-barrier central path, 13. Ridge and lasso, 14. Hard-margin SVM, 15. Maximum entropy, 16. From scratch against SLSQP |

- [Exercises](exercises/problems.md) (with [solutions](exercises/solutions.md)): ten problems, easy to harder.
- [Assignment](assignment.md): split a budget across resources by KKT, by projected gradient, by a penalty method, and with SciPy, then fit a hard-margin SVM to invented data and read the support vectors off the multipliers.

---

[← Previous: Conjugate Gradient and Trust Region](../conjugate-gradient-and-trust-region/README.md) | [Next: Applications and Project →](../applications-and-project/README.md)
