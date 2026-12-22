# Conjugate Gradient and Trust Region

**Course:** [Calculus and Optimization](../README.md) · **Hands-on:** [notebook.ipynb](notebook.ipynb) · **Practice:** [exercises](exercises/problems.md), [assignment](assignment.md)

Gradient descent is cheap but crawls down narrow valleys, and Newton's method is fast but needs the whole Hessian and a safe way to take its step. This topic adds two tools for the space between them. **Conjugate gradient** (CG) minimises a bowl-shaped quadratic in at most $n$ steps using only matrix-vector products, so it can solve systems far too large to factor. **Trust-region methods** reverse the line-search recipe: first decide how far you are willing to move, then pick the best direction inside that distance. That keeps them steady on curved surfaces, even near saddle points. At the end, one algorithm (Steihaug-CG) runs CG inside a trust region and joins the two halves.

## Learning goals

By the end of this topic you can:

- turn "minimise a quadratic with a symmetric positive definite matrix" into "solve $`A\mathbf{x} = \mathbf{b}`$" and back, and read the residual as the negative gradient;
- check whether two directions are conjugate ($A$-orthogonal), and explain why exact searches along $n$ conjugate directions finish in at most $n$ steps;
- run conjugate gradient by hand on a $2\times2$ system and write it in NumPy with only matrix-vector products;
- predict how the condition number, clustered eigenvalues, and a diagonal preconditioner change the speed of CG;
- describe nonlinear CG (Fletcher-Reeves, Polak-Ribiere, restarts) and say where it sits between gradient descent and BFGS;
- compute $\rho$ and update a trust-region radius, find the Cauchy point and the dogleg step, and explain why trust regions cope with indefinite Hessians.

## Prerequisites

- Gradients, the Hessian, and the condition number from [Multivariable calculus](../multivariable-calculus/README.md); the zig-zag of steepest descent from [Gradient descent and its variants](../gradient-descent-and-its-variants/README.md); Taylor approximations from [Derivatives and Taylor series](../derivatives-and-taylor-series/README.md).
- The Newton step, backtracking line search, and the Wolfe conditions from [Newton and quasi-Newton methods](../newton-and-quasi-newton-methods/README.md). This page recaps each in a sentence or two.
- Positive definite matrices from [Eigenvalues and eigenvectors](../../linear-algebra/eigenvalues-and-eigenvectors/README.md), Gram-Schmidt from [Orthogonality and Gram-Schmidt](../../linear-algebra/orthogonality-and-gram-schmidt/README.md), and the normal equations from [Projections and least squares](../../linear-algebra/projections-and-least-squares/README.md).

## Outline

- [Notation at a glance](#notation-at-a-glance)
- [1. A quadratic bowl and a linear system](#1-a-quadratic-bowl-and-a-linear-system)
- [2. Conjugate directions](#2-conjugate-directions)
- [3. The conjugate gradient algorithm](#3-the-conjugate-gradient-algorithm)
- [4. How fast, and what can go wrong](#4-how-fast-and-what-can-go-wrong)
- [5. Nonlinear conjugate gradient](#5-nonlinear-conjugate-gradient)
- [6. Trust regions: choose the radius first](#6-trust-regions-choose-the-radius-first)
- [7. The Cauchy point and the dogleg](#7-the-cauchy-point-and-the-dogleg)
- [8. A trust-region run, saddle points, and Steihaug-CG](#8-a-trust-region-run-saddle-points-and-steihaug-cg)
- [The same ideas in Python/NumPy](#the-same-ideas-in-pythonnumpy)
- [Common mistakes](#common-mistakes)
- [Why this matters for AI/ML](#why-this-matters-for-aiml)

> [!NOTE]
> **Concept ownership.** This topic teaches conjugacy, linear conjugate gradient, preconditioning, nonlinear CG, the trust-region framework, the Cauchy point, the dogleg method, and Steihaug-CG in full. The Newton step, line search, and quasi-Newton methods belong to the [previous topic](../newton-and-quasi-newton-methods/README.md) (see the [ownership map](../../../docs/design-notes.md)).

**What this topic leaves for later.**

| Question | Where it is answered |
|---|---|
| How do you minimise while obeying a constraint, and what are Lagrange multipliers? | [Constrained optimization and KKT](../constrained-optimization-and-kkt/README.md) |
| How do you use these optimisers in a small project? | [Applications and project](../applications-and-project/README.md) |
| How do second-order and Hessian-free ideas show up in deep-learning practice? | [Deep-learning optimization](../../../deep-learning/optimization/README.md) |

## Key intuition

### Notation at a glance

| You see | It means |
|---|---|
| $A$, $\mathbf{b}$ | the symmetric positive definite matrix and right-hand side of $A\mathbf{x} = \mathbf{b}$. For $f = \frac12\mathbf{x}^\top A\mathbf{x} - \mathbf{b}^\top\mathbf{x}$, $A$ is the Hessian |
| $\mathbf{r} = \mathbf{b} - A\mathbf{x}$ | the residual: how far $\mathbf{x}$ is from solving the system. It equals $-\nabla f$ |
| $`\mathbf{p}_k`$, $\alpha_k$, $\beta_k$ | the $k$-th search direction, the step length along it, and the weight that mixes the old direction into the new one. Directions are **conjugate** if $`\mathbf{p}_i^\top A\mathbf{p}_j = 0`$ |
| $\lVert\mathbf{e}\rVert_A = \sqrt{\mathbf{e}^\top A\mathbf{e}}$ | the "energy" size of an error $`\mathbf{e} = \mathbf{x} - \mathbf{x}^*`$. The bowl is $\frac12\lVert\mathbf{e}\rVert_A^2$ above its bottom |
| $M$ | a preconditioner: a cheap matrix that roughly imitates $A$ |
| $\Delta$, $B$, $m(\mathbf{p})$ | the trust-region radius, the Hessian (or an approximation), and the quadratic model $m(\mathbf{p}) = f + \mathbf{g}^\top\mathbf{p} + \frac12\mathbf{p}^\top B\mathbf{p}$ |
| $\rho$, $\mathbf{p}^U$, $\mathbf{p}^B$ | actual divided by predicted reduction of a step; the best point on the steepest-descent line; the full Newton point |

### 1. A quadratic bowl and a linear system

The cleanest bowl in optimisation is $f(\mathbf{x}) = \frac12\mathbf{x}^\top A\mathbf{x} - \mathbf{b}^\top\mathbf{x}$ with $A$ symmetric and [positive definite](../../linear-algebra/eigenvalues-and-eigenvectors/README.md#2-diagonalization-symmetric-matrices-and-positive-definiteness) (every eigenvalue positive). Differentiating term by term, as in [multivariable calculus](../multivariable-calculus/README.md#3-the-gradient-and-directional-derivatives), gives $\nabla f = A\mathbf{x} - \mathbf{b}$, and the Hessian is $A$ everywhere. The gradient is zero exactly when $A\mathbf{x} = \mathbf{b}$. The bowl has one bottom, so minimising $f$ and solving the linear system are the same job. The **residual** $\mathbf{r} = \mathbf{b} - A\mathbf{x}$ is $-\nabla f$, the steepest-descent direction.

*Example.* Take $\mathbf{b} = (1, 2)$ and

```math
A = \begin{pmatrix} 4 & 1 \\ 1 & 3 \end{pmatrix}, \qquad f(x, y) = 2x^2 + xy + 1.5y^2 - x - 2y.
```

At $`\mathbf{x}_0 = \mathbf{0}`$ the gradient is $(-1, -2)$, so $`\mathbf{r}_0 = (1, 2)`$. The bottom is at $`\mathbf{x}^* = (1/11, 7/11)`$, since $`A\mathbf{x}^* = (4/11 + 7/11,\ 1/11 + 21/11) = (1, 2)`$. Along any direction $\mathbf{p}$ the function $f(\mathbf{x} + \alpha\mathbf{p})$ is a parabola in $\alpha$ with slope $-\mathbf{r}^\top\mathbf{p}$ and curvature $\mathbf{p}^\top A\mathbf{p}$ at $\alpha = 0$, so the exact best step is $`\alpha = \mathbf{r}^\top\mathbf{p}\,/\,\mathbf{p}^\top A\mathbf{p}`$. Steepest descent uses $\mathbf{p} = \mathbf{r}$ every time, and when $\kappa$ is large it zig-zags across the valley, as in [gradient descent](../gradient-descent-and-its-variants/README.md#3-valleys-the-condition-number-and-feature-scaling). The picture shows a cure: two steps along well-chosen directions.

![Contours of a stretched bowl. An orange path of twelve steepest-descent steps zig-zags toward the minimum, while a blue path of two conjugate gradient steps lands on it.](assets/zigzag-vs-cg.png)
*Both paths take the same first step. The second CG step lands exactly on the minimum.*

**Check yourself**

1. For $A = \operatorname{diag}(2, 8)$ and $\mathbf{b} = (4, 8)$, find the minimiser and the residual at $`\mathbf{x}_0 = \mathbf{0}`$.
2. If $A$ had an eigenvalue $-1$, would $f$ still have a minimum?

<details>
<summary>Answers</summary>

1. $A\mathbf{x} = \mathbf{b}$ gives $`\mathbf{x}^* = (2, 1)`$. The residual at $\mathbf{0}$ is $\mathbf{b} = (4, 8)$, and the gradient is $(-4, -8)$.
2. No. Along that eigenvector $f$ behaves like $-\frac12 t^2$ plus a linear term and falls forever. $A\mathbf{x} = \mathbf{b}$ still has a solution, but it is a saddle point.
</details>

### 2. Conjugate directions

Two directions $\mathbf{u}, \mathbf{v}$ are **conjugate** ($A$-orthogonal) when $\mathbf{u}^\top A\mathbf{v} = 0$. For $A = I$ that is the ordinary dot product, so conjugate means perpendicular. For our matrix, $\mathbf{u} = (1, 0)$ and $\mathbf{v} = (-1, 4)$ qualify: $A\mathbf{v} = (0, 11)$ and $\mathbf{u}^\top A\mathbf{v} = 0$, although $\mathbf{u}\cdot\mathbf{v} = -1$. Minimise exactly along $\mathbf{u}$ and then $\mathbf{v}$ from $\mathbf{0}$. First $\alpha = 1/4$, so $`\mathbf{x}_1 = (0.25, 0)`$ and $`\mathbf{r}_1 = (0, 1.75)`$. Then $`\alpha = \mathbf{r}_1^\top\mathbf{v}/\mathbf{v}^\top A\mathbf{v} = 7/44`$ and $`\mathbf{x}_2 = (0.25 - 7/44,\ 28/44) = (1/11, 7/11)`$.

**Why it works.** With $`\mathbf{e} = \mathbf{x} - \mathbf{x}^*`$, we have $`f(\mathbf{x}) = f(\mathbf{x}^*) + \frac12\mathbf{e}^\top A\mathbf{e}`$. Conjugate directions $`\mathbf{p}_0, \dots, \mathbf{p}_{n-1}`$ form a basis, so $`\mathbf{e} = \sum_j c_j\mathbf{p}_j`$, and every cross term $`c_ic_j\,\mathbf{p}_i^\top A\mathbf{p}_j`$ vanishes, leaving $`\tfrac12\mathbf{e}^\top A\mathbf{e} = \tfrac12\sum_j c_j^2\,\mathbf{p}_j^\top A\mathbf{p}_j`$. The bowl splits into $n$ separate parabolas. An exact search along $`\mathbf{p}_j`$ removes the term $`c_j\mathbf{p}_j`$ from the error and leaves the others alone, so after $n$ searches the error is zero. The same fact has a picture. Stretch space with $\mathbf{y} = A^{1/2}\mathbf{x}$ (scale by $\sqrt{\lambda}$ along each eigenvector of $A$). The level sets become circles, and the dot product of $A^{1/2}\mathbf{u}$ and $A^{1/2}\mathbf{v}$ equals $\mathbf{u}^\top A\mathbf{v}$. Conjugate directions are the ordinary perpendicular ones in the stretched geometry.

![Two panels. Left: elliptical contours with two conjugate arrows that do not meet at a right angle. Right: circular contours after stretching, where the same two arrows are perpendicular.](assets/conjugate-directions.png)
*The same two directions in the original coordinates and in the whitened ones.*

For contrast, [Gram-Schmidt](../../linear-algebra/orthogonality-and-gram-schmidt/README.md#3-the-gram-schmidt-process-and-qr) makes vectors perpendicular by subtracting the parts along every earlier vector. Using $\mathbf{u}^\top A\mathbf{v}$ in place of the dot product makes them conjugate, but you would have to keep all earlier directions. CG avoids that, as the next section shows.

**Check yourself**

1. For $`A = \begin{pmatrix}2&1\\1&2\end{pmatrix}`$, are $(1, 0)$ and $(0, 1)$ conjugate? Are $(1, 0)$ and $(1, -2)$?
2. A quadratic has $5$ variables. How many exact searches along conjugate directions are enough? Do five ordinary perpendicular directions do the same?

<details>
<summary>Answers</summary>

1. $A(0, 1) = (1, 2)$ and $(1, 0)\cdot(1, 2) = 1 \ne 0$, so no: perpendicular but not conjugate. $A(1, -2) = (0, -3)$ and $(1, 0)\cdot(0, -3) = 0$, so yes.
2. Five. Ordinary perpendicular directions generally leave cross terms $`\mathbf{p}_i^\top A\mathbf{p}_j \ne 0`$, so a search along one direction disturbs the others.
</details>

### 3. The conjugate gradient algorithm

CG builds conjugate directions as it goes. It starts with steepest descent, and each new direction is the new residual plus a correction that keeps it conjugate to the previous one. It needs only that one previous direction, not all of them.

```text
conjugate gradient for A x = b   (A symmetric positive definite)
  x = x0;  r = b - A x;  p = r
  repeat until the norm of r is small:
      Ap     = A p                       # the only place A is used
      alpha  = (r . r) / (p . Ap)        # exact step along p
      x      = x + alpha p
      r_new  = r - alpha Ap              # reuses Ap, no new product
      beta   = (r_new . r_new) / (r . r)
      p      = r_new + beta p            # new direction, conjugate to the old ones
      r      = r_new
```

Each pass costs one product $A\mathbf{p}$ plus a few vector operations and stores four vectors. The matrix is never factored or inverted: CG only needs a function that returns $A\mathbf{v}$. For a huge sparse $A$ (a few nonzeros per row) that product is cheap, which is where CG shines. [Direct solvers](../../linear-algebra/matrix-operations-and-lu-decomposition/README.md) cost on the order of $n^3$ and fill in the zeros.

*Worked example* on $`A = \begin{pmatrix}4&1\\1&3\end{pmatrix}`$, $\mathbf{b} = (1, 2)$, $`\mathbf{x}_0 = \mathbf{0}`$. Start with $`\mathbf{r}_0 = \mathbf{p}_0 = (1, 2)`$, $`A\mathbf{p}_0 = (6, 7)`$, $`\mathbf{p}_0^\top A\mathbf{p}_0 = 20`$.

- Step 0: $\alpha_0 = 5/20 = 0.25$, so $`\mathbf{x}_1 = (0.25, 0.5)`$ and $`\mathbf{r}_1 = (1, 2) - 0.25(6, 7) = (-0.5, 0.25)`$. Then $\beta_0 = 0.3125/5 = 0.0625$ and $`\mathbf{p}_1 = (-0.5, 0.25) + 0.0625(1, 2) = (-0.4375, 0.375)`$.
- Step 1: $`A\mathbf{p}_1 = (-1.375, 0.6875)`$ and $`\mathbf{p}_1^\top A\mathbf{p}_1 = 0.859375`$, so $\alpha_1 = 0.3125/0.859375 = 4/11$. Then $`\mathbf{x}_2 = (0.25, 0.5) + \frac{4}{11}(-0.4375, 0.375) = (1/11, 7/11)`$ and $`\mathbf{r}_2 = \mathbf{0}`$.

CG reached the exact solution in two steps. Two checks: $`\mathbf{p}_0^\top A\mathbf{p}_1 = -1.375 + 1.375 = 0`$, and $`\mathbf{r}_0\cdot\mathbf{r}_1 = 0`$ (CG's residuals are perpendicular). Steepest descent shares step 0, then takes $`\mathbf{p} = \mathbf{r}_1`$ with $\alpha = 1/3$ and lands on $(0.083, 0.583)$: close, not exact.

**Check yourself**

1. Run CG by hand on $`A = \begin{pmatrix}2&1\\1&2\end{pmatrix}`$, $\mathbf{b} = (3, 0)$ from $\mathbf{0}$. Give $\alpha_0$, $`\mathbf{x}_1`$, and the final $\mathbf{x}$.
2. For the same $A$ and $\mathbf{b} = (1, 1)$, how many steps does CG need, and why?

<details>
<summary>Answers</summary>

1. $`\mathbf{r}_0 = \mathbf{p}_0 = (3, 0)`$, $`A\mathbf{p}_0 = (6, 3)`$, so $\alpha_0 = 9/18 = 1/2$ and $`\mathbf{x}_1 = (1.5, 0)`$. Then $`\mathbf{r}_1 = (0, -1.5)`$, $\beta_0 = 0.25$, $`\mathbf{p}_1 = (0.75, -1.5)`$, $\alpha_1 = 2/3$, and $`\mathbf{x}_2 = (2, -1)`$. Check: $`A\mathbf{x}_2 = (3, 0)`$.
2. One. $(1, 1)$ is an eigenvector of $A$ (eigenvalue $3$), so $`A\mathbf{p}_0 = 3\mathbf{p}_0`$ and the first step lands on $(1/3, 1/3)$.
</details>

### 4. How fast, and what can go wrong

In exact arithmetic CG finishes in at most $n$ steps, but with $n$ near a million you want a good answer much sooner. Measure progress by the energy size $\lVert\mathbf{e}\rVert_A$. With $\kappa = \lambda_{\max}/\lambda_{\min}$,

$$\lVert\mathbf{e}_k\rVert_A \le 2\left(\frac{\sqrt\kappa - 1}{\sqrt\kappa + 1}\right)^{k}\lVert\mathbf{e}_0\rVert_A, \qquad\text{while steepest descent gets}\quad \left(\frac{\kappa - 1}{\kappa + 1}\right)^{k}.$$

In plain words, CG pays $\sqrt\kappa$ where steepest descent pays $\kappa$. For $\kappa = 100$ the factors are $0.82$ against $0.98$ per step, so shrinking the error about $100$ times takes roughly $23$ steps against $230$. For $\kappa = 10^4$ it is about $230$ against $23{,}000$.

The bound sees only $\lambda_{\min}$ and $\lambda_{\max}$. CG does better when eigenvalues are **clustered**: with $d$ distinct eigenvalues it finishes in at most $d$ steps, and a few tight clusters behave almost like a few values. After $k$ steps the iterate is the best point in $`\mathbf{x}_0 + \operatorname{span}\{\mathbf{r}_0, A\mathbf{r}_0, \dots, A^{k-1}\mathbf{r}_0\}`$, a **Krylov subspace**, so more steps never hurt. **Round-off:** floating-point numbers carry finite precision, so the recurrences drift and the directions slowly lose conjugacy. The "at most $n$ steps" promise is about exact arithmetic. In practice you stop when $\lVert\mathbf{r}\rVert$ drops below a tolerance times $\lVert\mathbf{b}\rVert$, which for ill-conditioned problems can take more than $n$ steps.

**Preconditioning.** When $\kappa$ is large, change the problem. A **preconditioner** $M$ is a symmetric positive definite matrix that roughly imitates $A$ and is cheap to invert, so CG behaves as if the matrix were $M^{-1}A$, with a smaller $\kappa$. Three lines change: $\mathbf{z} = M^{-1}\mathbf{r}$, then $\alpha = \mathbf{r}^\top\mathbf{z}/\mathbf{p}^\top A\mathbf{p}$ and $`\beta = \mathbf{r}_{\text{new}}^\top\mathbf{z}_{\text{new}}/\mathbf{r}^\top\mathbf{z}`$, with $`\mathbf{p} = \mathbf{z}_{\text{new}} + \beta\mathbf{p}`$. The simplest choice is **Jacobi**, $M = \operatorname{diag}(A)$. For $`A = \begin{pmatrix}100&1\\1&1\end{pmatrix}`$ we have $\kappa \approx 101$. Scaling by the diagonal gives $`\begin{pmatrix}1&0.1\\0.1&1\end{pmatrix}`$, with eigenvalues $0.9$ and $1.1$, so $\kappa \approx 1.22$. $M = A$ would be perfect but pointless, because applying $M^{-1}$ would mean solving the original problem.

**Check yourself**

1. For $\kappa = 400$, how many steps do the factors give for CG, and for steepest descent, to shrink the error $100$ times?
2. $A = \operatorname{diag}(1, 10^4)$. What does Jacobi preconditioning do?

<details>
<summary>Answers</summary>

1. CG: the factor is $19/21 \approx 0.905$, so $\ln 100/\ln(21/19) \approx 46$. Steepest descent: $399/401$, so $\ln 100/\ln(401/399) \approx 920$.
2. Here $M = A$, so $M^{-1}A = I$ with $\kappa = 1$ and preconditioned CG finishes in one step. For a non-diagonal $A$, Jacobi only removes the effect of badly scaled rows.
</details>

### 5. Nonlinear conjugate gradient

Most functions are not quadratic, but near a minimum they look like one. **Nonlinear CG** keeps the structure and replaces the parts that needed $A$. The residual becomes the negative gradient $-\mathbf{g}$. The step length comes from a line search that enforces the Wolfe conditions (from the [previous topic](../newton-and-quasi-newton-methods/README.md)), because no formula with $A$ is available. And $\beta$ is built from gradients alone, with $\mathbf{g}$ the old gradient and $`\mathbf{g}_{\text{new}}`$ the new one:

$$\beta^{FR} = \frac{\mathbf{g}_{\text{new}}\cdot\mathbf{g}_{\text{new}}}{\mathbf{g}\cdot\mathbf{g}}\ \ \text{(Fletcher-Reeves)}, \qquad \beta^{PR} = \frac{\mathbf{g}_{\text{new}}\cdot(\mathbf{g}_{\text{new}} - \mathbf{g})}{\mathbf{g}\cdot\mathbf{g}}\ \ \text{(Polak-Ribiere)}.$$

```text
nonlinear CG (Polak-Ribiere+)
  x = x0;  g = gradient at x;  p = -g
  repeat until the norm of g is small:
      alpha  = step from a line search along p
      x      = x + alpha p
      g_new  = gradient at x
      beta   = max(0, g_new . (g_new - g) / (g . g))      # Fletcher-Reeves: (g_new . g_new) / (g . g)
      p      = -g_new + beta p
      if g_new . p >= 0:  p = -g_new                      # not downhill: restart
      g      = g_new
```

On a quadratic with exact line searches both formulas give the $\beta$ of section 3. In our example it is $0.0625$ either way, because the gradients are perpendicular. In general $\beta^{FR}$ is large when the gradient has not shrunk, and $\beta^{PR}$ is near zero when two successive gradients are almost equal (progress has stalled), which restarts with steepest descent. The "+" clips a negative $\beta$ to zero. Many codes also restart every $n$ steps.

Memory decides who wins at scale. Gradient descent and nonlinear CG store $O(n)$ numbers and use only gradients, but CG converges far better in valleys. L-BFGS keeps a few recent gradient differences ($O(mn)$ with $m$ around $5$ to $20$), BFGS a dense $n \times n$ matrix ($`O(n^2)`$), and Newton needs the Hessian and a linear solve. So nonlinear CG sits between gradient descent and BFGS: no Hessian, no stored matrix, much faster than plain descent.

**Check yourself**

1. With $\mathbf{g} = (2, 0)$ and $`\mathbf{g}_{\text{new}} = (1, 1)`$, compute $\beta^{FR}$ and $\beta^{PR}$.
2. Why can nonlinear CG not use $\alpha = \mathbf{r}^\top\mathbf{p}/\mathbf{p}^\top A\mathbf{p}$?

<details>
<summary>Answers</summary>

1. $\beta^{FR} = 2/4 = 0.5$. $\beta^{PR} = (1, 1)\cdot(-1, 1)/4 = 0$, so Polak-Ribiere forgets the old direction and takes a steepest-descent step.
2. There is no constant $A$. The curvature changes from point to point, so the step comes from a line search that only evaluates $f$ and its gradient.
</details>

### 6. Trust regions: choose the radius first

A line-search method picks a direction, then asks how far to go. A **trust-region** method asks the other way round: how far do I trust my local picture? It fixes that distance $\Delta$ first, then finds the best direction within it. Recap of the previous topic: the Newton step minimises a quadratic model, which is only a good picture near the current point, and backtracking line search keeps the Newton direction and shrinks the length until $f$ drops enough. A trust region instead shrinks the allowed length and recomputes the direction.

At $\mathbf{x}$ with gradient $\mathbf{g}$ and Hessian (or approximation) $B$, the second-order [Taylor model](../derivatives-and-taylor-series/README.md) is $m(\mathbf{p}) = f(\mathbf{x}) + \mathbf{g}^\top\mathbf{p} + \tfrac12\mathbf{p}^\top B\mathbf{p}$. The step minimises $m(\mathbf{p})$ subject to $\lVert\mathbf{p}\rVert \le \Delta$. Then we ask whether the model told the truth, comparing what happened with what was promised, $\rho = \dfrac{f(\mathbf{x}) - f(\mathbf{x} + \mathbf{p})}{m(\mathbf{0}) - m(\mathbf{p})}$. A value near $1$ means the model was honest. A small or negative $\rho$ means $f$ fell less than predicted, or rose. So: shrink the radius when the model was poor, grow it when the model was good and the boundary held us back, and accept a step only if $f$ really dropped.

```text
trust region (radius Delta, maximum Delta_max, threshold rho_min such as 0.15; common choices, not laws)
  repeat until the norm of the gradient is small:
      p   = (approximate) minimiser of m(p) with norm(p) <= Delta
      rho = (f(x) - f(x + p)) / (m(0) - m(p))
      if rho < 1/4:                              Delta = Delta / 4
      else if rho > 3/4 and norm(p) == Delta:    Delta = min(2 Delta, Delta_max)
      if rho > rho_min:  x = x + p               # otherwise reject: stay and retry smaller
```

**Check yourself**

1. $f(\mathbf{x}) = 5$, $f(\mathbf{x} + \mathbf{p}) = 6$, $m(\mathbf{0}) = 5$, $m(\mathbf{p}) = 3$. Compute $\rho$ and say what happens.
2. $\rho = 0.95$. What happens to $\Delta$ if $\lVert\mathbf{p}\rVert = \Delta$, and if $\lVert\mathbf{p}\rVert < \Delta$?

<details>
<summary>Answers</summary>

1. Actual reduction $5 - 6 = -1$, predicted $5 - 3 = 2$, so $\rho = -0.5$. Reject the step and shrink $\Delta$ to a quarter.
2. Accept either way. If the step touched the boundary, double $\Delta$. If it stopped inside, the radius was not the limit, so keep it.
</details>

### 7. The Cauchy point and the dogleg

Solving the subproblem exactly is hard work, so practical methods settle for a good approximate answer. Two cheap ones come with a picture. Along the steepest-descent line the model is a parabola in the step length $t$: $`m(-t\mathbf{g}) = f - t\,\lVert\mathbf{g}\rVert^2 + \frac12t^2\,\mathbf{g}^\top B\mathbf{g}`$. If $\mathbf{g}^\top B\mathbf{g} > 0$ its bottom is the point $\mathbf{p}^U = -\frac{\mathbf{g}^\top\mathbf{g}}{\mathbf{g}^\top B\mathbf{g}}\mathbf{g}$. The **Cauchy point** is $\mathbf{p}^U$ if it lies inside the circle of radius $\Delta$, otherwise the spot where the line leaves the circle. If $\mathbf{g}^\top B\mathbf{g} \le 0$ the parabola never turns up, so go all the way to the circle.

The **dogleg** (a bent golf hole) does better when $B$ is positive definite. It walks from the current point to $\mathbf{p}^U$, then straight toward the full Newton point $\mathbf{p}^B = -B^{-1}\mathbf{g}$, and stops where the path meets the circle. If $\lVert\mathbf{p}^B\rVert \le \Delta$ it takes the Newton step. If $\lVert\mathbf{p}^U\rVert \ge \Delta$ it takes the Cauchy step $`-\Delta\,\mathbf{g}/\lVert\mathbf{g}\rVert`$. Otherwise it takes $\mathbf{p}^U + \tau(\mathbf{p}^B - \mathbf{p}^U)$ with $\tau \in [0, 1]$ set so the length is exactly $\Delta$, a quadratic equation in $\tau$.

![Contours of a quadratic model, a dashed circle of radius Delta, and a blue bent path from the current point through the Cauchy point toward the Newton point, ending on the circle at the dogleg step.](assets/trust-region-dogleg.png)
*The dogleg blends the safe steepest-descent move with the ambitious Newton move, and the radius decides where to stop.*

*Example.* $\mathbf{g} = (4, 4)$, $B = \operatorname{diag}(1, 4)$. Then $\mathbf{g}^\top\mathbf{g} = 32$ and $\mathbf{g}^\top B\mathbf{g} = 80$, so $\mathbf{p}^U = (-1.6, -1.6)$ (length $2.26$) and $\mathbf{p}^B = (-4, -1)$ (length $4.12$). For $\Delta = 1$ the Cauchy step is $(-0.707, -0.707)$. For $\Delta = 3$ the equation $6.12\tau^2 + 5.76\tau - 3.88 = 0$ gives $\tau \approx 0.454$ and the step $(-2.69, -1.33)$. For $\Delta = 5$ the Newton step $(-4, -1)$ fits.

**Check yourself**

1. In the example, which case applies for $\Delta = 2$, and what is the step?
2. Why does the dogleg need $B$ positive definite?

<details>
<summary>Answers</summary>

1. $\lVert\mathbf{p}^U\rVert = 2.26 > 2$, so the Cauchy step: $`-2\,(4, 4)/\lVert(4, 4)\rVert = (-1.414, -1.414)`$.
2. It uses $\mathbf{p}^B = -B^{-1}\mathbf{g}$, which minimises the model only when $B$ is positive definite, and it divides by $\mathbf{g}^\top B\mathbf{g}$, which must be positive.
</details>

### 8. A trust-region run, saddle points, and Steihaug-CG

*A run.* Minimise $f(x, y) = \sqrt{1 + x^2} + 2y^2$ (bottom at $(0, 0)$, $f = 1$) from $(3, 1)$ with $\Delta = 5$ and the true Hessian $B = \operatorname{diag}\bigl((1 + x^2)^{-3/2},\ 4\bigr)$. The $x$ part flattens far from $0$, so the model is badly wrong there. At $(3, 1)$: $\mathbf{g} = (0.949, 4)$ and $B = \operatorname{diag}(0.0316, 4)$, so $\mathbf{p}^B = (-30, -1)$ and $\mathbf{p}^U = (-0.250, -1.056)$, of lengths $30$ and $1.09$. Since $1.09 < 5 < 30$ this is the dogleg case, with $\tau = 0.156$ and $\mathbf{p} = (-4.889, -1.047)$. The model predicts a drop of $6.256$, the real drop is $5.162 - 2.142 = 3.020$, so $\rho = 0.48$. The first three iterations, with what the rules do, are below. After them the model is good, the steps are Newton steps, and the iterates reach $(0, 0)$ within a few more iterations. Plain Newton from $(3, 1)$ would jump to $x = -27$ and raise $f$ from $5.16$ to $27.0$.

| Iteration | $\mathbf{x}$ | $\Delta$ | step | predicted | actual | $\rho$ | decision |
|---|---|---|---|---|---|---|---|
| 0 | $(3, 1)$ | $5$ | dogleg | $6.256$ | $3.020$ | $0.48$ | accept, $\Delta$ stays |
| 1 | $(-1.889, -0.047)$ | $5$ | dogleg | $2.749$ | $-1.489$ | $-0.54$ | reject, $\Delta \to 1.25$ |
| 2 | $(-1.889, -0.047)$ | $1.25$ | Cauchy | $0.917$ | $0.849$ | $0.93$ | accept, $\Delta \to 2.5$ |

*Saddle points.* Take $f = x^2 - y^2$, with indefinite Hessian $\operatorname{diag}(2, -2)$. From $(1, 1)$ plain Newton jumps to $(0, 0)$, a saddle where the gradient is zero and the method stops, although $f$ falls forever along $y$. With a negative eigenvalue the model is unbounded below, so a trust-region step lies on the circle and rides the downhill direction. For $\Delta = 1$ the step $(-0.707, 0.707)$ takes $f$ from $0$ to $-2.83$, exactly as predicted ($\rho = 1$).

*Steihaug-CG* joins the two halves of this topic. To solve the subproblem for a large $B$, run CG on $B\mathbf{p} = -\mathbf{g}$ and watch for trouble. It needs only products $B\mathbf{d}$, so $B$ is never stored, its first step is the Cauchy point, and it stops at negative curvature and at the wall, so it never leaves the region. That is one reason trust-region Newton-CG methods scale to large problems.

```text
Steihaug-CG (approximately minimise m(p) with norm(p) <= Delta)
  p = 0;  q = g;  d = -q                  # q is the model's gradient, so q = -r of section 1
  repeat:
      if d . (B d) <= 0:  move p along d to the circle and stop      # zero or negative curvature
      alpha = (q . q) / (d . B d)
      if norm(p + alpha d) >= Delta:  move p along d to the circle and stop     # hit the wall
      p = p + alpha d;  q_new = q + alpha (B d)
      if norm(q_new) is tiny:  stop
      d = -q_new + ((q_new . q_new) / (q . q)) d;  q = q_new
```

| | Line search | Trust region |
|---|---|---|
| Decides first | the direction | the maximum step length $\Delta$ |
| Then decides | the step length along it | the best direction within $\Delta$ |
| Indefinite $B$ | needs a fix to get a descent direction | handled by the model and the boundary |
| A bad step, and the test | shrink the length, same direction (Armijo, Wolfe) | shrink $\Delta$, new direction (the ratio $\rho$) |
| Typical solvers | BFGS, L-BFGS, nonlinear CG | dogleg, Steihaug-CG (`trust-ncg`), `trust-exact` |

**Check yourself**

1. Newton on $f = x^2 - y^2$ starts at $(0.5, 0.5)$. Where does it land, and is that a minimum?
2. In Steihaug-CG the first direction has $\mathbf{d}^\top B\mathbf{d} \le 0$. What does the method do?

<details>
<summary>Answers</summary>

1. $\mathbf{g} = (1, -1)$, so $\mathbf{p} = -B^{-1}\mathbf{g} = (-0.5, -0.5)$ and it lands at $(0, 0)$, a saddle, not a minimum.
2. It moves along $\mathbf{d}$ (steepest descent for the model) until it reaches the circle of radius $\Delta$, and stops there.
</details>

## The same ideas in Python/NumPy

First CG with only a matrix-vector product, run on the hand example of section 3. The same function serves the ridge example below.

```python
import numpy as np

def cg(matvec, b, tol=1e-10, maxit=1000):
    x, r = np.zeros_like(b), b.copy()
    p, rs = r.copy(), r @ r
    for k in range(maxit):
        if np.sqrt(rs) <= tol * np.linalg.norm(b):
            break
        Ap = matvec(p)
        alpha = rs / (p @ Ap)
        x += alpha * p
        r -= alpha * Ap
        rs, rs_old = r @ r, rs
        p = r + (rs / rs_old) * p
    return x, k

A = np.array([[4.0, 1.0], [1.0, 3.0]])
b = np.array([1.0, 2.0])
x, steps = cg(lambda v: A @ v, b)
print("x =", x.round(4), " steps:", steps, " same as np.linalg.solve:", np.allclose(x, np.linalg.solve(A, b)))
```

```text
x = [0.0909 0.6364]  steps: 2  same as np.linalg.solve: True
```

Next the dogleg step for the example of section 7, at four radii.

```python
def dogleg(g, B, delta):
    p_newton = -np.linalg.solve(B, g)
    if np.linalg.norm(p_newton) <= delta:
        return p_newton
    p_u = -(g @ g) / (g @ B @ g) * g                       # best point on the steepest-descent line
    if np.linalg.norm(p_u) >= delta:
        return -delta * g / np.linalg.norm(g)              # Cauchy step on the circle
    d = p_newton - p_u                                     # walk from p_u toward the Newton point
    a, b2, c = d @ d, 2 * p_u @ d, p_u @ p_u - delta**2    # until the length equals delta
    tau = (-b2 + np.sqrt(b2**2 - 4 * a * c)) / (2 * a)
    return p_u + tau * d

g, B = np.array([4.0, 4.0]), np.diag([1.0, 4.0])
for delta in [1.0, 2.0, 3.0, 5.0]:
    print("Delta =", delta, " step =", dogleg(g, B, delta).round(3))
```

```text
Delta = 1.0  step = [-0.707 -0.707]
Delta = 2.0  step = [-1.414 -1.414]
Delta = 3.0  step = [-2.69  -1.327]
Delta = 5.0  step = [-4. -1.]
```

## Common mistakes

- **Using CG on a matrix that is not symmetric positive definite.** The formulas divide by $\mathbf{p}^\top A\mathbf{p}$, which can be zero or negative otherwise. For least squares apply CG to $X^\top X + \lambda I$, not to $X$.
- **Counting on $n$ steps in floating point.** The guarantee is for exact arithmetic. Stop on the residual, and add a preconditioner when the count is large.
- **Misreading $\rho$ and the radius.** $\rho > 1$ is good news ($f$ fell more than predicted). Only a small or negative $\rho$ is bad. Never growing $\Delta$ forces tiny steps, and growing it after a step that stayed inside the circle is pointless.
- **Using the dogleg with an indefinite $B$.** Its formulas assume positive definiteness. Use Steihaug-CG or an exact trust-region solver.
- **Running nonlinear CG without restarts or a proper line search.** Polak-Ribiere can stall without the $\max(0, \cdot)$ clip, and a poor step length destroys the conjugacy CG relies on.

## Why this matters for AI/ML

- **Ridge regression and least squares.** The system $(X^\top X + \lambda I)\mathbf{w} = X^\top\mathbf{y}$ is a symmetric positive definite $A\mathbf{x} = \mathbf{b}$, the [normal equations](../../linear-algebra/projections-and-least-squares/README.md#3-least-squares-and-fitting-models) with a ridge term. CG solves it with products $X^\top(X\mathbf{v})$, so it never forms $X^\top X$ or an inverse, and it can stop early when the data matrix is huge or sparse.
- **Large sparse systems.** `scipy.sparse.linalg.cg` solves $A\mathbf{x} = \mathbf{b}$ for sparse or matrix-free $A$ (a `LinearOperator`), with an optional preconditioner `M` that should approximate the inverse of $A$. In the notebook, a Jacobi preconditioner cuts the iterations on a badly scaled sparse system by a large factor.
- **Hessian-free optimisation.** Martens (2010) trained deep networks by running a few CG steps per update on curvature-vector products, computed without ever building the matrix. His method also adjusts a damping term using a ratio like $\rho$, a relative of the trust-region idea. Most deep-learning practice still uses first-order methods such as Adam (see [deep-learning optimization](../../../deep-learning/optimization/README.md)).
- **Limiting how far a policy moves.** In reinforcement learning, TRPO (Schulman et al., 2015) maximises improvement subject to a limit on how much the new policy may differ from the old one, a trust region in policy space. Its practical algorithm uses CG to approximately solve a linear system built from the policy's curvature. PPO's clipped objective is a cheaper cousin: no constraint solve, only a clip that discourages large policy changes.
- **Choosing a solver in SciPy.** `minimize` offers `"CG"` (nonlinear CG), `"BFGS"`, `"L-BFGS-B"`, and the trust-region family `"dogleg"`, `"trust-ncg"`, `"trust-exact"`, `"trust-krylov"`. Nonlinear CG or L-BFGS suit large problems where only gradients are cheap, `trust-ncg` suits problems with Hessian-vector products, and `trust-exact` suits small problems with a Hessian.

### Ridge regression by conjugate gradient

The function `cg` from above, checked against `np.linalg.solve` and `scipy.sparse.linalg.cg`. The data are invented: $2000$ examples, $300$ features with scales from $1$ to $5$, and $\lambda = 1$.

```python
from scipy.sparse.linalg import LinearOperator, cg as scipy_cg

rng = np.random.default_rng(1)
n_samples, n_features, lam = 2000, 300, 1.0
X = rng.normal(size=(n_samples, n_features)) * np.linspace(1, 5, n_features)   # feature scales differ
y = X @ rng.normal(size=n_features) + rng.normal(scale=2.0, size=n_samples)
matvec = lambda v: X.T @ (X @ v) + lam * v                                      # never forms X^T X
w_solve = np.linalg.solve(X.T @ X + lam * np.eye(n_features), X.T @ y)
w_cg, its = cg(matvec, X.T @ y)
w_sp, info = scipy_cg(LinearOperator((n_features,) * 2, matvec=matvec), X.T @ y, rtol=1e-10, maxiter=1000)
print("CG iterations:", its, "for", n_features, "unknowns; kappa = %.1f" % np.linalg.cond(X.T @ X + lam * np.eye(n_features)))
print("CG vs solve:", np.allclose(w_cg, w_solve), " scipy cg vs solve:", np.allclose(w_sp, w_solve, atol=1e-6), " info:", info)
```

```text
CG iterations: 66 for 300 unknowns; kappa = 42.0
CG vs solve: True  scipy cg vs solve: True  info: 0
```

CG needed about a fifth of the number of unknowns, with no inverse and no $X^\top X$.

### A dogleg trust region from scratch

This reuses `dogleg` and the section 6 rules, runs on Rosenbrock (a curved valley with its minimum at $`(1, 1)`$) from $(-1.2, 1)$ with the exact Hessian, and is checked against SciPy. The `dogleg`, `trust-ncg` (Steihaug-CG), and `trust-exact` methods need the Hessian, and `CG` is nonlinear CG.

```python
from scipy.optimize import minimize, rosen, rosen_der, rosen_hess

def trust_region(f, grad, hess, x0, delta=1.0, delta_max=100.0, accept=0.15, tol=1e-8, max_iter=200):
    x, radii = np.array(x0, dtype=float), []
    for _ in range(max_iter):
        g, B = grad(x), hess(x)
        if np.linalg.norm(g) < tol:
            break
        p = dogleg(g, B, delta)
        rho = (f(x) - f(x + p)) / -(g @ p + 0.5 * p @ B @ p)
        radii.append(delta)
        if rho < 0.25:
            delta *= 0.25
        elif rho > 0.75 and np.isclose(np.linalg.norm(p), delta):
            delta = min(2 * delta, delta_max)
        if rho > accept:
            x = x + p
    return x, radii

x_tr, radii = trust_region(rosen, rosen_der, rosen_hess, [-1.2, 1.0])
print("from scratch:", x_tr.round(6), " iterations", len(radii), " radius from", min(radii), "to", max(radii))
for method in ["CG", "dogleg", "trust-ncg", "trust-exact"]:
    kw = {"hess": rosen_hess} if method != "CG" else {}
    res = minimize(rosen, [-1.2, 1.0], jac=rosen_der, method=method, tol=1e-8, **kw)
    print(f"scipy {method:11s} iterations {res.nit:3d}  agree with ours: {np.allclose(res.x, x_tr, atol=1e-6)}")
```

```text
from scratch: [1. 1.]  iterations 24  radius from 0.125 to 1.0
scipy CG          iterations  37  agree with ours: True
scipy dogleg      iterations  24  agree with ours: True
scipy trust-ncg   iterations  30  agree with ours: True
scipy trust-exact iterations  25  agree with ours: True
```

The radius dropped to $0.125$ and recovered, the rejection and recovery of section 8 on a curved valley. The trust-region methods used fewer iterations than CG, but each needs a Hessian.

## Summary

- Minimising $\frac12\mathbf{x}^\top A\mathbf{x} - \mathbf{b}^\top\mathbf{x}$ with $A$ symmetric positive definite is the same as solving $A\mathbf{x} = \mathbf{b}$, and the residual is the negative gradient.
- Directions with $`\mathbf{p}_i^\top A\mathbf{p}_j = 0`$ split the bowl into independent parabolas, so $n$ exact searches finish the job. CG builds them with one matrix-vector product per step and tiny memory, and its error shrinks like $\bigl(\frac{\sqrt\kappa - 1}{\sqrt\kappa + 1}\bigr)^k$, helped by clustered eigenvalues and preconditioning.
- A trust-region method fixes a radius $\Delta$, minimises a quadratic model inside it (Cauchy point, dogleg, or Steihaug-CG), and adjusts $\Delta$ from $\rho$. It copes with indefinite Hessians where plain Newton heads for saddles. In AI, CG solves ridge and sparse systems and powers Hessian-free training, and trust regions limit policy changes in TRPO.

## Further reading

Chapter pointers and free links are in [resources.md](resources.md).

## Practice

- [Notebook](notebook.ipynb): the experiments behind this page, plus a sparse system, nonlinear CG on Rosenbrock, and a SciPy comparison. It follows the lesson:

  | Lesson section | Notebook section |
  |---|---|
  | 1 to 3. Quadratic, conjugate directions, the algorithm | 1. Quadratic and linear system, 2. Zig-zag against CG, 3. Conjugate directions, 4. CG from scratch |
  | 4 and 5. Speed, preconditioning, nonlinear CG | 5. Condition number and clustered eigenvalues, 6. Jacobi preconditioning, 7. A sparse system, 8. Ridge regression by CG, 9. Nonlinear CG on Rosenbrock |
  | 6 to 8. Trust regions | 10. The trust-region picture, 11. Trust regions in action, 12. A comparison with `scipy.optimize.minimize` |

- [Exercises](exercises/problems.md) (with [solutions](exercises/solutions.md)): ten problems, easy to harder.
- [Assignment](assignment.md): solve a sparse positive definite system with CG with and without a preconditioner, minimise a test function with your own trust-region method, and compare iterations and matrix-vector products.

---

[← Previous: Newton and Quasi Newton Methods](../newton-and-quasi-newton-methods/README.md) | [Next: Constrained Optimization and KKT →](../constrained-optimization-and-kkt/README.md)
