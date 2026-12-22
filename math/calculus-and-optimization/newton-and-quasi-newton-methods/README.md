# Newton and Quasi Newton Methods

**Course:** [Calculus and Optimization](../README.md) · **Hands-on:** [notebook.ipynb](notebook.ipynb) · **Practice:** [exercises](exercises/problems.md), [assignment](assignment.md)

Gradient descent only looks at the slope, so on a long narrow valley it zig-zags for hundreds of steps. Newton's method also looks at the curvature. It replaces the function by the parabola (or bowl) that fits it at your feet and jumps straight to the bottom of that bowl, and near a minimum the number of correct digits roughly doubles with every step. The price is the Hessian: for a model with a million parameters it has a trillion entries. This topic builds Newton's method from a one-variable tangent line, shows where it fails, adds line search to make steps safe, and then meets the quasi-Newton methods (BFGS and L-BFGS), which learn the curvature from gradients alone and keep most of the speed at a fraction of the cost.

## Learning goals

By the end of this topic you can:

- run Newton's method by hand for root finding and for minimisation in one variable, and say why the error roughly squares at each step;
- predict when Newton's method fails (negative curvature, flat starts, cycles, saddle points) and repair it with a step length and with $\mu I$;
- compute a Newton step in many variables by solving $H\mathbf{d} = -\nabla f$, and explain why it needs one step on a quadratic and ignores the condition number;
- implement backtracking line search, state the Armijo and Wolfe conditions, and apply them to a step;
- write the secant equation and the BFGS update, check $\mathbf{s}^\top\mathbf{y} > 0$, and carry out a BFGS step by hand;
- compare gradient descent, Newton, BFGS, and L-BFGS by memory, cost per step, and speed, and fit a logistic regression with Newton's method.

## Prerequisites

- Derivatives and the second-order Taylor model from [Derivatives and Taylor series](../derivatives-and-taylor-series/README.md); the gradient, Hessian, and condition number from [Multivariable calculus](../multivariable-calculus/README.md); the learning rate and the zig-zag from [Gradient descent and its variants](../gradient-descent-and-its-variants/README.md).
- From linear algebra: solving $A\mathbf{x} = \mathbf{b}$ by elimination ([Matrix operations and LU decomposition](../../linear-algebra/matrix-operations-and-lu-decomposition/README.md)) and eigenvalues of symmetric matrices ([Eigenvalues and eigenvectors](../../linear-algebra/eigenvalues-and-eigenvectors/README.md)). Basic Python and NumPy come from [Python Basics](../../../getting-started/python-basics/README.md).

## Outline

- [Notation at a glance](#notation-at-a-glance)
- [1. Newton's method for roots](#1-newtons-method-for-roots)
- [2. Newton's method for minimising](#2-newtons-method-for-minimising)
- [3. When one-variable Newton goes wrong](#3-when-one-variable-newton-goes-wrong)
- [4. Newton's method in many variables](#4-newtons-method-in-many-variables)
- [5. Why Newton beats the zig-zag, and what it costs](#5-why-newton-beats-the-zig-zag-and-what-it-costs)
- [6. Non-convex trouble: damping and shifting the Hessian](#6-non-convex-trouble-damping-and-shifting-the-hessian)
- [7. Line search: Armijo and Wolfe](#7-line-search-armijo-and-wolfe)
- [8. Quasi-Newton: learning curvature from gradients](#8-quasi-newton-learning-curvature-from-gradients)
- [9. BFGS](#9-bfgs)
- [10. L-BFGS and how the methods compare](#10-l-bfgs-and-how-the-methods-compare)
- [The same ideas in Python/NumPy](#the-same-ideas-in-pythonnumpy)
- [Common mistakes](#common-mistakes)
- [Why this matters for AI/ML](#why-this-matters-for-aiml)

> [!NOTE]
> **Concept ownership.** This topic teaches Newton's method (root finding and optimisation), damped Newton, line search (Armijo and Wolfe), the secant method, quasi-Newton methods, BFGS, and L-BFGS in full. Later topics recap them and link back (see the [ownership map](../../../docs/design-notes.md)).

**What this topic leaves for later.**

| Question | Where it is answered |
|---|---|
| How do you solve huge quadratic problems without forming the Hessian, and control the step with a trust region? | [Conjugate gradient and trust region](../conjugate-gradient-and-trust-region/README.md) |
| How do you minimise while obeying a constraint? | [Constrained optimization and KKT](../constrained-optimization-and-kkt/README.md) |
| How do second-order ideas show up when training deep networks? | [Deep-learning optimization](../../../deep-learning/optimization/README.md) |

## Key intuition

### Notation at a glance

| You see | It means |
|---|---|
| $\mathbf{d}$, $\alpha$ | a step (search direction) and the step length: we move $\alpha\mathbf{d}$. The Newton step is $\mathbf{d} = -H^{-1}\nabla f$ and full Newton has $\alpha = 1$ |
| $\mu$ ("mu") | a damping number added to the diagonal, $H + \mu I$ |
| $c_1$, $c_2$, $\tau$ | the Armijo constant (about $10^{-4}$), the Wolfe constant (about $0.9$), and the backtracking shrink factor (often $0.5$) |
| $\mathbf{s}$, $\mathbf{y}$ | the last move $`\mathbf{s} = \mathbf{x}_{k+1} - \mathbf{x}_k`$ and the last change of gradient $`\mathbf{y} = \nabla f(\mathbf{x}_{k+1}) - \nabla f(\mathbf{x}_k)`$ |
| $M$, $C$, $\rho$ | a guess for the Hessian, a guess for its inverse ($C \approx M^{-1}$), and the number $1/(\mathbf{y}^\top\mathbf{s})$ (unrelated to the $\rho$ of RMSProp) |

### 1. Newton's method for roots

Take a different question first: where does $g(x) = 0$? Stand at $x_k$. The curve is hard, but its **tangent line** $y = g(x_k) + g'(x_k)(x - x_k)$ is easy. Slide down that line to where it crosses zero and call that point the next guess:

$$x_{k+1} = x_k - \frac{g(x_k)}{g'(x_k)}.$$

*Example: the square root of 2.* It is the positive root of $g(x) = x^2 - 2$, with $g'(x) = 2x$. The update is $x \leftarrow x - \frac{x^2-2}{2x} = \frac12\left(x + \frac2x\right)$, an average of $x$ and $2/x$. From $x_0 = 1$: $x_1 = 1.5$, $x_2 = \frac12(1.5 + 1.3333) = 1.416667$, $x_3 = 1.414216$. The errors $\lvert x_k - \sqrt2\rvert$ are $4\cdot10^{-1},\ 9\cdot10^{-2},\ 2.5\cdot10^{-3},\ 2.1\cdot10^{-6},\ 1.6\cdot10^{-12}$, which is $0, 1, 2, 5, 11$ correct digits.

![Left: the curve x squared minus 2 with orange tangent lines that cross zero at x equal 1.5 and then near 1.4167. Right: the curve x to the fourth over 4 minus x, an orange parabola touching it at x equal 2, and a jump to the bottom of that parabola.](assets/newton-tangent-and-parabola.png)
*Left: each tangent line crosses zero close to the root. Right (section 2): the same idea for minimising, with a parabola in place of a line.*

The number of correct digits roughly doubles each step. That is **quadratic convergence**: near a root where $g'$ is not zero, the new error is about a constant times the old error squared (here the constant is about $0.35$), so $10^{-3}$ becomes about $10^{-6}$, then $10^{-12}$. Gradient descent, by contrast, only shrinks the error by a fixed fraction per step. The guarantee is local: it holds once you are close.

**Check yourself:** (1) Do one Newton step for $g(x) = x^2 - 9$ from $x_0 = 4$. (2) The error is $10^{-3}$ and the convergence is quadratic. Roughly what are the errors after the next two steps?

<details>
<summary>Answers</summary>

(1) $g(4) = 7$ and $g'(4) = 8$, so $x_1 = 4 - 7/8 = 3.125$ (the root is $3$). (2) About $10^{-6}$ and then about $10^{-12}$, give or take a modest constant factor, because each step squares the error.
</details>

### 2. Newton's method for minimising

A minimum of $f$ is a place where the slope is zero, $f'(x) = 0$. That is root finding for $g = f'$, so the formula above applies with $g' = f''$: $x_{k+1} = x_k - f'(x_k)/f''(x_k)$. There is a second way to see it. The [second-order Taylor model](../derivatives-and-taylor-series/README.md) of $f$ at $x_k$ is the parabola $m(x) = f(x_k) + f'(x_k)(x - x_k) + \frac12 f''(x_k)(x - x_k)^2$, whose slope is zero at $x_k - f'(x_k)/f''(x_k)$, the same point. So Newton's method says: **replace $f$ by the parabola that matches its height, slope, and curvature here, and jump to the bottom of the parabola.** Gradient descent uses only the first two pieces and must guess the step length. The curvature supplies it: a sharp bend gives a short step and a gentle bend gives a long one.

*Worked example.* $f(x) = \frac14x^4 - x$, so $f'(x) = x^3 - 1$ and $f''(x) = 3x^2$, with the minimum at $x = 1$. Start at $x_0 = 2$ (right panel of the figure). Then $f' = 7$ and $f'' = 12$, so $x_1 = 2 - 7/12 = 1.41667$. Next $f' = 1.8432$ and $f'' = 6.0208$, so $x_2 = 1.41667 - 0.3061 = 1.11053$. Next $f' = 0.3696$ and $f'' = 3.6999$, so $x_3 = 1.11053 - 0.0999 = 1.01064$. The distance to the minimum goes $1,\ 0.417,\ 0.111,\ 0.0106$, and one more step gives $0.00011$, the squaring pattern again. If $f$ is itself a quadratic, the Taylor model is exact and Newton lands on the minimum in one step: for $f(x) = 3x^2 - 12x + 5$ from any start, $x_1 = 2$.

**Check yourself:** (1) Apply one Newton step to $f(x) = 3x^2 - 12x + 5$ from $x_0 = 10$. (2) Apply one step to $f(x) = \frac14x^4 - x$ from $x_0 = 1.5$.

<details>
<summary>Answers</summary>

(1) $f'(10) = 48$ and $f'' = 6$, so $x_1 = 10 - 8 = 2$, the exact minimum. (2) $f'(1.5) = 2.375$ and $f''(1.5) = 6.75$, so $x_1 = 1.5 - 0.3519 = 1.1481$.
</details>

### 3. When one-variable Newton goes wrong

Newton's method seeks a point where the slope is zero and trusts a parabola that may be a poor picture of $f$ away from $x_k$. Three things go wrong.

- **Negative curvature ($f'' < 0$).** The local parabola opens downward, so its stationary point is a peak. Take $f(x) = \frac13x^3 - x$ with $f' = x^2 - 1$ and $f'' = 2x$. From $x_0 = -0.5$, where $f'' = -1$, the iterates go $-0.5 \to -1.25 \to -1.025 \to -1.0003$, into the local maximum at $-1$.
- **Flat start ($f''$ near $0$).** Dividing by a tiny curvature gives a giant step. For $f = \frac14x^4 - x$ at $x_0 = 0.1$ we get $f'' = 0.03$, so $x_1 = 0.1 + 0.999/0.03 = 33.4$ (at $f'' = 0$ exactly there is no step). From there the steps shrink by a factor $2/3$, so the method crawls back.
- **Cycling.** For $f' = x^3 - 2x + 2$ and a start at $0$, the iterates go $0 \to 1 \to 0 \to 1$ forever, each tangent pointing at the other point.

Like root finding, the outcome depends on the start, and the quadratic-convergence promise holds only near the answer. A simple safeguard is a rule: if $f''(x_k) \le 0$, or if the step makes $f$ larger, fall back to a gradient step or shorten the jump. Sections 6 and 7 make that precise.

![Three panels: Newton from x equal minus 0.5 on a cubic lands on the local maximum; a nearly flat tangent at x equal 0.1 reaches zero far off the plot; the iterates 0 and 1 jump back and forth on a cubic.](assets/newton-failures.png)
*Three ways one-variable Newton misbehaves: it heads for a maximum, it takes a huge step from a flat spot, and it cycles.*

**Check yourself:** (1) For $f(x) = -(x-1)^2$ (a hill), where does one Newton step from $x_0 = 4$ land, and is that a minimum? (2) At some point $f' = 0.5$ and $f'' = 0.01$. How big is the Newton step?

<details>
<summary>Answers</summary>

(1) $f' = -2(x-1) = -6$ and $f'' = -2$, so $x_1 = 4 - (-6)/(-2) = 1$. It lands exactly on the top of the hill: Newton finds where the slope is zero and cannot tell a peak from a valley. (2) $-f'/f'' = -50$, a huge jump.
</details>

### 4. Newton's method in many variables

With $n$ variables the function has a gradient $\nabla f$ ($n$ numbers) and a [Hessian](../multivariable-calculus/README.md#5-the-hessian-approximations-and-critical-points) $H$ (an $n\times n$ table of second partials). The second-order Taylor model at $\mathbf{x}$, for a move $\mathbf{d}$, is a bowl:

```math
m(\mathbf{d}) = f(\mathbf{x}) + \nabla f^\top\mathbf{d} + \tfrac12\,\mathbf{d}^\top H\,\mathbf{d}.
```

If $H$ is positive definite (all eigenvalues positive, so the bowl really curves up), its bottom is where the gradient of $m$ vanishes, $\nabla f + H\mathbf{d} = \mathbf{0}$. That linear system is the **Newton step**, $`H\,\mathbf{d} = -\nabla f`$, followed by $\mathbf{x} \leftarrow \mathbf{x} + \mathbf{d}$. Formally $\mathbf{d} = -H^{-1}\nabla f$, the twin of $-f'/f''$. In code you **solve** the system (elimination, see [LU decomposition](../../linear-algebra/matrix-operations-and-lu-decomposition/README.md)) and never form $H^{-1}$, which is slower and less accurate.

```text
Newton's method: pick a starting point x
  repeat until the gradient is tiny:
      g = gradient at x,  H = Hessian at x
      solve H d = -g,  then x = x + d
```

On a convex quadratic Newton needs one step. Let $f(\mathbf{x}) = \frac12\mathbf{x}^\top A\mathbf{x} - \mathbf{b}^\top\mathbf{x}$ with $A$ positive definite. Then $\nabla f = A\mathbf{x} - \mathbf{b}$ and $H = A$, so the Newton step lands on $\mathbf{x} + \mathbf{d} = A^{-1}\mathbf{b}$, the exact minimum, from any start. The model is the function, so its bottom is the function's bottom. For $f = \frac12(x^2 + 50y^2)$ at $(4, 1)$: $\nabla f = (4, 50)$, $H = \operatorname{diag}(1, 50)$, $\mathbf{d} = -(4, 1)$, and we land on $(0, 0)$.

*A 2D example that is not quadratic.* Take $f(x, y) = \frac14x^4 + xy + y^2$, so $`\nabla f = (x^3 + y,\ x + 2y)`$ and $`H = \begin{pmatrix}3x^2&1\\1&2\end{pmatrix}`$. At $(1, 1)$ the gradient is $(2, 3)$ and $`H = \begin{pmatrix}3&1\\1&2\end{pmatrix}`$, with determinant $5$. Solving $H\mathbf{d} = (-2, -3)$ gives $`\mathbf{d} = -\frac15\begin{pmatrix}2&-1\\-1&3\end{pmatrix}\begin{pmatrix}2\\3\end{pmatrix} = (-0.2, -1.4)`$. The new point is $(0.8, -0.4)$ and $f$ drops from $2.25$ to $-0.0576$. A second step (gradient $(0.112, 0)$, $`H = \begin{pmatrix}1.92&1\\1&2\end{pmatrix}`$) gives $(0.72113, -0.36056)$, close to the true minimum $(0.70711, -0.35355)$. The gradient norms run $3.6,\ 0.11,\ 0.014,\ 4\cdot10^{-4},\ 3\cdot10^{-7}$, the digit-doubling pattern in two dimensions.

**Check yourself:** (1) For $f = x^2 + xy + y^2$ (so $`H = \begin{pmatrix}2&1\\1&2\end{pmatrix}`$), find the Newton step from $(3, 0)$. (2) A function of $1000$ variables: how many entries does its Hessian have, and how many are independent?

<details>
<summary>Answers</summary>

(1) $\nabla f = (2x + y,\ x + 2y) = (6, 3)$. Solving $H\mathbf{d} = (-6, -3)$ gives $\mathbf{d} = (-3, 0)$, which lands on $(0, 0)$, the minimum, in one step. (2) $1000^2 = 10^6$ entries. The Hessian is symmetric, so only $`1000\cdot1001/2 = 500\,500`$ are independent.
</details>

### 5. Why Newton beats the zig-zag, and what it costs

Gradient descent on $f = \frac12(x^2 + 50y^2)$ has condition number $\kappa = 50$ and needs about $\kappa$ steps (see the [previous topic](../gradient-descent-and-its-variants/README.md)): with the best constant step, shrinking the distance $100$ times takes $116$ steps. Newton needs one.

![Left: contours of a long narrow bowl with an orange zig-zag path of 30 gradient steps that is still far from the minimum. Right: the same contours with one blue arrow from the start to the minimum.](assets/newton-vs-gd-valley.png)
*The same valley. Gradient descent zig-zags across it, and a single Newton step lands in the bottom.*

The reason is that Newton's method is **affine invariant**: it does not care how you measure each variable. If you change units, say $y$ in metres instead of centimetres, the gradient and the Hessian change in exactly compensating ways, so the Newton step is the same physical move. Gradient descent has no such protection, since rescaling a variable changes the condition number and the speed (hence feature scaling). In effect Newton uses $H$ to turn the valley into a round bowl at every step.

Each Newton step costs far more than a gradient step, though. It needs the gradient ($n$ numbers), the Hessian ($n^2$ numbers), and a solve of an $n\times n$ system (about $n^3$ operations). For $n = 100$ that is trivial. For $n = 10^6$ parameters, the size of a modest neural network, the Hessian has $10^{12}$ entries ($8$ terabytes in double precision) and the solve takes of the order of $10^{18}$ operations, about twelve days at $10^{12}$ operations per second. A gradient has only $10^6$ numbers ($8$ megabytes). Newton suits small and medium problems, and the quasi-Newton methods of sections 8 to 10 exist for the rest.

**Check yourself:** (1) For $f = \frac12(x^2 + 100y^2)$ from $(2, 1)$, how many steps does Newton need, and roughly how many does gradient descent with the best constant step need to shrink the error $100$ times? (2) How much memory does the Hessian of a $10^4$-variable function need in double precision?

<details>
<summary>Answers</summary>

(1) One Newton step. For gradient descent $\kappa = 100$ and the factor is $99/101 = 0.980$ per step, so $\ln(0.01)/\ln(0.980) \approx 230$ steps. (2) $10^8$ entries times $8$ bytes is $800$ MB, which still fits in memory.
</details>

### 6. Non-convex trouble: damping and shifting the Hessian

Newton's step finds the stationary point of the quadratic model, whether that is a bowl, a dome, or a saddle. When $H$ has a negative eigenvalue (it is **indefinite**), two things go wrong. The step may point uphill: for $H = \operatorname{diag}(3, -1)$ and $\nabla f = (1, 3)$ the Newton step is $\mathbf{d} = (-\tfrac13, 3)$ and $\nabla f\cdot\mathbf{d} = -\tfrac13 + 9 > 0$, a climb. And **saddle points attract Newton's method**: for $f = x^2 - y^2$ at $(1, 1)$, $\nabla f = (2, -2)$ and $H = \operatorname{diag}(2, -2)$ give $\mathbf{d} = (-1, 1)$, one step lands exactly on the saddle $(0, 0)$, and with a zero gradient the method happily stops.

Two standard repairs, both used in real solvers:

- **Damping (a step length).** Move $\alpha\mathbf{d}$ with $0 < \alpha \le 1$. Try $\alpha = 1$ first and shrink it until $f$ really decreases (section 7). This protects against overshoot, and near the solution $\alpha = 1$ is accepted, so quadratic convergence survives. It does not cure an uphill direction.
- **Add $\mu I$.** Solve $`(H + \mu I)\,\mathbf{d} = -\nabla f`$. This shifts every eigenvalue up by $\mu$, so any $\mu$ larger than the most negative eigenvalue makes the matrix positive definite and the step a descent direction. At $\mu = 0$ it is Newton's step, and for huge $\mu$ it is $\mathbf{d} \approx -\nabla f/\mu$, a small gradient step. So $\mu$ slides between "trust the curvature" and "just go downhill"; raising it when a step fails and lowering it when steps succeed is the **Levenberg-Marquardt** idea. For $H = \operatorname{diag}(3,-1)$, $\nabla f = (1, 3)$, and $\mu = 2$ we get $\operatorname{diag}(5, 1)$ and $\mathbf{d} = (-0.2, -3)$, a proper descent step ($\nabla f\cdot\mathbf{d} = -9.2$).

**Check yourself:** (1) Is the Newton step for $H = \operatorname{diag}(3, -1)$ and $\nabla f = (3, 1)$ an uphill step? (2) Which $\mu$ makes $H + \mu I$ positive definite for $H = \operatorname{diag}(2, -1)$?

<details>
<summary>Answers</summary>

(1) $\mathbf{d} = -H^{-1}\nabla f = (-1, 1)$ and $\nabla f\cdot\mathbf{d} = -3 + 1 = -2 < 0$, so here it still goes downhill, although it heads for a saddle of the model. Whether the step goes uphill depends on the gradient. (2) $H + \mu I = \operatorname{diag}(2 + \mu, -1 + \mu)$, so any $\mu > 1$ works.
</details>

### 7. Line search: Armijo and Wolfe

Newton, gradient, and BFGS steps all give a direction $\mathbf{d}$ with $\nabla f^\top\mathbf{d} < 0$ (a **descent direction**: a small move that way lowers $f$), yet a full step can be too long. **Line search** picks the step length $\alpha$ from the one-variable function $\varphi(\alpha) = f(\mathbf{x} + \alpha\mathbf{d})$, the height of the ground along the line you are about to walk. Its slope at $0$ is $\varphi'(0) = \nabla f^\top\mathbf{d} < 0$.

On a quadratic the best step can be found exactly. Here $`\varphi(\alpha) = f + \alpha\,\nabla f^\top\mathbf{d} + \frac12\alpha^2\,\mathbf{d}^\top H\mathbf{d}`$ is a parabola in $\alpha$ with its bottom at $`\alpha = -\nabla f^\top\mathbf{d}\,/\,\mathbf{d}^\top H\mathbf{d}`$. For $f = \frac12(x^2 + 4y^2)$ at $(4, 1)$ going down the gradient, $\nabla f = (4, 4)$ and $\mathbf{d} = (-4, -4)$ give $\alpha = 32/80 = 0.4$, landing on $(2.4, -0.6)$ where the new gradient is $(2.4, -2.4)$. It is perpendicular to the old one ($9.6 - 9.6 = 0$), because the slope along the line is zero at its lowest point. That is why exact searches along gradient directions zig-zag at right angles. For general $f$ an exact search costs too much, so we accept a step that is good enough.

Exact searches are rare, so practical codes ask for less. The **Armijo condition** asks for **sufficient decrease**: the tangent line at $\alpha = 0$ promises a drop of $`\alpha\,\nabla f^\top\mathbf{d}`$, and we demand at least a small fraction $c_1$ of that promise:

```math
f(\mathbf{x} + \alpha\mathbf{d}) \le f(\mathbf{x}) + c_1\,\alpha\,\nabla f^\top\mathbf{d}.
```

Backtracking starts at $\alpha = 1$ and shrinks it until the condition holds.

```text
backtracking line search (typical c1 = 1e-4, tau = 0.5)
  alpha = 1
  while f(x + alpha d) > f(x) + c1 * alpha * (gradient . d):  alpha = tau * alpha
  accept x + alpha d
```

*Worked example.* Take $f = \frac14x^4 - x$ from $x_0 = 0.1$, where the Newton step is $d = 33.3$ and $f(0.1) = -0.099975$. With $c_1 = 10^{-4}$ the bar is about $-0.1$. Trying $\alpha = 1, \tfrac12, \tfrac14, \tfrac18, \tfrac1{16}, \tfrac1{32}$ gives $`f = 311\,085,\ 19\,662,\ 1251,\ 78.3,\ 3.48,\ -0.717`$. Only the last passes, so $\alpha = 1/32$ is accepted and $x = 1.14$, near the minimum at $1$ instead of at $33.4$. A second example with $c_1 = 0.1$: $f = \frac12(x^2 + 4y^2)$ at $(4, 1)$ with $\mathbf{d} = (-4, -4)$ has $\varphi(\alpha) = 10 - 32\alpha + 40\alpha^2$ and the bar $10 - 3.2\alpha$. The full step gives $18$ against the bar $6.8$, so it is rejected, and $\alpha = 0.5$ gives $4$ against $8.4$, so it is accepted (the best step is $0.4$).

Armijo alone accepts very small steps, since $\alpha \to 0$ always passes. The **curvature condition** rules them out: at the new point the slope along $\mathbf{d}$ must have flattened, to no more than a fraction $c_2$ of the starting slope (with $c_1 < c_2 < 1$): $`\nabla f(\mathbf{x} + \alpha\mathbf{d})^\top\mathbf{d} \ge c_2\,\nabla f(\mathbf{x})^\top\mathbf{d}`$. In words: if the ground still drops as steeply as before, you stopped too early. Together the two conditions are the **Wolfe conditions**, usually with $c_1 = 10^{-4}$ and $c_2 = 0.9$ for Newton-type methods (the strong version bounds the absolute value of the slope, which also refuses steps that overshoot into steeply rising ground). BFGS needs the curvature condition, as section 9 shows. The figure uses $c_1 = 0.1$ and $c_2 = 0.9$ on the quadratic example.

![Left: a parabola in the step length with an orange Armijo line; steps below the line are acceptable, alpha equal 1 is rejected, alpha equal 0.5 accepted. Right: the slope of that parabola with a green band showing where the curvature condition holds.](assets/line-search-conditions.png)
*Armijo keeps the step from being too long, and the curvature condition keeps it from being too short.*

**Check yourself:** (1) For $f = x^2 + 3y^2$ at $(1, 1)$ going down the gradient, what is the exact step length? (2) For $f(x) = x^2$ at $x = 1$ with $d = -2$ and $c_1 = 0.1$, which step in $1, \tfrac12$ does backtracking accept?

<details>
<summary>Answers</summary>

(1) $\nabla f = (2, 6)$, $H = \operatorname{diag}(2, 6)$, $\mathbf{d} = -\nabla f$, so $\alpha = (4 + 36)/(2\cdot4 + 6\cdot36) = 40/224 = 5/28 \approx 0.179$. (2) The slope term is $f'd = 2\cdot(-2) = -4$. At $\alpha = 1$: $f(-1) = 1$ against the bar $1 - 0.4 = 0.6$, so it fails. At $\alpha = \tfrac12$: $f(0) = 0 \le 1 - 0.2 = 0.8$, so it is accepted.
</details>

### 8. Quasi-Newton: learning curvature from gradients

The Hessian is the expensive part, so quasi-Newton methods estimate it from what we already compute, the gradients. Moving from $`\mathbf{x}_k`$ to $`\mathbf{x}_{k+1}`$ and watching how the gradient changed tells us how curved the ground is along that move.

In one variable this is the **secant method**: replace $g'(x_k)$ (for minimising, $`f''(x_k)`$) by the slope between the last two points, which needs no second derivative: $x_{k+1} = x_k - g(x_k)\dfrac{x_k - x_{k-1}}{g(x_k) - g(x_{k-1})}$. For $g(x) = x^2 - 2$ from $1$ and $2$ ($g = -1$ and $2$, slope $3$): $x_2 = 2 - 2/3 = 1.3333$, then $1.4$, $1.41463$, $1.414211$. The errors $8\cdot10^{-2},\ 1.4\cdot10^{-2},\ 4.2\cdot10^{-4},\ 2.1\cdot10^{-6},\ 3.2\cdot10^{-10}$ shrink faster than any fixed ratio but slower than squaring (order about $1.6$). This is **superlinear** convergence: the ratio of successive errors keeps getting smaller.

In many variables, let $`\mathbf{s} = \mathbf{x}_{k+1} - \mathbf{x}_k`$ be the move and $`\mathbf{y} = \nabla f(\mathbf{x}_{k+1}) - \nabla f(\mathbf{x}_k)`$ the change in gradient. For a quadratic $\mathbf{y} = H\mathbf{s}$ exactly, and for a smooth function approximately. So we ask the Hessian guess $M_{k+1}$ to satisfy the **secant equation** $`M_{k+1}\,\mathbf{s} = \mathbf{y}`$. Along the direction we just moved, the guess must reproduce the curvature we just measured. That is $n$ equations for the $n(n+1)/2$ unknowns of a symmetric matrix, so many matrices qualify, and each quasi-Newton method picks one by its own rule, staying close to the previous guess to keep old knowledge. Each step teaches curvature along one direction, so after steps in many directions the guess is good in many directions.

**Check yourself:** (1) One secant step for $g(x) = x^2 - 5$ from $x_0 = 2$ and $x_1 = 3$. (2) What curvature does the secant slope give for $f(x) = x^2$ using $f'$ at $x = 1$ and $x = 3$?

<details>
<summary>Answers</summary>

(1) $g(2) = -1$ and $g(3) = 4$, so the slope is $5$ and $x_2 = 3 - 4/5 = 2.2$ (the root is $2.236$). (2) $f' = 2$ and $6$, so the slope is $(6 - 2)/(3 - 1) = 2$, which equals the true $f'' = 2$. For a quadratic the secant slope is exact.
</details>

### 9. BFGS

**BFGS** (named after Broyden, Fletcher, Goldfarb, and Shanno) keeps a guess $C$ for the *inverse* Hessian, so a step needs only a matrix-vector product and no solve. Start with $C_0 = I$ (the first step is then a gradient step). With $\rho = 1/(\mathbf{y}^\top\mathbf{s})$, the update after each step is

```math
C_{k+1} = \left(I - \rho\,\mathbf{s}\mathbf{y}^\top\right) C_k \left(I - \rho\,\mathbf{y}\mathbf{s}^\top\right) + \rho\,\mathbf{s}\mathbf{s}^\top.
```

It is a small correction built from $\mathbf{s}$ and $\mathbf{y}$ that makes $C_{k+1}\mathbf{y} = \mathbf{s}$, the secant equation for the inverse.

```text
BFGS: start with C = I and g = gradient at x
  repeat until the gradient is tiny:
      d = -C g                          # a matrix-vector product, no solve
      s = alpha d  (alpha by line search),  x = x + s
      y = new gradient - g,  g = new gradient
      if s . y > 0:  C = BFGS update of C from s and y
```

The inequality $\mathbf{s}^\top\mathbf{y} > 0$ is the **curvature condition** for BFGS: along the move just made the gradient rose on average, so the ground curved upward there (for a quadratic $\mathbf{s}^\top\mathbf{y} = \mathbf{s}^\top H\mathbf{s}$). If it holds and $C_k$ is positive definite, so is $C_{k+1}$: for any $\mathbf{v}\ne\mathbf{0}$, $\mathbf{v}^\top C_{k+1}\mathbf{v} = \mathbf{w}^\top C_k\mathbf{w} + \rho(\mathbf{s}^\top\mathbf{v})^2$ with $\mathbf{w} = \mathbf{v} - \rho\mathbf{y}(\mathbf{s}^\top\mathbf{v})$, and both terms are non-negative and not both zero. A positive definite $C$ keeps $\mathbf{d} = -C\mathbf{g}$ a descent direction, so BFGS avoids the uphill problem of section 6. The Wolfe curvature condition guarantees $\mathbf{s}^\top\mathbf{y} > 0$, because $\mathbf{y}^\top\mathbf{s} \ge \alpha(c_2 - 1)\nabla f^\top\mathbf{d} > 0$. Plain backtracking gives no such guarantee, so simple codes skip the update when $\mathbf{s}^\top\mathbf{y}$ is not positive.

*A first BFGS step by hand.* Take $f = \frac12(x^2 + 4y^2)$ (so $`H = \operatorname{diag}(1, 4)`$) from $(4, 1)$ with $C_0 = I$ and the exact line search of section 7. Then $\nabla f = (4, 4)$, $`\mathbf{d}_0 = (-4, -4)`$, $\alpha = 0.4$, $`\mathbf{x}_1 = (2.4, -0.6)`$, and $\nabla f_1 = (2.4, -2.4)$. So $\mathbf{s} = (-1.6, -1.6)$, $\mathbf{y} = (-1.6, -6.4)$ (indeed $\mathbf{y} = H\mathbf{s}$), $\mathbf{s}^\top\mathbf{y} = 12.8 > 0$, and $\rho = 0.078125$. Here $`I - \rho\mathbf{s}\mathbf{y}^\top = \begin{pmatrix}0.8&-0.8\\-0.2&0.2\end{pmatrix}`$, so the first product in the update is $`\begin{pmatrix}1.28&-0.32\\-0.32&0.08\end{pmatrix}`$ and $`\rho\,\mathbf{s}\mathbf{s}^\top = \begin{pmatrix}0.2&0.2\\0.2&0.2\end{pmatrix}`$, giving $`C_1 = \begin{pmatrix}1.48&-0.12\\-0.12&0.28\end{pmatrix}`$. Check the secant equation: $C_1\mathbf{y} = (-1.6, -1.6) = \mathbf{s}$. The guess is not yet $H^{-1} = \operatorname{diag}(1, 0.25)$, but it is right along the direction we moved. The next step is $`\mathbf{d}_1 = -C_1\nabla f_1 = (-3.84, 0.96)`$, and the exact step $\alpha = 0.625$ lands on $(0, 0)$, the minimum, in two steps. For a quadratic in $n$ variables, BFGS with exact line searches finishes in at most $n$ steps. In general it converges **superlinearly**: the error ratio $e_{k+1}/e_k$ tends to $0$. On a log plot of error against iteration, gradient descent is a straight line, Newton plunges (squaring), and BFGS bends downward in between (the notebook draws all three).

**Check yourself:** (1) Check the curvature condition for $\mathbf{s} = (1, 2)$ with $\mathbf{y} = (3, 1)$ and with $\mathbf{y} = (-1, 0)$. (2) Why is $\mathbf{s}^\top\mathbf{y} > 0$ automatic for a quadratic $f = \frac12\mathbf{x}^\top A\mathbf{x}$ with $A$ positive definite?

<details>
<summary>Answers</summary>

(1) $\mathbf{s}^\top\mathbf{y} = 3 + 2 = 5 > 0$ for the first pair, fine. For the second it is $-1 < 0$, so the update must be skipped (or the line search must find a step with a different $\mathbf{y}$). (2) There $\mathbf{y} = A\mathbf{s}$, so $\mathbf{s}^\top\mathbf{y} = \mathbf{s}^\top A\mathbf{s}$, which is positive for every non-zero $\mathbf{s}$ when $A$ is positive definite.
</details>

### 10. L-BFGS and how the methods compare

BFGS still stores an $n\times n$ matrix, $8$ terabytes at $n = 10^6$. **L-BFGS** (limited-memory BFGS) never forms $C$. It keeps only the last $m$ pairs $`(\mathbf{s}_i, \mathbf{y}_i)`$, typically $m$ from $5$ to $20$, and computes $C\mathbf{g}$ from them with the **two-loop recursion**, one pass backward and one forward over the pairs using only dot products and vector additions (named here, not derived). Memory is $2mn$ numbers and the work per step is a few multiples of $mn$. For $n = 10^6$ and $m = 10$ that is $160$ MB. Old curvature is forgotten, so L-BFGS usually needs somewhat more iterations than BFGS, each far cheaper. Newton also needs second derivatives, which are laborious to code, while BFGS and L-BFGS need only gradients. Two relatives: **DFP** (Davidon, Fletcher, Powell) is the older method, the same idea with the roles of $\mathbf{s}$ and $\mathbf{y}$ swapped, and it usually works less well. **SR1** (symmetric rank-one) adds one rank-one correction satisfying the secant equation and does not insist on positive definiteness, which can help on non-convex problems.

| Method | Memory | Cost per step | Convergence near the answer | Good fit |
|---|---|---|---|---|
| Gradient descent | $O(n)$ | $O(n)$ plus a gradient | linear, ratio set by $\kappa$ | huge problems, noisy gradients (SGD), a first try |
| Newton | $O(n^2)$ | $O(n^3)$ solve plus a Hessian | quadratic | small or medium $n$, exact Hessian available, high accuracy wanted |
| BFGS | $O(n^2)$ | $O(n^2)$ plus a gradient | superlinear | medium $n$ (up to a few thousand), smooth loss, no Hessian code |
| L-BFGS | $O(mn)$ | $O(mn)$ plus a gradient | between linear and superlinear, fast in practice | large $n$ with exact full-batch gradients |

**Check yourself:** (1) How many numbers does L-BFGS store for $n = 10^6$ and $m = 20$, and how many bytes is that in double precision? (2) Which method for a smooth problem with $n = 50$ and no Hessian code, and which for $n = 10^7$ with full-batch gradients?

<details>
<summary>Answers</summary>

(1) $2mn = 4\cdot10^7$ numbers, about $320$ MB. (2) BFGS for $n = 50$ (a $50\times50$ matrix is tiny and convergence is superlinear), and L-BFGS for $n = 10^7$.
</details>

## The same ideas in Python/NumPy

First, Newton's method in one variable, written once as a root finder. Minimising is root finding on $f'$, so the same function covers sections 1 to 3 (here the square-root errors and the minimisation).

```python
import numpy as np

def newton_root(g, dg, x0, steps):
    xs = [x0]
    for _ in range(steps):
        xs.append(xs[-1] - g(xs[-1]) / dg(xs[-1]))
    return np.array(xs)

xs = newton_root(lambda x: x**2 - 2, lambda x: 2 * x, 1.0, 5)
print("errors  :", [f"{e:.0e}" for e in np.abs(xs - np.sqrt(2))])
df, d2f = lambda x: x**3 - 1, lambda x: 3 * x**2             # f(x) = x^4 / 4 - x
print("minimise:", newton_root(df, d2f, 2.0, 4).round(5))        # root finding on f'
```

```text
errors  : ['4e-01', '9e-02', '2e-03', '2e-06', '2e-12', '0e+00']
minimise: [2.      1.41667 1.11053 1.01064 1.00011]
```

Next, many variables. The Newton step is a `solve`, never an inverse. On the valley of section 5 one step reaches the minimum, while gradient descent needs over a hundred.

```python
A = np.diag([1.0, 50.0])                     # f = (x^2 + 50 y^2) / 2, so H = A and kappa = 50
x = np.array([4.0, 1.0])
d = np.linalg.solve(A, -(A @ x))             # solve H d = -g, never invert H
print("Newton, one step from (4, 1):", x + d)
xg, steps = x.copy(), 0
while np.linalg.norm(xg) > 0.01 * np.linalg.norm(x):
    xg, steps = xg - (2 / 51) * (A @ xg), steps + 1      # best constant step 2 / (lambda_max + lambda_min)
print("gradient descent steps to shrink the distance 100 times:", steps)
```

```text
Newton, one step from (4, 1): [0. 0.]
gradient descent steps to shrink the distance 100 times: 116
```

Last, backtracking line search and the BFGS update, checked against the hand results of sections 7 and 9.

```python
def backtracking(f, x, g, d, c1=1e-4, tau=0.5):
    alpha, fx, slope = 1.0, f(x), np.dot(g, d)
    while f(x + alpha * d) > fx + c1 * alpha * slope and alpha > 1e-12:
        alpha *= tau
    return alpha

def bfgs_update(C, s, y):
    rho = 1.0 / (s @ y)
    M = np.eye(len(s)) - rho * np.outer(s, y)
    return M @ C @ M.T + rho * np.outer(s, s)

f1 = lambda x: x**4 / 4 - x
print("backtracking from x = 0.1, step length:", backtracking(f1, 0.1, df(0.1), -df(0.1) / d2f(0.1)))
s, y = np.array([-1.6, -1.6]), np.array([-1.6, -6.4])        # the s and y of the hand example in section 9
C1 = bfgs_update(np.eye(2), s, y)
print("C1 =", C1.round(4).tolist(), " secant equation holds:", np.allclose(C1 @ y, s))
```

```text
backtracking from x = 0.1, step length: 0.03125
C1 = [[1.48, -0.12], [-0.12, 0.28]]  secant equation holds: True
```

## Common mistakes

- **Inverting the Hessian.** `np.linalg.inv(H) @ g` costs more and loses accuracy. Solve $H\mathbf{d} = -\nabla f$ with `np.linalg.solve`.
- **Taking the full step blindly.** Pure Newton can overshoot, jump far from a flat spot, or cycle. Use a step length from line search, and expect $\alpha = 1$ to be accepted once you are close.
- **Forgetting that Newton seeks a stationary point.** It will walk to a maximum or a saddle if the Hessian says so. Check that $H$ is positive definite (a Cholesky factorisation succeeds only then) or add $\mu I$.
- **Mixing up signs in $\mathbf{s}$ and $\mathbf{y}$.** Both are "new minus old"; a flipped sign gives $\mathbf{s}^\top\mathbf{y} < 0$.
- **Judging a method by iteration counts alone.** Newton may need $6$ iterations where gradient descent needs $600$, yet each Newton step costs $n^3$ work. None of these methods promises a global minimum on a non-convex function either.

## Why this matters for AI/ML

- **Logistic regression by Newton's method is IRLS.** The average log loss has gradient $\frac1nX^\top(\mathbf{p} - \mathbf{y})$ with $\mathbf{p} = \sigma(X\mathbf{w})$ and Hessian $\frac1nX^\top WX$, where $W = \operatorname{diag}\bigl(p_i(1 - p_i)\bigr)$. The Newton step solves $`X^\top WX\,\mathbf{d} = -X^\top(\mathbf{p} - \mathbf{y})`$, a weighted least-squares problem (compare the [normal equations](../../linear-algebra/projections-and-least-squares/README.md)) whose weights change every iteration, hence **iteratively reweighted least squares (IRLS)**. See [logistic regression](../../../machine-learning/logistic-regression-and-naive-bayes/README.md) for the model.
- **Library solvers are these methods.** scikit-learn's `LogisticRegression` uses the `lbfgs` solver by default, and `scipy.optimize.minimize` offers `method="BFGS"`, `"L-BFGS-B"`, and `"Newton-CG"` (see [resources](resources.md)). For small and medium models with exact gradients they are often the first choice and need no learning rate.
- **Why deep learning mostly stays first-order.** A network has millions to billions of parameters, so neither a Hessian nor a BFGS matrix fits in memory (section 5). The loss is non-convex, so Newton's step is unreliable, and mini-batch gradients are noisy, so a curvature estimate from them is noisier still (dividing by a tiny curvature amplifies noise). SGD and Adam dominate. Research on cheap curvature continues: products $H\mathbf{v}$ cost about one or two gradients without forming $H$, and methods such as K-FAC and Shampoo approximate curvature with structured pieces. How much they help varies by task (see [deep-learning optimization](../../../deep-learning/optimization/README.md)).

### Logistic regression: Newton against gradient descent

*By hand.* Four invented points $(x, y) = (-1, 0), (0, 1), (1, 0), (2, 1)$, the model $\sigma(b + mx)$, and $(b, m) = (0, 0)$. Every probability is $0.5$, so $W = 0.25I$. With the sum of the losses the gradient is $(0, -1)$ and the Hessian is $`0.25\begin{pmatrix}4&2\\2&6\end{pmatrix}`$, so $H\mathbf{d} = (0, 1)$ gives $\mathbf{d} = (-0.4, 0.8)$, and two more steps reach $(-0.4541, 0.9082)$. Now $100$ invented points in two clouds (centres $(-1, -0.5)$ and $(1, 0.5)$, spread $1$) with an intercept and two features. Newton gets the gradient norm below $10^{-6}$ in 7 steps. Gradient descent needs from about $130$ steps (a large $\eta$) to over a thousand (a small one). If the classes were perfectly separable the best weights would run off to infinity and neither method would settle, which is why libraries add a penalty by default (see [regularization](../../../machine-learning/regularization-and-hyperparameter-tuning/README.md)).

```python
sig = lambda z: 1 / (1 + np.exp(-z))
rng = np.random.default_rng(3)
n = 100
pts = np.vstack([rng.normal([-1.0, -0.5], 1.0, (n // 2, 2)), rng.normal([1.0, 0.5], 1.0, (n // 2, 2))])
lab = np.r_[np.zeros(n // 2), np.ones(n // 2)]
Xd = np.column_stack([np.ones(n), pts])                    # intercept column, then two features
log_grad = lambda w: Xd.T @ (sig(Xd @ w) - lab) / n

def log_hess(w):
    p = sig(Xd @ w)
    return Xd.T @ (Xd * (p * (1 - p))[:, None]) / n        # X^T W X / n

w, steps = np.zeros(3), 0
while np.linalg.norm(log_grad(w)) > 1e-6:
    w, steps = w + np.linalg.solve(log_hess(w), -log_grad(w)), steps + 1     # one Newton (IRLS) step
w_newton = w.copy()
print("Newton:", steps, "steps, w =", w_newton.round(4))
for eta in [1.0, 4.0]:
    w, k = np.zeros(3), 0
    while np.linalg.norm(log_grad(w)) > 1e-6:
        w, k = w - eta * log_grad(w), k + 1
    print(f"gradient descent, eta {eta}: {k} steps, same answer: {np.allclose(w, w_newton, atol=1e-4)}")
```

```text
Newton: 7 steps, w = [-0.217   2.6976  1.8442]
gradient descent, eta 1.0: 562 steps, same answer: True
gradient descent, eta 4.0: 130 steps, same answer: True
```

### Gauss-Newton for nonlinear least squares

Many fits minimise $f(\mathbf{w}) = \frac12\lVert\mathbf{r}(\mathbf{w})\rVert^2$, with $\mathbf{r}$ the vector of errors, one per data point, and $J$ its [Jacobian](../multivariable-calculus/README.md#4-the-jacobian). The gradient is $J^\top\mathbf{r}$, and the Hessian is $J^\top J$ plus a term of second derivatives of the residuals. **Gauss-Newton** drops that term (small when the residuals are small) and solves $`J^\top J\,\mathbf{d} = -J^\top\mathbf{r}`$: a linear least-squares problem at each step, the [normal equations](../../linear-algebra/projections-and-least-squares/README.md) of the linearised model. $J^\top J$ is positive semi-definite and needs only first derivatives. Adding $\mu I$ gives Levenberg-Marquardt (section 6), the classic curve-fitting method.

### From-scratch Newton and BFGS on the Rosenbrock function

The Rosenbrock function $f(x, y) = (1 - x)^2 + 100(y - x^2)^2$ has a curved narrow valley and its minimum at $(1, 1)$. SciPy ships it with its gradient and Hessian, which we use as `f`, `grad`, and `hess`. The code reuses `backtracking` and `bfgs_update` from above and compares with SciPy's solvers (the notebook writes the derivatives by hand and checks them).

```python
from scipy.optimize import minimize, rosen, rosen_der, rosen_hess

f, grad, hess = rosen, rosen_der, rosen_hess       # (1 - x)^2 + 100 (y - x^2)^2 and its derivatives

def newton(f, grad, hess, x0, damped=True, tol=1e-8):
    x = np.array(x0, dtype=float)
    path = [x]
    while np.linalg.norm(grad(x)) > tol and len(path) < 200:
        g = grad(x)
        d = np.linalg.solve(hess(x), -g)
        x = x + (backtracking(f, x, g, d) if damped else 1.0) * d
        path.append(x)
    return np.array(path)

def bfgs(f, grad, x0, tol=1e-8):
    x, C = np.array(x0, dtype=float), np.eye(len(x0))
    path, g = [x], grad(x)
    while np.linalg.norm(g) > tol and len(path) < 500:
        d = -C @ g
        s = backtracking(f, x, g, d) * d
        x, y = x + s, grad(x + s) - g
        C = bfgs_update(C, s, y) if s @ y > 1e-10 else C     # skip the update unless s.y > 0
        g = g + y
        path.append(x)
    return np.array(path)

start = [-1.2, 1.0]
for name, path in [("Newton, full steps", newton(f, grad, hess, start, damped=False)),
                   ("Newton, line search", newton(f, grad, hess, start)),
                   ("BFGS from scratch", bfgs(f, grad, start))]:
    print(f"{name:20s} iterations {len(path) - 1:3d}   x = {path[-1].round(5)}")
for method in ["L-BFGS-B", "BFGS"]:
    r = minimize(rosen, start, jac=rosen_der, method=method)
    print(f"scipy {method:14s} iterations {r.nit:3d}   x = {r.x.round(5)}")
```

```text
Newton, full steps   iterations   6   x = [1. 1.]
Newton, line search  iterations  21   x = [1. 1.]
BFGS from scratch    iterations  35   x = [1. 1.]
scipy L-BFGS-B       iterations  36   x = [1. 1.]
scipy BFGS           iterations  32   x = [1. 1.]
```

Full Newton steps win on this friendly function. The Hessian is positive definite along the whole path, and although one full step pushes $f$ up to about $1400$ before the next steps recover, the line search here mostly costs iterations (it protects you on harder functions). Our BFGS needs about as many iterations as SciPy's, which uses a Wolfe line search. The notebook also compares BFGS's inverse-Hessian estimate with the true one.

## Summary

- Newton's method for $g(x) = 0$ slides down the tangent line, $x \leftarrow x - g/g'$, and for minimising applies this to $f'$, which jumps to the bottom of the local parabola. Near a solution the error roughly squares each step.
- In many variables the step solves $H\mathbf{d} = -\nabla f$. It is exact in one step on a quadratic and ignores the condition number, but needs $n^2$ memory and about $n^3$ work, and negative curvature, flat spots, and saddles can break it. A step length and $H + \mu I$ repair that.
- Backtracking enforces the Armijo sufficient-decrease condition, and the Wolfe curvature condition rules out too-short steps and guarantees $\mathbf{s}^\top\mathbf{y} > 0$.
- Quasi-Newton methods match the secant equation $M\mathbf{s} = \mathbf{y}$. BFGS updates an inverse-Hessian guess, stays positive definite when $\mathbf{s}^\top\mathbf{y} > 0$, and converges superlinearly. L-BFGS keeps only the last $m$ pairs, so memory is $O(mn)$.
- In AI: logistic regression by Newton is IRLS, scikit-learn and SciPy offer L-BFGS and BFGS, and deep learning stays mostly first-order because of cost, memory, and noise.

## Further reading

Chapter pointers and free links are in [resources.md](resources.md).

## Practice

- [Notebook](notebook.ipynb): tangent lines and digits doubling, one-variable Newton and its failures, Newton against gradient descent on a valley, Newton on Rosenbrock with and without damping, backtracking, the secant method, BFGS from scratch (with its Hessian estimate against the true one), L-BFGS, a convergence plot, logistic regression by IRLS, and a SciPy check. It follows the lesson:

  | Lesson section | Notebook section |
  |---|---|
  | 1 to 3. Roots, minimising, failures | 1. Newton for roots, 2. Newton for minimising, 3. When Newton fails |
  | 4 to 7. Many variables, cost, damping, line search | 4. Newton against gradient descent, 5. Rosenbrock, 6. Backtracking |
  | 8 to 10. Secant, BFGS, L-BFGS; AI/ML | 7. Secant, 8. BFGS, 9. L-BFGS, 10. Convergence plot, 11. IRLS, 12. SciPy check |

- [Exercises](exercises/problems.md) (with [solutions](exercises/solutions.md)): ten problems, easy to harder.
- [Assignment](assignment.md): write damped Newton and BFGS from scratch, run them with gradient descent on the Rosenbrock function and a logistic-regression loss, and compare iterations, function evaluations, and wall time.

---

[← Previous: Gradient Descent and its Variants](../gradient-descent-and-its-variants/README.md) | [Next: Conjugate Gradient and Trust Region →](../conjugate-gradient-and-trust-region/README.md)
