# Solutions: Constrained Optimization and KKT

Worked answers to the [problems](problems.md). The code outputs were produced by running the code. Numerical checks hold only up to rounding error, so the code compares with `np.isclose` and `np.allclose`, never `==`. All blocks share one session, so names such as `np` and `minimize` carry over from earlier blocks. Back to the [topic](../README.md).

## 1. Feasible set and active constraints

(a) $g_1 = x + y - 4$, $g_2 = x - 3$, $g_3 = -x$, $g_4 = -y$, all required to be $\le 0$. (b) A point is feasible when all four values are $\le 0$, and a constraint is active when its value is exactly $0$. (c) The corners are $(0, 0)$, $(3, 0)$, $(3, 1)$, and $(0, 4)$, and $3x + y$ takes the values $0, 9, 10, 4$ there, so the best corner is $(3, 1)$, where $g_1$ and $g_2$ are active.

```python
import numpy as np
from scipy.optimize import minimize

np.set_printoptions(precision=4, suppress=True)
g_all = [lambda p: p[0] + p[1] - 4, lambda p: p[0] - 3, lambda p: -p[0], lambda p: -p[1]]
for p in [(1, 1), (3, 1), (0, 4), (3, 2), (4, 0)]:
    vals = np.array([g(p) for g in g_all]) + 0.0
    print(p, "g =", vals, " feasible:", bool(np.all(vals <= 0)), " active:", [int(j) + 1 for j in np.flatnonzero(vals == 0)])
corners = [(0, 0), (3, 0), (3, 1), (0, 4)]
print("3x + y at the corners:", [3 * a + b for a, b in corners])
```

```text
(1, 1) g = [-2. -2. -1. -1.]  feasible: True  active: []
(3, 1) g = [ 0.  0. -3. -1.]  feasible: True  active: [1, 2]
(0, 4) g = [ 0. -3.  0. -4.]  feasible: True  active: [1, 3]
(3, 2) g = [ 1.  0. -3. -2.]  feasible: False  active: [2]
(4, 0) g = [ 0.  1. -4.  0.]  feasible: False  active: [1, 4]
3x + y at the corners: [0, 9, 10, 4]
```

The points $(3, 2)$ and $(4, 0)$ break $g_1$ and $g_2$ respectively, so they are not feasible. This is a small linear program, and its best point is a corner with two active constraints.

## 2. Is it convex?

(a) $`H = \begin{pmatrix}2&3\\3&2\end{pmatrix}`$ has eigenvalues $5$ and $-1$, so $f$ is not convex. (b) $`H = \begin{pmatrix}4&2\\2&2\end{pmatrix}`$ has eigenvalues $3 \pm \sqrt5 \approx 0.764$ and $5.236$, both positive, so $f$ is convex (and strictly so). (c) $H = \operatorname{diag}(12x^2, e^y)$ has nonnegative diagonal entries everywhere, so $f$ is convex. (d) The set $y \ge x^2$ lies above a convex curve, and any chord of that curve stays above it, so segments between points of the set stay in the set: it is convex. The set $y \le x^2$ is not: $(-1, 1)$ and $(1, 1)$ are in it, but the midpoint $(0, 1)$ has $1 > 0^2$.

```python
for name, M in {"a": [[2, 3], [3, 2]], "b": [[4, 2], [2, 2]]}.items():
    print(name, "eigenvalues:", np.linalg.eigvalsh(np.array(M, float)))
ends = np.array([[-1.0, 1.0], [1.0, 1.0]])
mid = ends.mean(axis=0)
print("y <= x^2: endpoints inside:", [bool(e[1] <= e[0] ** 2) for e in ends], " midpoint", mid, "inside:", bool(mid[1] <= mid[0] ** 2))
```

```text
a eigenvalues: [-1.  5.]
b eigenvalues: [0.7639 5.2361]
y <= x^2: endpoints inside: [True, True]  midpoint [0. 1.] inside: False
```

## 3. Projected gradient by hand

(a) The gradient is $(2(x - 4), 2(y + 1))$. At $(1, 1)$ it is $(-6, 4)$, so the raw step is $(1, 1) - 0.25(-6, 4) = (2.5, 0)$. Its norm is $2.5 > 2$, so we scale by $2/2.5$ to get $`\mathbf{x}_1 = (2, 0)`$. At $(2, 0)$ the gradient is $(-4, 2)$, the raw step is $(3, -0.5)$ with norm $\approx 3.041$, and scaling gives $`\mathbf{x}_2 \approx (1.973, -0.329)`$. (b) Because $f$ is the squared distance to $(4, -1)$, the best point of the disc is the disc point nearest to $(4, -1)$, namely $2(4, -1)/\sqrt{17} \approx (1.940, -0.485)$, and the iterates approach it.

```python
f3_grad = lambda p: np.array([2 * (p[0] - 4), 2 * (p[1] + 1)])
proj_disc = lambda p, r=2.0: p * min(1.0, r / np.linalg.norm(p))
p = np.array([1.0, 1.0])
for k in range(1, 3):
    raw = p - 0.25 * f3_grad(p)
    p = proj_disc(raw)
    print(f"step {k}: raw {raw}, norm {np.linalg.norm(raw):.4f}, projected {p}")
for _ in range(60):
    p = proj_disc(p - 0.25 * f3_grad(p))
print("after 62 steps:", p, " nearest disc point to (4, -1):", proj_disc(np.array([4.0, -1.0])))
```

```text
step 1: raw [2.5 0. ], norm 2.5000, projected [2. 0.]
step 2: raw [ 3.  -0.5], norm 3.0414, projected [ 1.9728 -0.3288]
after 62 steps: [ 1.9403 -0.4851]  nearest disc point to (4, -1): [ 1.9403 -0.4851]
```

## 4. Two variables

With $L = x + 2y + \lambda(x^2 + y^2 - 5)$: $1 + 2\lambda x = 0$ and $2 + 2\lambda y = 0$, so $x = -\tfrac{1}{2\lambda}$ and $y = -\tfrac1\lambda = 2x$. The constraint gives $5x^2 = 5$, so $x = \pm1$. For $x = 1$, $y = 2$, $\lambda = -\tfrac12$ and $f = 5$. For $x = -1$, $y = -2$, $\lambda = \tfrac12$ and $f = -5$. The maximum is $5$ at $(1, 2)$ with $\lambda = -\tfrac12$ (the minimum is the other critical point). The gradients are $\nabla f = (1, 2)$ and $\nabla h = (2, 4)$ there, parallel and in the same direction, which is why $\lambda$ is negative.

```python
import sympy as sp

x, y, z, lam = sp.symbols("x y z lam", real=True)
L4 = x + 2 * y + lam * (x**2 + y**2 - 5)
for s in sp.solve([sp.diff(L4, v) for v in (x, y, lam)], [x, y, lam], dict=True):
    print(s, " f =", (x + 2 * y).subs(s))
```

```text
{lam: -1/2, x: 1, y: 2}  f = 5
{lam: 1/2, x: -1, y: -2}  f = -5
```

## 5. A shadow price

(a) With $L = xy + \lambda(2x + 2y - 40)$: $y + 2\lambda = 0$ and $x + 2\lambda = 0$, so $x = y = -2\lambda$, and $2x + 2y = 40$ gives $x = y = 10$ (a square), $\lambda = -5$, area $100$. (b) Since the constraint is written $2x + 2y = P$ in this form, $dA^\star/dP = -\lambda = 5$: each extra metre of fence adds about $5$ square metres of area. (c) The prediction for $P = 41$ is $100 + 5 = 105$. Exactly, the best area is $P^2/16 = 105.0625$ (the gain shrinks a little as $P$ grows because the best area is a curve, not a line).

```python
P_fence = 40
L5 = x * y + lam * (2 * x + 2 * y - P_fence)
print(sp.solve([sp.diff(L5, v) for v in (x, y, lam)], [x, y, lam], dict=True))
best_area = lambda P: P**2 / 16
print("best area at 40, at 41, difference:", best_area(40), best_area(41), best_area(41) - best_area(40))
```

```text
[{lam: -5, x: 10, y: 10}]
best area at 40, at 41, difference: 100.0 105.0625 5.0625
```

## 6. Three variables

$L = x^2 + 2y^2 + 3z^2 + \lambda(x + y + z - 1)$ gives $2x + \lambda = 0$, $4y + \lambda = 0$, and $6z + \lambda = 0$, so $x = -\lambda/2$, $y = -\lambda/4$, $z = -\lambda/6$. Adding them, $-\lambda\left(\tfrac12 + \tfrac14 + \tfrac16\right) = -\tfrac{11}{12}\lambda = 1$, so $\lambda = -\tfrac{12}{11}$ and the point is $(6, 3, 2)/11$, with minimum value $\tfrac{36 + 18 + 12}{121} = \tfrac{6}{11}$. If the right-hand side becomes $c$, then $f^\star(c) = \tfrac{6}{11}c^2$, and $df^\star/dc = -\lambda = \tfrac{12}{11}$ at $c = 1$. The prediction for $c = 1.1$ is $\tfrac{6}{11} + \tfrac{12}{11}(0.1) \approx 0.6545$, and the exact value is $\tfrac{6}{11}(1.21) = 0.66$.

```python
L6 = x**2 + 2 * y**2 + 3 * z**2 + lam * (x + y + z - 1)
s6 = sp.solve([sp.diff(L6, v) for v in (x, y, z, lam)], [x, y, z, lam], dict=True)[0]
print(s6, " f =", (x**2 + 2 * y**2 + 3 * z**2).subs(s6))
c = sp.symbols("c", positive=True)
L6c = x**2 + 2 * y**2 + 3 * z**2 + lam * (x + y + z - c)
s6c = sp.solve([sp.diff(L6c, v) for v in (x, y, z, lam)], [x, y, z, lam], dict=True)[0]
fstar = sp.simplify((x**2 + 2 * y**2 + 3 * z**2).subs(s6c))
print("f*(c) =", fstar, " f*(1.1) =", float(fstar.subs(c, 1.1)), " prediction:", float(fstar.subs(c, 1) + sp.Rational(12, 11) * sp.Rational(1, 10)))
```

```text
{lam: -12/11, x: 6/11, y: 3/11, z: 2/11}  f = 6/11
f*(c) = 6*c**2/11  f*(1.1) = 0.66  prediction: 0.6545454545454545
```

## 7. KKT by cases

Write $f = (x - 3)^2 + (y - 1)^2$, so $\nabla f = (2(x - 3), 2(y - 1))$, with the free minimum at $(3, 1)$.

(a) With $g = x + y - 2 \le 0$: the free minimum has $g = 2 > 0$, so the rule must be active. Then $\nabla f + \mu(1, 1) = \mathbf{0}$ and $x + y = 2$ give $x - 3 = y - 1$, so $x = y + 2$ and $y = 0$, $x = 2$. Then $\nabla f = (-2, -2)$ and $\mu = 2 \ge 0$. All four conditions hold at $(2, 0)$.

(b) With $x + y \le 5$ the free minimum has $g = 4 - 5 = -1 < 0$, so the rule is inactive, $\mu = 0$, and the answer is the free minimum $(3, 1)$.

(c) With the extra rule $0.5 - y \le 0$, the point $(2, 0)$ from (a) violates it, so try both rules active: $x + y = 2$ and $y = 0.5$ give $(1.5, 0.5)$. Now $\nabla f = (-3, -1)$, $\nabla g_1 = (1, 1)$, and $\nabla g_2 = (0, -1)$. The $x$ equation, $-3 + \mu_1 = 0$, gives $\mu_1 = 3$, and the $y$ equation, $-1 + \mu_1 - \mu_2 = 0$, gives $\mu_2 = 2$. Both are $\ge 0$ and both constraints are tight, so the point is a KKT point, and since the problem is convex it is the global minimum.

```python
f7_grad = lambda p: np.array([2 * (p[0] - 3), 2 * (p[1] - 1)])

def solve_case(gs):
    cs = [{"type": "ineq", "fun": lambda p, g=g: -g(p)} for g in gs]          # scipy wants c >= 0
    return minimize(lambda p: (p[0] - 3) ** 2 + (p[1] - 1) ** 2, [0.0, 0.0], method="SLSQP",
                    constraints=cs, options={"ftol": 1e-12}).x.round(6) + 0.0

print("a:", solve_case([lambda p: p[0] + p[1] - 2]))
print("b:", solve_case([lambda p: p[0] + p[1] - 5]))
print("c:", solve_case([lambda p: p[0] + p[1] - 2, lambda p: 0.5 - p[1]]))
mu_a = np.linalg.lstsq(np.array([[1.0, 1.0]]).T, -f7_grad(np.array([2.0, 0.0])), rcond=None)[0]
mu_c = np.linalg.lstsq(np.array([[1.0, 1.0], [0.0, -1.0]]).T, -f7_grad(np.array([1.5, 0.5])), rcond=None)[0]
print("multipliers in (a):", mu_a, "  in (c):", mu_c)
```

```text
a: [2. 0.]
b: [3. 1.]
c: [1.5 0.5]
multipliers in (a): [2.]   in (c): [3. 2.]
```

## 8. Reading multipliers

(a) The constraints with $g_j = 0$: only $g_2$. (b) A constraint with $\mu_j = 0$ that is inactive is not touching the solution, so $g_1$ and $g_3$ can be removed without moving the optimum: the same point still satisfies all the KKT conditions of the smaller problem. (c) Loosening $g_2 \le 0$ to $g_2 \le 0.1$ lowers the best value by about $\mu_2 \times 0.1 = 0.3$. (d) Complementary slackness requires $\mu_1 g_1 = 0$, but $2\times(-0.5) = -1 \ne 0$. An inactive rule cannot have a positive price. (e) The support vectors are the points with $\alpha_i > 0$, points $2$ and $4$. The other three have $\alpha_i = 0$, which by complementary slackness is allowed only when $`y_i(\mathbf{w}\cdot\mathbf{x}_i + b) \ge 1`$ holds as an inequality: they are on or beyond the edge of the strip (generally strictly beyond). And $\sum_i\alpha_i y_i = 0.5 - 0.5 = 0$, as stationarity in $b$ requires.

```python
alpha = np.array([0, 0.5, 0, 0.5, 0.0])
labels = np.array([1, 1, -1, -1, 1.0])
print("sum of alpha_i * y_i:", alpha @ labels, " is zero:", np.isclose(alpha @ labels, 0))
```

```text
sum of alpha_i * y_i: 0.0  is zero: True
```

## 9. A small dual

(a) $L = x^2 + y^2 + \mu(4 - x - y)$. For a fixed $\mu$, minimising gives $2x = \mu$ and $2y = \mu$, so $x = y = \mu/2$ and $d(\mu) = \tfrac{\mu^2}{2} + 4\mu - \mu^2 = 4\mu - \tfrac{\mu^2}{2}$. (b) $d'(\mu) = 4 - \mu = 0$ at $\mu = 4$, and $d(4) = 16 - 8 = 8$. (c) The primal optimum is the point of the line $x + y = 4$ nearest the origin, $(2, 2)$, with value $8$. The two values match, so the duality gap is $0$ (the problem is convex and $(3, 3)$ is strictly feasible, so Slater's condition holds). The best $\mu = 4$ is also the KKT multiplier, since $2x = \mu$ at $x = 2$. (d) $d(1) = 3.5 \le 8$.

```python
d9 = lambda m: 4 * m - m**2 / 2
print("d(mu) at mu = 0, 1, 2, 4, 5:", [d9(m) for m in (0, 1, 2, 4, 5)])
r9 = minimize(lambda p: p @ p, [0.0, 0.0], method="SLSQP", constraints=[{"type": "ineq", "fun": lambda p: p.sum() - 4}],
              options={"ftol": 1e-12})
print("primal solution:", r9.x, " value:", round(r9.fun, 6))
```

```text
d(mu) at mu = 0, 1, 2, 4, 5: [0.0, 3.5, 6.0, 8.0, 7.5]
primal solution: [2. 2.]  value: 8.0
```

## 10. Constrained optimisation with SciPy

(a) to (c): write the rules as $g_j \le 0$, give SciPy $c = -g_j$ (because it wants $c \ge 0$), solve, find the active constraints (those with $g_j \approx 0$), and solve $\nabla f + \sum_j\mu_j\nabla g_j = \mathbf{0}$ over them. Only $x + y \le 4$ is active, at $(1.5, 2.5)$, with $\mu = 1$. This agrees with a hand calculation: the free minimum $(2, 3)$ has $x + y = 5$, the nearest point of the line $x + y = 4$ is $(1.5, 2.5)$, and $\nabla f = (-1, -1) = -\mu(1, 1)$. (d) If the rule is $g_1 \le 0.1$, the best value falls by about $\mu \times 0.1 = 0.1$, and the exact change is $0.405 - 0.5 = -0.095$ (the multiplier is the slope at the starting rule, and the curve bends). (e) The penalty minimisers have violation about $1/(2\rho)$ and a multiplier estimate that approaches $\mu = 1$ from below.

```python
f10 = lambda p: (p[0] - 2) ** 2 + (p[1] - 3) ** 2
grad10 = lambda p: 2 * (p - np.array([2.0, 3.0]))
g10 = [lambda p: p[0] + p[1] - 4, lambda p: p[0] - p[1] - 1, lambda p: -p[0], lambda p: -p[1]]
G10 = np.array([[1.0, 1.0], [1.0, -1.0], [-1.0, 0.0], [0.0, -1.0]])          # rows: gradients of the g_j
cons10 = [{"type": "ineq", "fun": lambda p, g=g: -g(p)} for g in g10]
res10 = minimize(f10, [0.0, 0.0], method="SLSQP", constraints=cons10, options={"ftol": 1e-12})
p10 = res10.x
gv = np.array([g(p10) for g in g10])
act = np.abs(gv) < 1e-6
mu10 = np.zeros(4)
mu10[act] = np.linalg.lstsq(G10[act].T, -grad10(p10), rcond=None)[0]
print("solution", p10, " f =", round(res10.fun, 6), " g =", gv.round(4) + 0.0)
print("active constraints:", np.flatnonzero(act) + 1, " mu =", mu10.round(4))
print("stationarity:", np.allclose(grad10(p10) + G10.T @ mu10, 0, atol=1e-6), " mu >= 0:", bool(np.all(mu10 >= -1e-8)),
      " slackness:", np.allclose(mu10 * gv, 0, atol=1e-6))

def best_value(extra):                                                        # loosen the first rule to g_1 <= extra
    cs = [{"type": "ineq", "fun": lambda p, g=g, k=k: -(g(p) - (extra if k == 0 else 0.0))} for k, g in enumerate(g10)]
    return minimize(f10, [0.0, 0.0], method="SLSQP", constraints=cs, options={"ftol": 1e-12}).fun

print("change in best value:", round(best_value(0.1) - best_value(0.0), 5), " predicted -mu * 0.1:", round(-mu10[0] * 0.1, 5))
x_pen = np.zeros(2)
for rho in [10, 100, 1000]:
    pen = lambda p, rho=rho: f10(p) + rho * sum(max(0.0, g(p)) ** 2 for g in g10)
    x_pen = minimize(pen, x_pen, method="BFGS", options={"gtol": 1e-10}).x
    viol = max(0.0, x_pen.sum() - 4)
    print(f"rho = {rho:4d}: x = {x_pen}, violation of x + y <= 4: {viol:.5f}, estimate 2*rho*violation = {2 * rho * viol:.4f}")
```

```text
solution [1.5 2.5]  f = 0.5  g = [ 0.  -2.  -1.5 -2.5]
active constraints: [1]  mu = [1. 0. 0. 0.]
stationarity: True  mu >= 0: True  slackness: True
change in best value: -0.095  predicted -mu * 0.1: -0.1
rho =   10: x = [1.5238 2.5238], violation of x + y <= 4: 0.04762, estimate 2*rho*violation = 0.9524
rho =  100: x = [1.5025 2.5025], violation of x + y <= 4: 0.00498, estimate 2*rho*violation = 0.9950
rho = 1000: x = [1.5002 2.5002], violation of x + y <= 4: 0.00050, estimate 2*rho*violation = 0.9995
```
