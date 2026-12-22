# Solutions: Newton and Quasi Newton Methods

Worked answers to the [problems](problems.md). The code outputs were produced by running the code. Numerical checks hold only up to rounding error, so the code compares with `np.isclose` and `np.allclose`, never `==`. All blocks share one session, so names such as `np`, `g`, and `x` carry over from earlier blocks. Back to the [topic](../README.md).

## 1. Roots by hand

(a) $g'(x) = 2x$, so $x_1 = 3 - \frac{9 - 7}{6} = 2.666667$ and $x_2 = 2.666667 - \frac{7.111111 - 7}{5.333333} = 2.645833$. (b) The errors are $0.354$, $0.0209$, and $8.2\cdot10^{-5}$. Each is about $0.19$ times the square of the previous one ($`0.19 \approx 1/(2\sqrt7)`$), which is quadratic convergence: the correct digits go from $0$ to $1$ to $4$. (c) At $x_0 = 0$ the slope $g'(0) = 0$, so the tangent line is horizontal and never crosses zero, and the formula divides by zero.

```python
import numpy as np

g = lambda x: x**2 - 7
x = 3.0
for k in range(1, 4):
    x = x - g(x) / (2 * x)
    print(k, x, f"{abs(x - np.sqrt(7)):.2e}")
```

```text
1 2.6666666666666665 2.09e-02
2 2.645833333333333 8.20e-05
3 2.645751312335958 1.27e-09
```

## 2. A minimisation step

(a) $f'(x) = 2x - 4/x^2$ and $f''(x) = 2 + 8/x^3$. (b) At $x_0 = 1$: $f' = -2$ and $f'' = 10$, so $x_1 = 1 + 0.2 = 1.2$. At $1.2$: $f' = 2.4 - 2.7778 = -0.3778$ and $f'' = 2 + 4.6296 = 6.6296$, so $x_2 = 1.2 + 0.0570 = 1.2570$. (c) The exact minimiser is $2^{1/3} = 1.2599$, so $x_2$ is off by about $0.003$, and the next step is much closer.

```python
fp = lambda x: 2 * x - 4 / x**2
fpp = lambda x: 2 + 8 / x**3
x = 1.0
for k in range(1, 4):
    x = x - fp(x) / fpp(x)
    print(k, x, f"{abs(x - 2 ** (1 / 3)):.2e}")
```

```text
1 1.2 5.99e-02
2 1.2569832402234635 2.94e-03
3 1.2599141890472327 6.86e-06
```

## 3. Newton chooses a maximum

(a) $f'(x) = 4x^3 - 4x$ and $f''(x) = 12x^2 - 4$. At $x_0 = 0.2$: $f' = -0.768$ and $f'' = -3.52$, so $x_1 = 0.2 - (-0.768)/(-3.52) = -0.01818$. The next step lands even closer to $0$. (b) The iterates head for $x = 0$, the local maximum, where $f''(0) = -4 < 0$. The start had negative curvature, so the local parabola opened downward and its stationary point is a peak. (c) If $f''(x) \le 0$ (or a step makes $f$ larger), do not take the Newton step. Use a gradient step instead, or add $\mu I$ (here $\mu > 4$) so that the curvature seen by the method is positive.

```python
fp = lambda x: 4 * x**3 - 4 * x
fpp = lambda x: 12 * x**2 - 4
x = 0.2
for k in range(1, 5):
    x = x - fp(x) / fpp(x)
    print(k, x, "f'' =", fpp(x))
```

```text
1 -0.018181818181818188 f'' = -3.9960330578512395
2 1.2032970338728133e-05 f'' = -3.9999999982624916
3 -3.484564795996209e-15 f'' = -4.0
4 0.0 f'' = -4.0
```

## 4. One 2D step

(a) $\nabla f = (2x + y,\ x + 2y + y^3)$, which is $(3, 4)$ at $(1, 1)$. The Hessian is $`H = \begin{pmatrix}2&1\\1&2 + 3y^2\end{pmatrix}`$, which is $`\begin{pmatrix}2&1\\1&5\end{pmatrix}`$ at $(1, 1)$. (b) Solve $2d_1 + d_2 = -3$ and $d_1 + 5d_2 = -4$. From the first, $d_2 = -3 - 2d_1$. Substituting, $d_1 + 5(-3 - 2d_1) = -4$ gives $-9d_1 = 11$, so $d_1 = -11/9 = -1.2222$ and $d_2 = -3 + 22/9 = -5/9 = -0.5556$. The new point is $(-0.2222, 0.4444)$. (c) The determinant is $9 > 0$ and the trace is $7 > 0$, so both eigenvalues are positive and $H$ is positive definite. The value of $f$ falls from $3.25$ to about $0.158$.

```python
f = lambda v: v[0]**2 + v[0] * v[1] + v[1]**2 + v[1]**4 / 4
grad = lambda v: np.array([2 * v[0] + v[1], v[0] + 2 * v[1] + v[1]**3])
hess = lambda v: np.array([[2.0, 1.0], [1.0, 2 + 3 * v[1]**2]])
v = np.array([1.0, 1.0])
d = np.linalg.solve(hess(v), -grad(v))
print("gradient", grad(v), " step", d, " new point", v + d)
print("f before", f(v), " f after", round(f(v + d), 4), " eigenvalues of H", np.linalg.eigvalsh(hess(v)).round(3))
```

```text
gradient [3. 4.]  step [-1.22222222 -0.55555556]  new point [-0.22222222  0.44444444]
f before 3.25  f after 0.1579  eigenvalues of H [1.697 5.303]
```

## 5. Why one step is enough

(a) $\nabla f = A\mathbf{x} - \mathbf{b}$ and $H = A$, so the step solves $A\mathbf{d} = \mathbf{b} - A\mathbf{x}$, and $\mathbf{x} + \mathbf{d} = A^{-1}\mathbf{b} = (0.2, 0.4)$. (b) In general $\mathbf{x} + \mathbf{d}$ satisfies $A(\mathbf{x} + \mathbf{d}) = A\mathbf{x} + \mathbf{b} - A\mathbf{x} = \mathbf{b}$, so it does not depend on $\mathbf{x}$: the Taylor model of a quadratic is the function itself. (c) Newton needs one step. For gradient descent the factor per step is $(\kappa - 1)/(\kappa + 1) = 99/101$, so shrinking $1000$ times takes $\ln(10^{-3})/\ln(99/101) \approx 345$ steps.

```python
A = np.array([[3.0, 1.0], [1.0, 2.0]])
b = np.array([1.0, 1.0])
grad = lambda x: A @ x - b
for x0 in ([5.0, -7.0], [-100.0, 40.0], [0.0, 0.0]):
    x0 = np.array(x0)
    print(x0, "->", x0 + np.linalg.solve(A, -grad(x0)))
print("A^{-1} b =", np.linalg.solve(A, b), "  steps for gradient descent:", round(np.log(1e-3) / np.log(99 / 101)))
```

```text
[ 5. -7.] -> [0.2 0.4]
[-100.   40.] -> [0.2 0.4]
[0. 0.] -> [0.2 0.4]
A^{-1} b = [0.2 0.4]   steps for gradient descent: 345
```

## 6. Backtracking and Wolfe by hand

(a) The slope term is $\nabla f^\top\mathbf{d} = (4, 4)\cdot(-4, -4) = -32$, and $f(4, 1) = 10$. At $\alpha = 1$ the point is $(0, -3)$ with $f = 18$, above the bar $10 - 3.2 = 6.8$, so it is rejected. At $\alpha = 0.5$ the point is $(2, -1)$ with $f = 4$, below the bar $10 - 1.6 = 8.4$, so it is accepted. (b) The exact step is $-\nabla f^\top\mathbf{d}/\mathbf{d}^\top H\mathbf{d} = 32/80 = 0.4$. (c) At $\alpha = 0.5$ the new gradient is $(2, -4)$, and its slope along $\mathbf{d}$ is $-8 + 16 = 8$, which is above $c_2\cdot(-32) = -28.8$, so the curvature condition holds. At $\alpha = 0.01$ the point is $(3.96, 0.96)$ with gradient $(3.96, 3.84)$ and slope $-31.2$, which is below $-28.8$. The step passes the Armijo test but is far too short, and the curvature condition rejects it.

```python
f = lambda v: 0.5 * (v[0]**2 + 4 * v[1]**2)
g = lambda v: np.array([v[0], 4 * v[1]])
x, d = np.array([4.0, 1.0]), np.array([-4.0, -4.0])
c1, c2 = 0.1, 0.9
slope, alpha = g(x) @ d, 1.0
while f(x + alpha * d) > f(x) + c1 * alpha * slope:
    print("alpha", alpha, " f", f(x + alpha * d), " bar", round(f(x) + c1 * alpha * slope, 2), " rejected")
    alpha *= 0.5
print("accepted alpha", alpha, " f", f(x + alpha * d))
print("exact step", -slope / (d @ np.diag([1.0, 4.0]) @ d))
for a in (0.5, 0.01):
    new_slope = g(x + a * d) @ d
    print("alpha", a, " Armijo", bool(f(x + a * d) <= f(x) + c1 * a * slope), " slope", round(new_slope, 2), " curvature", bool(new_slope >= c2 * slope))
```

```text
alpha 1.0  f 18.0  bar 6.8  rejected
accepted alpha 0.5  f 4.0
exact step 0.4
alpha 0.5  Armijo True  slope 8.0  curvature True
alpha 0.01  Armijo True  slope -31.2  curvature False
```

## 7. Secant steps

(a) $g(1) = -1$ and $g(2) = 5$, so the slope is $6$ and $x_2 = 2 - 5/6 = 1.1667$. Then $g(1.1667) = -0.5787$, the slope between $2$ and $1.1667$ is $5.5787/0.8333 = 6.6944$, and $x_3 = 1.1667 + 0.5787/6.6944 = 1.2531$. (The root is $1.3247$, so it is still approaching.) (b) $f'(2) = 7$ and $f'(1.5) = 2.375$, so the slope is $(2.375 - 7)/(1.5 - 2) = 9.25$, and $x_2 = 1.5 - 2.375/9.25 = 1.2432$ (the minimum is at $1$). The slope of $f'$ between the last two points replaces $f''$.

```python
g = lambda x: x**3 - x - 1
a, b = 1.0, 2.0
for k in range(2):
    a, b = b, b - g(b) * (b - a) / (g(b) - g(a))
    print("x", k + 2, "=", round(b, 4))
fp = lambda x: x**3 - 1
a, b = 2.0, 1.5
slope = (fp(b) - fp(a)) / (b - a)
print("slope of f'", slope, " x2 =", round(b - fp(b) / slope, 4))
```

```text
x 2 = 1.1667
x 3 = 1.2531
slope of f' 9.25  x2 = 1.2432
```

## 8. The curvature condition and a BFGS update

(a) For $\mathbf{y} = (2, 3)$: $\mathbf{s}^\top\mathbf{y} = 2 + 6 = 8 > 0$, so the condition holds. For $\mathbf{y} = (-1, 0)$: $\mathbf{s}^\top\mathbf{y} = -1 < 0$, so it fails and the update must be skipped. (b) With $\rho = 1/8$: $`I - \rho\mathbf{s}\mathbf{y}^\top = \begin{pmatrix}0.75&-0.375\\-0.5&0.25\end{pmatrix}`$. Its product with its transpose is $`\begin{pmatrix}0.7031&-0.4688\\-0.4688&0.3125\end{pmatrix}`$, and $`\rho\,\mathbf{s}\mathbf{s}^\top = \begin{pmatrix}0.125&0.25\\0.25&0.5\end{pmatrix}`$. Adding them gives $`C_1 = \begin{pmatrix}0.8281&-0.2188\\-0.2188&0.8125\end{pmatrix}`$. (c) $C_1\mathbf{y} = (0.8281\cdot2 - 0.2188\cdot3,\ -0.2188\cdot2 + 0.8125\cdot3) = (1, 2) = \mathbf{s}$. The eigenvalues are positive (the code prints them), so $C_1$ is positive definite.

```python
s = np.array([1.0, 2.0])
for y in ([2.0, 3.0], [-1.0, 0.0]):
    print("y =", y, " s.y =", s @ np.array(y))
y = np.array([2.0, 3.0])
rho = 1 / (s @ y)
M = np.eye(2) - rho * np.outer(s, y)
C1 = M @ M.T + rho * np.outer(s, s)
print("I - rho s y^T =", M.tolist())
print("C1 =", C1.round(4).tolist())
print("C1 y =", C1 @ y, " eigenvalues", np.linalg.eigvalsh(C1).round(4), " secant holds:", np.allclose(C1 @ y, s))
```

```text
y = [2.0, 3.0]  s.y = 8.0
y = [-1.0, 0.0]  s.y = -1.0
I - rho s y^T = [[0.75, -0.375], [-0.5, 0.25]]
C1 = [[0.8281, -0.2188], [-0.2188, 0.8125]]
C1 y = [1. 2.]  eigenvalues [0.6014 1.0392]  secant holds: True
```

## 9. Cost for a million parameters

(a) A Hessian has $n^2 = 10^{12}$ entries, so $8\cdot10^{12}$ bytes, $8$ TB. A BFGS inverse-Hessian matrix is the same size. L-BFGS with $m = 10$ stores $2mn = 2\cdot10^7$ numbers, $160$ MB. (b) $n^3 = 10^{18}$ operations at $10^{12}$ per second is $10^6$ seconds, about $11.6$ days. (c) $10^{18}/10^8 = 10^{10}$ gradient steps fit in the time of one Newton step, which is why first-order methods win at this size even though each of their steps is far less informed.

```python
n, bytes_per = 10**6, 8
print("Hessian:", n * n * bytes_per / 1e12, "TB   L-BFGS (m = 10):", 2 * 10 * n * bytes_per / 1e6, "MB")
seconds = n**3 / 1e12
print("one Newton step:", seconds, "s =", round(seconds / 86400, 1), "days;  gradient steps in that time:", f"{n**3 / 1e8:.0e}")
```

```text
Hessian: 8.0 TB   L-BFGS (m = 10): 160.0 MB
one Newton step: 1000000.0 s = 11.6 days;  gradient steps in that time: 1e+10
```

## 10. Race on a stretched quadratic

(a) The best constant step is $2/(\lambda_{\max} + \lambda_{\min})$, which gives the per-step factor $(\kappa - 1)/(\kappa + 1) = 0.998$ in the slowest direction, so the worst-case estimate for shrinking by $10^6$ is $\ln(10^{-6})/\ln(0.998) \approx 6900$ steps. The run below needs a little fewer, because this start has only a small part along the slowest direction. (b) $H = A$, so one solve gives $`\mathbf{x}_0 - A^{-1}A\mathbf{x}_0 = \mathbf{0}`$. (c) The code prints the iteration counts of SciPy's two solvers (the two use different stopping rules, so compare the sizes of the counts, not the exact values). (d) Gradient descent pays for the condition number with thousands of steps. Newton uses the full curvature and needs one step, but each step is a solve costing $O(n^3)$. BFGS and L-BFGS learn enough curvature from gradients to finish in tens or a couple of hundred iterations, with no Hessian and with $O(n^2)$ or $O(mn)$ memory.

```python
from scipy.optimize import minimize

rng = np.random.default_rng(0)
n = 50
Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
lam = np.logspace(0, 3, n)
A = Q @ np.diag(lam) @ Q.T
f = lambda x: 0.5 * x @ A @ x
grad = lambda x: A @ x
x0 = np.ones(n)

x, steps = x0.copy(), 0
while np.linalg.norm(x) > 1e-6 * np.linalg.norm(x0):
    x, steps = x - 2 / (lam[0] + lam[-1]) * grad(x), steps + 1
print("gradient descent steps:", steps)
x1 = x0 + np.linalg.solve(A, -grad(x0))
print("Newton, one step reaches the minimum:", np.allclose(x1, 0))
for method in ["BFGS", "L-BFGS-B"]:
    r = minimize(f, x0, jac=grad, method=method, tol=1e-10)
    print(method, "iterations:", r.nit, " distance to the minimum:", f"{np.linalg.norm(r.x):.1e}")
```

```text
gradient descent steps: 6245
Newton, one step reaches the minimum: True
BFGS iterations: 60  distance to the minimum: 2.7e-11
L-BFGS-B iterations: 188  distance to the minimum: 2.6e-05
```
