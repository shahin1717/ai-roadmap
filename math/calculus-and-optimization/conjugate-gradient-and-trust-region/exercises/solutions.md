# Solutions: Conjugate Gradient and Trust Region

Worked answers to the [problems](problems.md). The code outputs were produced by running the code. Numerical checks hold only up to rounding error, so the code compares with `np.isclose` and `np.allclose`, never `==`. All blocks share one session, so names such as `np` and `cg_step` carry over from earlier blocks. Back to the [topic](../README.md).

## 1. The quadratic form

(a) $f(x, y) = \tfrac12(3x^2 + 2xy + 2y^2) - x + y = 1.5x^2 + xy + y^2 - x + y$, and $\nabla f = (3x + y - 1,\ x + 2y + 1) = A\mathbf{x} - \mathbf{b}$.

(b) The trace is $5$ and the determinant is $5$, so the eigenvalues are $(5 \pm \sqrt5)/2 \approx 3.618$ and $1.382$. Both are positive, so $A$ is positive definite.

(c) With $\det A = 5$ we have $`A^{-1} = \frac15\begin{pmatrix}2&-1\\-1&3\end{pmatrix}`$, so $`\mathbf{x}^* = \frac15(2 + 1,\ -1 - 3) = (0.6, -0.8)`$.

(d) $\mathbf{r} = (1, -1) - A(1, 1) = (1, -1) - (4, 3) = (-3, -4)$, and $\nabla f(1, 1) = (3 + 1 - 1,\ 1 + 2 + 1) = (3, 4) = -\mathbf{r}$.

```python
import numpy as np

A = np.array([[3.0, 1.0], [1.0, 2.0]])
b = np.array([1.0, -1.0])
print("eigenvalues:", np.linalg.eigvalsh(A))
x_star = np.linalg.solve(A, b)
print("minimiser:", x_star)
x0 = np.array([1.0, 1.0])
r = b - A @ x0
grad = A @ x0 - b
print("residual:", r, " gradient:", grad, " r = -gradient:", np.allclose(r, -grad))
```

```text
eigenvalues: [1.38196601 3.61803399]
minimiser: [ 0.6 -0.8]
residual: [-3. -4.]  gradient: [3. 4.]  r = -gradient: True
```

## 2. Are they conjugate?

(a) $A\mathbf{v} = (4 - 4,\ 2 - 6) = (0, -4)$, and $\mathbf{u}^\top A\mathbf{v} = 0$: yes, conjugate.

(b) $A(1, 1) = (6, 5)$, so any $\mathbf{w}$ with $6w_1 + 5w_2 = 0$ works, for example $\mathbf{w} = (5, -6)$. Its ordinary dot product with $(1, 1)$ is $-1 \ne 0$, so it is conjugate but not perpendicular.

(c) If $`A\mathbf{v}_1 = \lambda_1\mathbf{v}_1`$ and $`A\mathbf{v}_2 = \lambda_2\mathbf{v}_2`$, then $`\mathbf{v}_2^\top A\mathbf{v}_1 = \lambda_1\,\mathbf{v}_2^\top\mathbf{v}_1`$. For a symmetric matrix, eigenvectors with different eigenvalues are perpendicular, so this is $0$. The eigenvectors are both perpendicular and conjugate.

```python
A = np.array([[4.0, 2.0], [2.0, 3.0]])
u, v = np.array([1.0, 0.0]), np.array([1.0, -2.0])
print("(a) u' A v =", u @ A @ v)
w = np.array([5.0, -6.0])
print("(b) (1,1)' A w =", np.array([1.0, 1.0]) @ A @ w, "  ordinary dot:", np.array([1.0, 1.0]) @ w)
vals, vecs = np.linalg.eigh(A)
print("(c) eigenvalues", vals, " v1' A v2 =", round(vecs[:, 0] @ A @ vecs[:, 1], 12), " v1.v2 =", round(vecs[:, 0] @ vecs[:, 1], 12))
```

```text
(a) u' A v = 0.0
(b) (1,1)' A w = 0.0   ordinary dot: -1.0
(c) eigenvalues [1.43844719 5.56155281]  v1' A v2 = -0.0  v1.v2 = 0.0
```

## 3. One iteration

$`\mathbf{r}_0 = \mathbf{p}_0 = \mathbf{b} = (1, 1)`$ (since $`\mathbf{x}_0 = \mathbf{0}`$). Then $`A\mathbf{p}_0 = (2 + 1,\ 1 + 3) = (3, 4)`$ and $`\mathbf{p}_0^\top A\mathbf{p}_0 = 7`$, so $`\alpha_0 = \mathbf{r}_0\cdot\mathbf{r}_0/7 = 2/7`$. Then $`\mathbf{x}_1 = (2/7, 2/7)`$ and $`\mathbf{r}_1 = (1, 1) - \frac27(3, 4) = (1/7, -1/7)`$. Finally $`\mathbf{r}_1\cdot\mathbf{r}_0 = 1/7 - 1/7 = 0`$.

```python
def cg_step(A, x, r, p):
    Ap = A @ p
    alpha = (r @ r) / (p @ Ap)
    x_new = x + alpha * p
    r_new = r - alpha * Ap
    beta = (r_new @ r_new) / (r @ r)
    return alpha, beta, x_new, r_new, r_new + beta * p

A = np.array([[2.0, 1.0], [1.0, 3.0]])
b = np.array([1.0, 1.0])
x0, r0 = np.zeros(2), b.copy()
alpha0, beta0, x1, r1, p1 = cg_step(A, x0, r0, r0.copy())
print("alpha0 =", alpha0, "(2/7 =", 2 / 7, ")")
print("x1 =", x1, " r1 =", r1, " (1/7 =", 1 / 7, ")")
print("r1 . r0 =", r1 @ r0, " zero up to rounding:", np.isclose(r1 @ r0, 0.0))
```

```text
alpha0 = 0.2857142857142857 (2/7 = 0.2857142857142857 )
x1 = [0.28571429 0.28571429]  r1 = [ 0.14285714 -0.14285714]  (1/7 = 0.14285714285714285 )
r1 . r0 = 1.1102230246251565e-16  zero up to rounding: True
```

## 4. The full run

Start: $`\mathbf{r}_0 = \mathbf{p}_0 = (1, 0)`$, $`A\mathbf{p}_0 = (2, -1)`$, $`\mathbf{p}_0^\top A\mathbf{p}_0 = 2`$, so $\alpha_0 = 1/2$ and $`\mathbf{x}_1 = (0.5, 0)`$, $`\mathbf{r}_1 = (1, 0) - 0.5(2, -1) = (0, 0.5)`$. Then $\beta_0 = 0.25/1 = 0.25$ and $`\mathbf{p}_1 = (0, 0.5) + 0.25(1, 0) = (0.25, 0.5)`$.

Second step: $`A\mathbf{p}_1 = (0.5 - 0.5,\ -0.25 + 1) = (0, 0.75)`$ and $`\mathbf{p}_1^\top A\mathbf{p}_1 = 0.375`$, so $\alpha_1 = 0.25/0.375 = 2/3$. Then $`\mathbf{x}_2 = (0.5 + 1/6,\ 1/3) = (2/3, 1/3)`$ and $`\mathbf{r}_2 = \mathbf{0}`$.

Checks: $`\mathbf{p}_0^\top A\mathbf{p}_1 = (1, 0)\cdot(0, 0.75) = 0`$, and $`A\mathbf{x}_2 = (4/3 - 1/3,\ -2/3 + 2/3) = (1, 0) = \mathbf{b}`$.

```python
A = np.array([[2.0, -1.0], [-1.0, 2.0]])
b = np.array([1.0, 0.0])
x, r = np.zeros(2), b.copy()
p = r.copy()
dirs = []
for k in range(2):
    dirs.append(p)
    alpha, beta, x, r, p_next = cg_step(A, x, r, p)
    print(f"k = {k}: alpha = {alpha:.4f}, beta = {beta:.4f}, p = {dirs[-1]}, x = {x}")
    p = p_next
print("residual after two steps:", r)
print("p0' A p1 =", dirs[0] @ A @ dirs[1], "  A x = b:", np.allclose(A @ x, b), "  x = (2/3, 1/3):", np.allclose(x, [2 / 3, 1 / 3]))
```

```text
k = 0: alpha = 0.5000, beta = 0.2500, p = [1. 0.], x = [0.5 0. ]
k = 1: alpha = 0.6667, beta = 0.0000, p = [0.25 0.5 ], x = [0.66666667 0.33333333]
residual after two steps: [0. 0.]
p0' A p1 = 0.0   A x = b: True   x = (2/3, 1/3): True
```

## 5. Why at most $n$ steps

(a) Two. In exact arithmetic CG finishes in at most as many steps as $A$ has distinct eigenvalues, here $2$ and $7$. The reason: after $k$ steps CG's error is a degree-$`k`$ polynomial in $A$ applied to the starting error, and CG picks the best such polynomial with value $1$ at $0$. The polynomial $(1 - t/2)(1 - t/7)$ is zero at both eigenvalues, so two steps can remove the whole error. The code below checks this on a random matrix with these eigenvalues.

(b) Write the error as $`\mathbf{e} = \mathbf{x} - \mathbf{x}^*`$, so that $`f(\mathbf{x}) = f(\mathbf{x}^*) + \frac12\mathbf{e}^\top A\mathbf{e}`$. Conjugate directions $`\mathbf{p}_0, \dots, \mathbf{p}_{n-1}`$ form a basis, so $`\mathbf{e} = \sum_j c_j\mathbf{p}_j`$. In $\mathbf{e}^\top A\mathbf{e}$ the cross terms $`c_ic_j\,\mathbf{p}_i^\top A\mathbf{p}_j`$ vanish, leaving $`\sum_j c_j^2\,\mathbf{p}_j^\top A\mathbf{p}_j`$, a sum of $n$ separate parabolas. An exact search along $`\mathbf{p}_j`$ removes exactly the term $`c_j\mathbf{p}_j`$ from the error and does not touch the others, so after $n$ searches every term is gone. With merely perpendicular directions the cross terms stay, so a search along one direction changes the best step along another.

```python
rng = np.random.default_rng(0)
Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
A3 = (Q * np.array([2.0, 2.0, 7.0])) @ Q.T
b3 = rng.normal(size=3)

def cg(matvec, b, tol=1e-10, maxit=None, precond=None):
    b = np.asarray(b, dtype=float)
    x = np.zeros_like(b)
    r = b.copy()
    z = r if precond is None else precond(r)
    p, rz = z.copy(), r @ z
    norms = [np.linalg.norm(r)]
    for _ in range(maxit or len(b)):
        if norms[-1] <= tol * np.linalg.norm(b):
            break
        Ap = matvec(p)
        alpha = rz / (p @ Ap)
        x = x + alpha * p
        r = r - alpha * Ap
        z = r if precond is None else precond(r)
        rz, rz_old = r @ z, rz
        p = z + (rz / rz_old) * p
        norms.append(np.linalg.norm(r))
    return x, norms

x3, norms = cg(lambda v: A3 @ v, b3, tol=1e-12)
print("steps:", len(norms) - 1, " residual norms:", np.array(norms))
print("solves the system:", np.allclose(A3 @ x3, b3))
```

```text
steps: 2  residual norms: [1.41119467e+00 8.02965980e-01 1.96751599e-16]
solves the system: True
```

## 6. Rates for $\kappa = 100$

(a) Steepest descent: $99/101 \approx 0.9802$. CG: $9/11 \approx 0.8182$.

(b) Steepest descent needs $(99/101)^k \le 10^{-6}$, so $k \ge \ln(10^6)/\ln(101/99) \approx 691$. CG needs $`2\,(9/11)^k \le 10^{-6}`$, so $k \ge \ln(2\cdot10^6)/\ln(11/9) \approx 73$.

(c) For $\kappa = 10^4$ the factors are $0.9998$ and $99/101 \approx 0.9802$, giving about $69{,}000$ and $726$ steps. Multiplying $\kappa$ by $100$ multiplies the steepest-descent count by about $100$ and the CG count by about $10$: steepest descent scales like $\kappa$ and CG like $\sqrt\kappa$.

```python
def steps_needed(kappa, shrink=1e-6):
    f_sd = (kappa - 1) / (kappa + 1)
    f_cg = (np.sqrt(kappa) - 1) / (np.sqrt(kappa) + 1)
    k_sd = int(np.ceil(np.log(shrink) / np.log(f_sd)))
    k_cg = int(np.ceil(np.log(shrink / 2) / np.log(f_cg)))
    return f_sd, f_cg, k_sd, k_cg

for kappa in [100.0, 1e4]:
    f_sd, f_cg, k_sd, k_cg = steps_needed(kappa)
    print(f"kappa = {kappa:7.0f}: factors {f_sd:.4f} and {f_cg:.4f};  steps {k_sd} (steepest descent) and {k_cg} (CG)")
```

```text
kappa =     100: factors 0.9802 and 0.8182;  steps 691 (steepest descent) and 73 (CG)
kappa =   10000: factors 0.9998 and 0.9802;  steps 69078 (steepest descent) and 726 (CG)
```

## 7. A Jacobi preconditioner

(a) The trace is $401$ and the determinant is $400 - 4 = 396$, so the eigenvalues are about $400.01$ and $0.990$, and $\kappa \approx 404$.

(b) With $D = \operatorname{diag}(400, 1)$, $D^{-1/2}AD^{-1/2}$ has ones on the diagonal and $2/\sqrt{400\cdot1} = 0.1$ off it, so it is $`\begin{pmatrix}1&0.1\\0.1&1\end{pmatrix}`$ with eigenvalues $0.9$ and $1.1$, and $\kappa \approx 1.22$.

(c) The CG factor $\frac{\sqrt\kappa - 1}{\sqrt\kappa + 1}$ goes from about $0.905$ to about $0.05$, so the error shrinks about twenty times faster per step. The diagonal is cheap because applying $M^{-1}$ is one division per entry and storing $M$ costs one number per row.

```python
A = np.array([[400.0, 2.0], [2.0, 1.0]])
D_inv_half = np.diag(1 / np.sqrt(np.diag(A)))
A_scaled = D_inv_half @ A @ D_inv_half
for name, M in [("A", A), ("D^-1/2 A D^-1/2", A_scaled)]:
    kappa = np.linalg.cond(M)
    print(f"{name:16s} eigenvalues {np.linalg.eigvalsh(M).round(3)}  kappa = {kappa:.2f}  CG factor = {(np.sqrt(kappa) - 1) / (np.sqrt(kappa) + 1):.3f}")
```

```text
A                eigenvalues [  0.99 400.01]  kappa = 404.06  CG factor = 0.905
D^-1/2 A D^-1/2  eigenvalues [0.9 1.1]  kappa = 1.22  CG factor = 0.050
```

## 8. Compute $\rho$ and update the radius

(a) $\rho = (10 - 7)/8 = 0.375$. It lies between $1/4$ and $3/4$ and is above $0.1$: accept, and $\Delta$ stays $2$.

(b) $\rho = 0.1/4 = 0.025$. It is below $1/4$, so shrink: $\Delta = 0.25$. It is also below $0.1$, so reject the step and stay at $\mathbf{x}$.

(c) $\rho = 8/7.6 \approx 1.053$. It exceeds $3/4$ and $\lVert\mathbf{p}\rVert = \Delta$: accept, and double $\Delta$ to $3$.

(d) The same $\rho \approx 1.053$, but $\lVert\mathbf{p}\rVert = 0.6 < 1.5$. Accept, and keep $\Delta = 1.5$, because the boundary was not what stopped the step.

```python
def update_radius(f_old, f_new, predicted, step_norm, delta, accept=0.1):
    rho = (f_old - f_new) / predicted
    new_delta = delta
    if rho < 0.25:
        new_delta = delta / 4
    elif rho > 0.75 and np.isclose(step_norm, delta):
        new_delta = 2 * delta
    return rho, rho > accept, new_delta

cases = {"a": (10, 7, 8, 2, 2), "b": (10, 9.9, 4, 1, 1), "c": (10, 2, 7.6, 1.5, 1.5), "d": (10, 2, 7.6, 0.6, 1.5)}
for name, args in cases.items():
    rho, accepted, new_delta = update_radius(*args)
    print(f"({name}) rho = {rho:.3f}  accepted: {accepted!s:5s}  new radius = {new_delta}")
```

```text
(a) rho = 0.375  accepted: True   new radius = 2
(b) rho = 0.025  accepted: False  new radius = 0.25
(c) rho = 1.053  accepted: True   new radius = 3.0
(d) rho = 1.053  accepted: True   new radius = 1.5
```

## 9. Cauchy point and dogleg

(a) $\mathbf{g}^\top\mathbf{g} = 72$ and $\mathbf{g}^\top B\mathbf{g} = 2\cdot36 + 6\cdot36 = 288$, so $\mathbf{p}^U = -\frac{72}{288}\mathbf{g} = (-1.5, 1.5)$, of length $2.121$. The Newton point is $\mathbf{p}^B = -B^{-1}\mathbf{g} = (-3, 1)$, of length $3.162$.

(b) For $\Delta = 1$, $\mathbf{p}^U$ lies outside the circle, so the Cauchy point is $-\Delta\mathbf{g}/\lVert\mathbf{g}\rVert = (-0.707, 0.707)$. For $\Delta = 3$, $\mathbf{p}^U$ is inside, so the Cauchy point is $\mathbf{p}^U = (-1.5, 1.5)$.

(c) For $\Delta = 2.5$ we have $2.121 < 2.5 < 3.162$, the dogleg case. With $\mathbf{d} = \mathbf{p}^B - \mathbf{p}^U = (-1.5, -0.5)$ we need $\lVert\mathbf{p}^U + \tau\mathbf{d}\rVert^2 = 6.25$: $2.5\tau^2 + 3\tau + 4.5 = 6.25$, so $2.5\tau^2 + 3\tau - 1.75 = 0$ and $\tau \approx 0.4296$. The step is $(-2.144, 1.285)$.

(d) Here $\mathbf{g}^\top B\mathbf{g} = 2 - 4 = -2 \le 0$. The formula $\mathbf{p}^U = -\frac{\mathbf{g}^\top\mathbf{g}}{\mathbf{g}^\top B\mathbf{g}}\mathbf{g}$ would divide by a negative number and point uphill. The model keeps falling along $-\mathbf{g}$, so the Cauchy point is on the circle: $-\mathbf{g}/\lVert\mathbf{g}\rVert = (-0.447, -0.894)$.

```python
def cauchy_point(g, B, delta):
    gBg = g @ B @ g
    tau = 1.0 if gBg <= 0 else min(np.linalg.norm(g) ** 3 / (delta * gBg), 1.0)
    return -tau * delta / np.linalg.norm(g) * g

def dogleg(g, B, delta):
    p_newton = -np.linalg.solve(B, g)
    if np.linalg.norm(p_newton) <= delta:
        return p_newton
    p_u = -(g @ g) / (g @ B @ g) * g
    if np.linalg.norm(p_u) >= delta:
        return cauchy_point(g, B, delta)
    d = p_newton - p_u
    a, b2, c = d @ d, 2 * p_u @ d, p_u @ p_u - delta**2
    tau = (-b2 + np.sqrt(b2**2 - 4 * a * c)) / (2 * a)
    return p_u + tau * d

g, B = np.array([6.0, -6.0]), np.diag([2.0, 6.0])
p_u = -(g @ g) / (g @ B @ g) * g
p_b = -np.linalg.solve(B, g)
print("(a) p_U =", p_u, "length", round(np.linalg.norm(p_u), 3), "  Newton point", p_b, "length", round(np.linalg.norm(p_b), 3))
print("(b) Cauchy, Delta = 1:", cauchy_point(g, B, 1.0).round(3), "  Delta = 3:", cauchy_point(g, B, 3.0))
step = dogleg(g, B, 2.5)
print("(c) dogleg, Delta = 2.5:", step.round(3), " length", round(np.linalg.norm(step), 3))
g2, B2 = np.array([1.0, 2.0]), np.diag([2.0, -1.0])
print("(d) g'Bg =", g2 @ B2 @ g2, " Cauchy point:", cauchy_point(g2, B2, 1.0).round(3))
```

```text
(a) p_U = [-1.5  1.5] length 2.121   Newton point [-3.  1.] length 3.162
(b) Cauchy, Delta = 1: [-0.707  0.707]   Delta = 3: [-1.5  1.5]
(c) dogleg, Delta = 2.5: [-2.144  1.285]  length 2.5
(d) g'Bg = -2.0  Cauchy point: [-0.447 -0.894]
```

## 10. CG from scratch

The function `cg` from problem 5 already does (a) and (d): it uses the matrix only through `matvec`, and accepts a `precond` function. For (b) the tridiagonal matrix is the 1D Laplacian, whose eigenvalues are all different, so there are no clusters to help. The all-ones right-hand side has no component along the eigenvectors that are odd under flipping the grid left to right, which leaves only $n/2$ useful directions, and CG finishes in about $n/2$ steps. For (c) the residuals are mutually perpendicular, so $R^\top R$ should be diagonal up to rounding, and the off-diagonal entries grow slowly as round-off erodes the orthogonality. For (d) the matrix $SAS$ has rows and columns on very different scales, which Jacobi preconditioning removes.

```python
import scipy.sparse as sp

n = 200
A_lap = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n, n)).tocsr()
ones = np.ones(n)
x_cg, norms = cg(lambda v: A_lap @ v, ones, tol=1e-10, maxit=2 * n)
x_ref = np.linalg.solve(A_lap.toarray(), ones)
print("(b) iterations:", len(norms) - 1, "for n =", n, "  matches np.linalg.solve:", np.allclose(x_cg, x_ref))

# (c) first ten residuals for a random right-hand side, collected by re-running the recurrence
rhs = np.random.default_rng(3).normal(size=n)
x, r = np.zeros(n), rhs.copy()
p, R = r.copy(), [r.copy()]
for _ in range(9):
    Ap = A_lap @ p
    alpha = (r @ r) / (p @ Ap)
    x, r_new = x + alpha * p, r - alpha * Ap
    p, r = r_new + (r_new @ r_new) / (r @ r) * p, r_new
    R.append(r.copy())
R = np.array(R).T
G = R.T @ R
off = G - np.diag(np.diag(G))
print("(c) largest off-diagonal entry of R'R relative to the smallest diagonal entry: %.1e" % (np.abs(off).max() / np.diag(G).min()))

# (d) badly scaled version with and without Jacobi preconditioning
S = sp.diags(np.linspace(1, 30, n))
A_bad = (S @ A_lap @ S).tocsr()
diag = A_bad.diagonal()
_, plain = cg(lambda v: A_bad @ v, ones, tol=1e-8, maxit=20000)
x_pre, pre = cg(lambda v: A_bad @ v, ones, tol=1e-8, maxit=20000, precond=lambda r: r / diag)
print("(d) iterations: plain", len(plain) - 1, " Jacobi", len(pre) - 1,
      " same answer:", np.allclose(x_pre, np.linalg.solve(A_bad.toarray(), ones), rtol=1e-5, atol=1e-8))
```

```text
(b) iterations: 100 for n = 200   matches np.linalg.solve: True
(c) largest off-diagonal entry of R'R relative to the smallest diagonal entry: 5.0e-16
(d) iterations: plain 516  Jacobi 200  same answer: True
```

Part (b) takes about $n/2$ steps because of the symmetry of the right-hand side. In (c) the off-diagonal entries are at rounding level for the first ten residuals. In (d), Jacobi removes the effect of the scaling $S$, although the Laplacian's own wide spread of eigenvalues remains, so the count falls but stays large.
