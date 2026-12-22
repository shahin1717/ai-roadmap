# Solutions: Random Variables

Worked answers to the [problems](problems.md). The code output in problem 10 was produced by running the code. Back to the [topic](../README.md).

## 1. From outcomes to a PMF

(a) Independence lets us multiply.

| Outcome (push, text) | Probability | $Y$ |
|---|---|---|
| (lost, lost) | $0.1 \times 0.3 = 0.03$ | 0 |
| (lost, arrives) | $0.1 \times 0.7 = 0.07$ | 1 |
| (arrives, lost) | $0.9 \times 0.3 = 0.27$ | 3 |
| (arrives, arrives) | $0.9 \times 0.7 = 0.63$ | 4 |

(b) Each value comes from one outcome, so $p(0) = 0.03$, $p(1) = 0.07$, $p(3) = 0.27$, $p(4) = 0.63$, which add to $1$. The support is $`\{0, 1, 3, 4\}`$. (c) $P(Y \ge 3) = 0.27 + 0.63 = 0.9$, the chance that the push arrives.

## 2. An unknown constant

(a) $c(1 + 4 + 9) = 1$, so $c = 1/14$. (b) $P(K \le 2) = 5/14$ and $P(K > 1) = 1 - 1/14 = 13/14$. (c) $F(2.7) = P(K \le 2.7) = P(K \le 2) = 5/14$.

## 3. Reading a staircase

(a) The masses are the jump sizes: $p(0) = 0.15$, $p(2) = 0.40$, $p(5) = 0.30$, $p(6) = 0.15$.

(b) $P(X \le 2) = F(2) = 0.55$. $P(X < 2) = F(2^-) = 0.15$. $P(2 < X \le 5) = F(5) - F(2) = 0.30$. $P(2 \le X \le 5) = F(5) - F(2^-) = 0.70$.

(c) $F$ first reaches $0.5$ at $x = 2$, so the median is $2$. (d) $F(2) = 0.55 < 0.7$ and $F(5) = 0.85 \ge 0.7$, so the sampler returns $5$.

## 4. Valid or not?

(a) No. The values add to $1$, but $p(1) = -1/5$ is negative. (b) Yes. It is non-negative and has area $3 \times \tfrac13 = 1$. A height of $3$ is fine for a density. (c) Yes. It never decreases, goes from $0$ to $1$ and is right-continuous. It jumps from $0.5$ to $1$ at $x = 1$, so $P(X = 1) = 0.5$: a mixed variable, half uniform on $[0, 1)$ and half a point mass at $1$. (d) No. It decreases between $0$ and $1$. (e) No. It is negative on $[-1, 0)$.

## 5. Normalise, integrate, invert

(a) $\int_0^3 (1 + x) dx = 3 + 4.5 = 7.5$, so $c = 2/15$.

(b) $F(x) = 0$ for $x < 0$, $F(x) = \frac{2}{15}\left(x + \frac{x^2}{2}\right) = \frac{2x + x^2}{15}$ for $0 \le x \le 3$, and $1$ for $x > 3$. Check: $F(3) = 15/15$.

(c) $F(2) - F(1) = \frac{8}{15} - \frac{3}{15} = \frac13$.

(d) $\frac{2x + x^2}{15} = \frac12$ gives $x^2 + 2x - 7.5 = 0$, so $x = -1 \pm \sqrt{8.5}$. The root inside $[0, 3]$ is $-1 + \sqrt{8.5} \approx 1.915$.

## 6. Units

(a) The width is $0.2$ seconds, so $f_X(x) = 5$ per second on $[0.05, 0.25]$. (b) $P(X = 0.1) = 0$ and $P(0.1 \le X \le 0.15) = 5 \times 0.05 = 0.25$.

(c) $h(y) = y/1000$, so $f_Y(y) = 5 \times \frac{1}{1000} = 0.005$ per millisecond on $[50, 250]$.

(d) $\ln 5 \approx 1.609$ and $\ln 0.005 \approx -5.298$. They differ by $\ln 1000 \approx 6.908$, whatever the delay. Compare log densities only when they use the same units.

## 7. Latency percentiles

(a) $F(0) = 0$. Writing $F(t) = 1 - 9/(t^2 + 9)$ shows that it increases for $t \ge 0$ and tends to $1$.

(b) $f(t) = F'(t) = \dfrac{18t}{(t^2 + 9)^2}$ for $t > 0$, and $0$ for $t < 0$.

(c) $\dfrac{t^2}{t^2 + 9} = q$ gives $t^2 (1 - q) = 9q$, so $Q(q) = 3\sqrt{q/(1 - q)}$.

(d) $Q(0.5) = 3$, $Q(0.9) = 3 \times 3 = 9$ and $Q(0.99) = 3\sqrt{99} \approx 29.85$. In milliseconds: p50 is $300$, p90 is $900$ and p99 is about $2985$.

(e) $F(9) - F(3) = 0.9 - 0.5 = 0.4$.

## 8. A monotonic function

(a) $Y$ lies in $[1, e^2]$. There $F_Y(y) = P(e^X \le y) = P(X \le \ln y) = \dfrac{\ln y}{2}$. It is $0$ below $1$ and $1$ above $e^2$.

(b) $g(x) = e^x$ is strictly increasing with inverse $h(y) = \ln y$ and $h'(y) = 1/y$. So $f_Y(y) = \tfrac12 \cdot \tfrac1y = \dfrac{1}{2y}$ on $[1, e^2]$. The area is $\tfrac12 (\ln e^2 - \ln 1) = 1$.

(c) $\ln y / 2 = 0.5$ gives $y = e \approx 2.718$, which is $g$ applied to the median of $X$. $P(Y \le 3) = \ln 3 / 2 \approx 0.549$.

## 9. A function that is not monotonic

(a) $\lvert x \rvert$ falls on $[-1, 0]$ and rises on $[0, 2]$, so it has no single inverse: two values of $x$ can give the same $y$.

(b) $F_Y(y) = P(-y \le X \le y)$, and the density of $X$ is $1/3$ on $[-1, 2]$.

- For $0 \le y \le 1$ the whole interval $[-y, y]$ lies in the support: $F_Y(y) = 2y/3$.
- For $1 < y \le 2$ the left end is cut off at $-1$: $F_Y(y) = (y + 1)/3$.

(c) $f_Y(y) = 2/3$ for $0 < y < 1$ and $1/3$ for $1 < y < 2$. Near zero, both signs of $X$ contribute. The median solves $2y/3 = 0.5$, so $y = 0.75$.

## 10. A zero-inflated sampler

(a) $F(h) = 0$ for $h < 0$. At $0$ it jumps to $0.4$. For $0 \le h \le 8$ the positive part adds $0.6$ times its own CDF, $\int_0^h s/32 ds = h^2/64$:

$$F(h) = 0.4 + 0.6 \cdot \frac{h^2}{64}, \qquad 0 \le h \le 8,$$

and $F(h) = 1$ for $h > 8$.

(b) If $u \le 0.4$ then $Q(u) = 0$. Otherwise solve $0.4 + 0.6 h^2/64 = u$, giving $Q(u) = 8\sqrt{(u - 0.4)/0.6}$.

(c) to (e):

```python
import numpy as np

rng = np.random.default_rng(7)

def F(h):                                             # true CDF of H
    h = np.asarray(h, dtype=float)
    return np.where(h < 0, 0.0, 0.4 + 0.6 * np.clip(h, 0, 8) ** 2 / 64)

def Q(u):                                             # quantile function
    u = np.asarray(u, dtype=float)
    return np.where(u <= 0.4, 0.0, 8 * np.sqrt(np.clip(u - 0.4, 0, None) / 0.6))

def sample(n):
    return Q(rng.random(n))

h = sample(200_000)
for x in [0, 2, 4, 6, 8]:
    print(f"h={x}: empirical {np.mean(h <= x):.3f}  true {float(F(x)):.3f}")
print("fraction of zeros:", round(float(np.mean(h == 0)), 3))
for q in [0.5, 0.9]:
    print(f"q={q}: exact {float(Q(q)):.3f}  from samples {np.quantile(h, q):.3f}")
```

```text
h=0: empirical 0.400  true 0.400
h=2: empirical 0.437  true 0.438
h=4: empirical 0.548  true 0.550
h=6: empirical 0.737  true 0.738
h=8: empirical 1.000  true 1.000
fraction of zeros: 0.4
q=0.5: exact 3.266  from samples 3.286
q=0.9: exact 7.303  from samples 7.296
```

The exact median is $8\sqrt{1/6} \approx 3.266$ hours. The sample values are within about $0.02$ of the exact ones.
