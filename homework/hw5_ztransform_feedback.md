# HW5 — Laplace / z-Transforms, Poles & Feedback Stability

Topics: the Laplace and z-transforms with ROCs, pole–zero interpretation, and
the stability of discrete- and continuous-time feedback loops (the analytical
backbone of Lab 6).

Numeric checks: `verify_homework.py::hw5`, tests in `test_homework.py`.

---

## Problem 5.1 — Laplace transform

$x(t)=e^{-at}u(t)$:

$$X(s)=\int_0^{\infty}e^{-at}e^{-st}\,dt=\frac{1}{s+a},\qquad
  \text{ROC: }\operatorname{Re}\{s\}>-a.$$

A single pole at $s=-a$. The signal (and its LTI system) is stable exactly when
the pole is in the open left half-plane, $a>0$.

---

## Problem 5.2 — z-transform, poles & zeros

$x[n]=a^n u[n]$:

$$X(z)=\sum_{n\ge 0}a^n z^{-n}=\frac{1}{1-az^{-1}}=\frac{z}{z-a},
  \qquad \text{ROC: }|z|>|a|.$$

One pole at $z=a$, one zero at $z=0$. Discrete-time stability requires the pole
inside the unit circle: $|a|<1$. For $a=0.5$ the pole is at $\boxed{z=0.5}$ and
the system is stable.

---

## Problem 5.3 — Discrete feedback loop

Unity-feedback loop with forward path $G(z)=\dfrac{K}{z-0.5}$:

$$H_{\text{cl}}(z)=\frac{G(z)}{1+G(z)}=\frac{K}{z-0.5+K}.$$

Closed-loop pole at $z_p = 0.5-K$. Stability ($|z_p|<1$):

$$|0.5-K|<1 \;\Longrightarrow\; -0.5 < K < 1.5.$$

So the loop is stable for $\boxed{-0.5<K<1.5}$; e.g. $K=0.5$ places the pole at
$z=0$ (dead-beat), while $K=2$ pushes it to $z=-1.5$ (unstable). The script
sweeps $K$ and confirms the stability boundary.

---

## Problem 5.4 — Continuous feedback and the cart-pole (Lab 6)

A continuous plant with state feedback $u=-Kx$ has closed-loop dynamics
$\dot{x}=(A-BK)x$, which is stable iff every eigenvalue of $A-BK$ has negative
real part (Hurwitz).

For the inverted pendulum linearised about upright, the open-loop $A$ has a
**right-half-plane eigenvalue** $\lambda \approx +\sqrt{(M+m)g/(Ml)}$ (the pole
falls). With $M=1,\,m=0.1,\,l=0.5,\,g=9.81$:

$$\lambda_{\text{unstable}} = \sqrt{\frac{(1.1)(9.81)}{(1)(0.5)}}\approx
  \boxed{+4.646}.$$

The LQR feedback designed in `ee120.control` moves all four closed-loop
eigenvalues into the left half-plane (measured $\max\operatorname{Re}\lambda
\approx -1.24$), so the nonlinear simulation balances the pole. This is the
direct analytical justification for what Lab 6 shows numerically — verified by
`test_homework.py` against the same `control` module the lab uses.
