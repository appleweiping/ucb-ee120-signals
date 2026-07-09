# HW1 — Signals & Systems Fundamentals

Topics: signal energy/power, even–odd decomposition, discrete-time periodicity,
and the system properties (linearity, time-invariance, causality, stability).

Every boxed numeric result is re-derived numerically in
[`verify_homework.py`](verify_homework.py) (function `hw1`) and asserted in
[`../tests/test_homework.py`](../tests/test_homework.py).

---

## Problem 1.1 — Energy vs. power signals

**(a)** $x(t) = e^{-2t}\,u(t)$.

$$E = \int_{-\infty}^{\infty}|x(t)|^2\,dt = \int_0^{\infty} e^{-4t}\,dt
   = \left[-\tfrac14 e^{-4t}\right]_0^\infty = \boxed{\tfrac14}.$$

The energy is finite, so this is an **energy signal** and its average power is
$P = \lim_{T\to\infty}\frac{1}{2T}\int_{-T}^{T}|x|^2 = 0$.

**(b)** $x(t) = \cos(\omega_0 t)$.

$$P = \frac{1}{T_0}\int_0^{T_0}\cos^2(\omega_0 t)\,dt = \frac12,\qquad
E = \infty.$$

Finite non-zero power, infinite energy → **power signal**, $\boxed{P=\tfrac12}$.

---

## Problem 1.2 — Even–odd decomposition

Any signal splits uniquely into even and odd parts:

$$x_e[n]=\tfrac12\big(x[n]+x[-n]\big),\qquad x_o[n]=\tfrac12\big(x[n]-x[-n]\big),
\qquad x[n]=x_e[n]+x_o[n].$$

For $x[n] = \{\,\underset{n=0}{2},\,3,\,1,\,-1\,\}$ (zero elsewhere), evaluating on
$n\in[-3,3]$:

| $n$ | $-3$ | $-2$ | $-1$ | $0$ | $1$ | $2$ | $3$ |
|----|----|----|----|----|----|----|----|
| $x[n]$   | 0 | 0 | 0 | 2 | 3 | 1 | -1 |
| $x[-n]$  | -1 | 1 | 3 | 2 | 0 | 0 | 0 |
| $x_e[n]$ | -0.5 | 0.5 | 1.5 | 2 | 1.5 | 0.5 | -0.5 |
| $x_o[n]$ | 0.5 | -0.5 | -1.5 | 0 | 1.5 | 0.5 | -0.5 |

$x_e$ is symmetric and $x_o$ antisymmetric, and their sum returns $x[n]$.

---

## Problem 1.3 — System properties

For each system decide Linear (L), Time-Invariant (TI), Causal (C), Stable (S).

**(a)** $y[n] = x[n]\,x[n-1]$.

* *Linear?* No — $(\alpha x_1+\beta x_2)$ produces cross terms
  $\alpha\beta(x_1[n]x_2[n-1]+\dots)$. **Not linear.**
* *TI?* Shifting the input shifts the output identically → **TI**.
* *Causal?* Depends only on present/past → **causal**.
* *Stable?* $|x|\le B \Rightarrow |y|\le B^2$ → **BIBO stable**.

**(b)** $y(t) = t\,x(t)$.

* *Linear?* Yes (scaling by $t$ is linear in $x$).
* *TI?* No — the multiplier $t$ is time-dependent; a shifted input gives
  $t\,x(t-\tau)\neq y(t-\tau)=(t-\tau)x(t-\tau)$. **Not TI.**
* *Causal?* Yes. *Stable?* No — $t\,x(t)$ is unbounded as $t\to\infty$ even for
  bounded $x$.

**Summary:** (a) TI, C, S but nonlinear; (b) L, C but time-varying and unstable.

The linearity verdicts are checked numerically by feeding random
$x_1,x_2$ and comparing $S\{\alpha x_1+\beta x_2\}$ with
$\alpha S\{x_1\}+\beta S\{x_2\}$.

---

## Problem 1.4 — Periodicity of a discrete-time sinusoid

$x[n] = \cos\!\big(\tfrac{3\pi}{8}n\big)$ is periodic iff there is an integer
$N>0$ with $\tfrac{3\pi}{8}N = 2\pi k$ for some integer $k$, i.e.
$N = \tfrac{16k}{3}$. The smallest integer solution is $k=3\Rightarrow
\boxed{N=16}$.

Contrast: $x(t)=\cos(\tfrac{3\pi}{8}t)$ (continuous) is **always** periodic with
$T_0 = 2\pi/\omega_0 = 16/3$. Discrete sinusoids are periodic only when
$\omega/2\pi$ is rational.
