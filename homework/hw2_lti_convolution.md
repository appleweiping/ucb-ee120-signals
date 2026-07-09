# HW2 — LTI Systems, Convolution & Difference Equations

Topics: discrete and continuous convolution, impulse/step response of a
difference equation, and the complex-exponential eigenfunction property.

Numeric checks: `verify_homework.py::hw2`, tests in `test_homework.py`.

---

## Problem 2.1 — Discrete convolution

$x[n]=\{1,2,3\}$, $h[n]=\{1,1,1\}$ (both starting at $n=0$).

$$y[n]=\sum_k x[k]\,h[n-k].$$

Sliding the flipped $h$:

$$y = \{\,1,\;1{+}2,\;1{+}2{+}3,\;2{+}3,\;3\,\} = \boxed{\{1,\,3,\,6,\,5,\,3\}}.$$

Length $= 3+3-1 = 5$, and $\sum y = 18 = (\sum x)(\sum h)=6\cdot 3$ ✓ (the
DC/area property of convolution).

---

## Problem 2.2 — Continuous convolution

$x(t)=e^{-t}u(t)$ convolved with $h(t)=u(t)$:

$$y(t)=\int_{-\infty}^{\infty} x(\tau)h(t-\tau)\,d\tau
     =\int_0^{t} e^{-\tau}\,d\tau = \big(1-e^{-t}\big)u(t).$$

So the step response of the RC-like system $h=u$ driven by $e^{-t}u(t)$ rises
from 0 to the asymptote $\boxed{1}$ as $t\to\infty$.

---

## Problem 2.3 — Difference equation → impulse & step response

$$y[n] - \tfrac12\,y[n-1] = x[n].$$

**Impulse response** ($x=\delta$): with $y[-1]=0$, $y[0]=1$, $y[1]=\tfrac12$,
$y[2]=\tfrac14,\dots$

$$\boxed{h[n] = \left(\tfrac12\right)^n u[n].}$$

The system is **BIBO stable** because the single pole at $z=\tfrac12$ lies inside
the unit circle and $\sum_n |h[n]| = \frac{1}{1-1/2}=2<\infty$.

**Step response** ($x=u$):

$$s[n]=\sum_{k=0}^{n}\left(\tfrac12\right)^k
      = \frac{1-(1/2)^{n+1}}{1-1/2}
      = 2 - \left(\tfrac12\right)^{n}, \quad n\ge 0,$$

so $s[\infty] = \boxed{2}$, matching the DC gain $H(1)=\frac{1}{1-1/2}=2$.

---

## Problem 2.4 — Eigenfunction property

Complex exponentials are the eigenfunctions of LTI systems: if
$x[n]=z^n$ then

$$y[n]=\sum_k h[k]z^{\,n-k} = z^n\underbrace{\sum_k h[k]z^{-k}}_{H(z)} = H(z)\,z^n.$$

For $h[n]=(1/2)^n u[n]$,

$$H(z)=\sum_{n\ge 0}\left(\tfrac12\right)^n z^{-n}=\frac{1}{1-\tfrac12 z^{-1}},
\quad |z|>\tfrac12.$$

Evaluated on the unit circle $z=e^{j\omega}$, the frequency response is
$H(e^{j\omega})=\dfrac{1}{1-\tfrac12 e^{-j\omega}}$, with

$$H(e^{j0}) = 2\ \ (\text{DC gain}),\qquad
  H(e^{j\pi}) = \tfrac{1}{1+1/2}=\tfrac23\ \ (\text{Nyquist}).$$

A low-pass characteristic, consistent with the exponentially-decaying $h[n]$.
The verification script feeds $e^{j\omega n}$ through the actual difference
equation and confirms the output equals $H(e^{j\omega})\,e^{j\omega n}$ in
steady state.
