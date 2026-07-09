# HW3 — Fourier Series & the Continuous-Time Fourier Transform

Topics: the exponential Fourier series of a periodic square wave, the CTFT of a
decaying exponential and a rectangular pulse, and Parseval's theorem.

Numeric checks: `verify_homework.py::hw3`, tests in `test_homework.py`.

---

## Problem 3.1 — Fourier series of a square wave

Let $x(t)$ have period $T=2$ with $x(t)=1$ on $(0,1)$ and $0$ on $(1,2)$;
fundamental $\omega_0 = 2\pi/T = \pi$. The exponential FS coefficients:

$$a_k=\frac{1}{T}\int_0^{T}x(t)e^{-jk\omega_0 t}\,dt
     =\frac12\int_0^{1}e^{-jk\pi t}\,dt.$$

For $k=0$: $a_0=\tfrac12$ (the average value). For $k\ne 0$:

$$a_k=\frac12\cdot\frac{1-e^{-jk\pi}}{jk\pi}
     =\frac{1-(-1)^k}{j2k\pi}
     =\begin{cases}\dfrac{1}{jk\pi}, & k\ \text{odd},\\[4pt] 0, & k\ \text{even}.\end{cases}$$

So only **odd harmonics** survive, with $|a_k| = \dfrac{1}{\pi|k|}$.
Boxed: $\ a_0=\tfrac12,\ a_1=\tfrac{1}{j\pi},\ a_3=\tfrac{1}{j3\pi},\dots$

---

## Problem 3.2 — CTFT of a decaying exponential

$x(t)=e^{-at}u(t)$, $a>0$:

$$X(j\omega)=\int_0^{\infty}e^{-at}e^{-j\omega t}\,dt
           =\frac{1}{a+j\omega},\qquad
  |X(j\omega)|=\frac{1}{\sqrt{a^2+\omega^2}}.$$

At $\omega=0$, $|X|=1/a$; the magnitude is a low-pass (Lorentzian) shape with
half-power bandwidth $\omega=a$ where $|X|^2$ drops to half its peak. For $a=2$,
$|X(0)|=\boxed{0.5}$ and the half-power point is at $\omega=2$.

---

## Problem 3.3 — CTFT of a rectangular pulse

$x(t)=1$ for $|t|<T_p/2$, else $0$:

$$X(j\omega)=\int_{-T_p/2}^{T_p/2}e^{-j\omega t}\,dt
           =\frac{2\sin(\omega T_p/2)}{\omega}
           =T_p\,\operatorname{sinc}\!\Big(\frac{\omega T_p}{2\pi}\Big).$$

$X(0)=T_p$ (the area), and the first zero-crossings are at
$\omega=\pm 2\pi/T_p$. This time–frequency reciprocity (narrow pulse ⇔ wide
spectrum) is the qualitative heart of the sampling and windowing labs.

---

## Problem 3.4 — Parseval's theorem for the Fourier series

$$\frac{1}{T}\int_{T}|x(t)|^2\,dt=\sum_{k=-\infty}^{\infty}|a_k|^2.$$

Left side for the square wave: $\dfrac1T\int_0^1 1\,dt=\dfrac12$.

Right side: $|a_0|^2 + 2\displaystyle\sum_{k\ \text{odd}>0}\frac{1}{\pi^2 k^2}
= \frac14 + \frac{2}{\pi^2}\underbrace{\sum_{k\ \text{odd}>0}\frac{1}{k^2}}_{\pi^2/8}
= \frac14+\frac14 = \boxed{\frac12}.$

Both sides equal $\tfrac12$ — power is conserved between the time and harmonic
domains. The script truncates the harmonic sum and shows it converges to
$\tfrac12$.
