# HW4 — DTFT, DFT & the Sampling Theorem

Topics: the DTFT of an exponential and of a rectangular window (Dirichlet
kernel), the DFT of a sinusoid, and aliasing under the sampling theorem.

Numeric checks: `verify_homework.py::hw4`, tests in `test_homework.py`.

---

## Problem 4.1 — DTFT of a one-sided exponential

$x[n]=a^n u[n]$, $|a|<1$:

$$X(e^{j\omega})=\sum_{n=0}^{\infty}a^n e^{-j\omega n}
              =\frac{1}{1-a\,e^{-j\omega}},$$

a convergent geometric series. Magnitude
$|X(e^{j\omega})| = \dfrac{1}{\sqrt{1-2a\cos\omega+a^2}}$, giving
$X(e^{j0})=\dfrac{1}{1-a}$ (peak, low-pass for $0<a<1$) and
$X(e^{j\pi})=\dfrac{1}{1+a}$. For $a=0.5$: $X(1)=\boxed{2}$, $X(-1)=\tfrac23$.

---

## Problem 4.2 — DTFT of a rectangular window (Dirichlet kernel)

$x[n]=1$ for $0\le n\le N-1$:

$$X(e^{j\omega})=\sum_{n=0}^{N-1}e^{-j\omega n}
              =e^{-j\omega(N-1)/2}\,\frac{\sin(\omega N/2)}{\sin(\omega/2)}.$$

The magnitude is the **Dirichlet kernel** $\left|\frac{\sin(\omega N/2)}
{\sin(\omega/2)}\right|$: a main lobe of height $N$ at $\omega=0$ and zeros at
$\omega = 2\pi m/N$. For $N=8$ the peak is $\boxed{8}$ and the first null is at
$\omega=\pi/4$. This is exactly the spectral leakage / resolution trade-off seen
when we window signals before the FFT in Lab 3.

---

## Problem 4.3 — Sampling theorem & aliasing

A sinusoid $x(t)=\cos(2\pi f_0 t)$ sampled at rate $f_s$ yields
$x[n]=\cos(2\pi (f_0/f_s) n)$. Because $\cos$ is $2\pi$-periodic and even in its
digital frequency, $f_0$ is indistinguishable from any
$f_0 + m f_s$ and from $-f_0$. The observed (aliased) frequency is

$$f_{\text{app}} = \big|\,f_0 - f_s\,\mathrm{round}(f_0/f_s)\,\big|\in[0,f_s/2].$$

*Example.* $f_0=100$ Hz sampled at $f_s=150$ Hz:
$f_{\text{app}}=|100-150|=\boxed{50\ \text{Hz}}$. Reconstruction is exact only
when $f_s>2f_{\max}$ (Nyquist), which is demonstrated end-to-end in Lab 2.

---

## Problem 4.4 — DFT of a sinusoid

For $x[n]=\cos(2\pi k_0 n/N)$, $n=0,\dots,N-1$, with integer $k_0$
(so a whole number of periods fits in the window):

$$X[k]=\sum_{n=0}^{N-1}\cos\!\Big(\tfrac{2\pi k_0 n}{N}\Big)e^{-j2\pi kn/N}
     =\frac{N}{2}\big(\delta[k-k_0]+\delta[k-(N-k_0)]\big).$$

Two spectral lines, each of height $N/2$, at bins $k_0$ and $N-k_0$ (the
positive and negative frequency). For $N=16$, $k_0=3$ the DFT is zero except
$X[3]=X[13]=\boxed{8}$. When $k_0$ is *not* an integer the energy smears across
bins — spectral leakage, mitigated by windowing.
