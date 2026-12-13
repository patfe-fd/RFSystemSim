"""Claim 6: zone-0 (real baseband) envelope with complex-pole fits."""
import numpy as np
from scipy.signal import lfilter
from t1_foh import foh

# true real system: 2nd-order lowpass (IF filter), conj-pole pair, fc=20 MHz, zeta=0.5
wn = 2*np.pi*20e6; z = 0.5
p = -z*wn + 1j*wn*np.sqrt(1-z**2)
R = wn**2/(2j*wn*np.sqrt(1-z**2))          # H(s) = wn^2/((s-p)(s-p*)) = R/(s-p) + R*/(s-p*)
f = np.linspace(0, 60e6, 300); s = 1j*2*np.pi*f
p2 = -2*np.pi*40e6 + 1j*2*np.pi*35e6; R2 = 2*np.pi*15e6*(1+0.5j)
Hd = R/(s-p) + np.conj(R)/(s-np.conj(p)) + R2/(s-p2) + np.conj(R2)/(s-np.conj(p2))

# (a) complex-pole fit on positive frequencies only (what a per-zone complex fit would give on [0, Δ])
P = 3   # band-limited fit with a budget that cannot be conj-symmetric
im = np.linspace(0, 2*np.pi*60e6, P); pp = -0.1*2*np.pi*60e6 + 1j*im
for _ in range(30):  # mini complex VF, single response
    Phi = 1/(s[:, None]-pp); A = np.hstack([Phi, np.ones((len(s), 1)), -Hd[:, None]*Phi])
    x = np.linalg.lstsq(A, Hd, rcond=None)[0]; c = x[P+1:]
    pp = np.linalg.eigvals(np.diag(pp)-np.outer(np.ones(P), c)); pp = np.where(pp.real > 0, -np.conj(pp), pp)
Phi = np.hstack([1/(s[:, None]-pp), np.ones((len(s), 1))]); X = np.linalg.lstsq(Phi, Hd, rcond=None)[0]
print(f"[6] complex fit on f>=0: poles {pp/2/np.pi/1e6} MHz, fit err {np.max(abs(Phi@X-Hd)):.1e}")
H_neg = (1/(-s[:, None]-pp)) @ X[:P] + X[P]
print(f"[6] at -f the complex model gives H(-f) != conj(H(f)): max dev {np.max(abs(H_neg-np.conj(Hd))):.2e}")

h = 1e-9; t = np.arange(3000)*h
u = (np.sin(2*np.pi*7e6*t) + 0.5*(t > 0.5e-6)).astype(float)   # real zone-0 signal
def run(poles, res, D):
    y = D*u.astype(complex)
    for pi, ri in zip(poles, res):
        a, b, g = foh(pi, ri, h); y = y + lfilter([b, g], [1, -a], u.astype(complex))
    return y
ya = run(pp, X[:P], X[P])
yr = run([p, np.conj(p), p2, np.conj(p2)], [R, np.conj(R), R2, np.conj(R2)], 0.0)
print(f"[6] complex-only model on real input: max |Im y| / max|y| = {np.max(abs(ya.imag))/np.max(abs(ya)):.2e}")
print(f"[6] conjugate-pair (real) model:        max |Im y| / max|y| = {np.max(abs(yr.imag))/np.max(abs(yr)):.2e}")
print(f"[6] Re(complex-only) vs true real output err: {np.max(abs(ya.real-yr.real))/np.max(abs(yr)):.2e}")
