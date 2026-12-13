"""Claim 3: chirp-frame time-varying pole recursion vs passband time-domain reference."""
import numpy as np
from scipy.signal import lfilter, hilbert
from t1_foh import foh

f0, B, T = 10e9, 1e9, 1e-6
S = B / T
phi = lambda t: 2*np.pi*(f0*t + 0.5*S*t**2)
fc = lambda t: f0 + S*t
bw = 50e6
p = -2*np.pi*bw + 1j*2*np.pi*10.5e9
R = 2*np.pi*bw            # peak |H| = 1

# ---- reference A: complex passband, single pole, fine h (isolates discretization error)
hp = 0.1e-12
tp = np.arange(int(round(T/hp)) + 1) * hp
a, b, g = foh(p, R, hp)
uA = np.exp(1j*phi(tp))
xA = lfilter([b, g], [1, -a], uA)
envA = xA * np.exp(-1j*phi(tp))
# ---- reference B: REAL passband system (pole pair p, p*), real input cos(phi), Hilbert demod
uB = np.cos(phi(tp))
xB = lfilter([b, g], [1, -a], uB)
a2, b2, g2 = foh(np.conj(p), np.conj(R), hp)
yB = (xB + lfilter([b2, g2], [1, -a2], uB)).real
envB = hilbert(yB) * np.exp(-1j*phi(tp))  # analytic demod; envelope of Re{env e^{jphi}}
# self-check: FOH error at passband rate
print(f"[3ref] passband (w h)^2/12 at 11 GHz: {(2*np.pi*11e9*hp)**2/12:.1e}")

def chirp_env(h, mid=True):
    N = int(round(T/h)); t = np.arange(N+1)*h
    u = np.ones(N+1, complex)
    x = np.zeros(N+1, complex)
    for n in range(1, N+1):
        dphi = phi(t[n]) - phi(t[n-1])
        al = np.exp(p*h) * np.exp(-1j*dphi)          # exact homogeneous part
        tq = 0.5*(t[n]+t[n-1]) if mid else t[n-1]
        q = p - 1j*2*np.pi*fc(tq)
        _, be, ga = foh(q, R, h)
        x[n] = al*x[n-1] + be*u[n] + ga*u[n-1]
    return t, x

def compare(t, x, ref):
    r = np.interp(t, tp, ref.real) + 1j*np.interp(t, tp, ref.imag)
    m = (t > 0.05e-6) & (t < 0.95e-6)   # avoid Hilbert edge effects
    return np.max(abs(x[m]-r[m])) / np.max(abs(r[m]))

print(f"[3B-A] analytic-split (image) error real vs complex ref: {compare(tp[::100], envA[::100], envB):.2e}")
prev = None
for h in [2e-9, 1e-9, 0.5e-9, 0.25e-9, 0.125e-9]:
    t, x = chirp_env(h, True)
    _, x0 = chirp_env(h, False)
    eA = compare(t, x, envA); eB = compare(t, x, envB); e0 = compare(t, x0, envA)
    order = '' if prev is None else f" order={np.log2(prev/eA):.2f}"
    print(f"[3] h={h*1e9:.3f} ns  mid-q err vs A {eA:.2e} vs B {eB:.2e} | start-q err {e0:.2e}{order}")
    prev = eA
