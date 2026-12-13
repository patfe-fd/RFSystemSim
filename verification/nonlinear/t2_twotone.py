"""Test 2/3: two-tone IM3/IM5 in zone 1 (envelope over time) vs analytic and passband; describing function."""
import numpy as np
from t1_minihb import minihb

a = [0.0, 10.0, 0.0, -2.0, 0.0, 0.5]
F = lambda u: sum(c*u**i for i, c in enumerate(a))
A, D, fc, T = 0.3, 5e6, 1e9, 1e-6

# envelope simulation: h = 1/(16*... ) sample 64 points per beat period of 1/D
Ns = 1000; t = np.arange(Ns)*T/Ns
u1 = A*(np.exp(2j*np.pi*D*t) + np.exp(-2j*np.pi*D*t))
w1 = np.array([minihb(F, np.array([0, x, 0, 0]), 32)[1] for x in u1])
W = np.fft.fft(w1)/Ns
binf = lambda f: int(round(f*T)) % Ns
env = {m: W[binf(m*D)] for m in (1, 3, 5)}

# analytic (each tone amplitude A)
an = {1: a[1]*A + 9/4*a[3]*A**3 + 25/4*a[5]*A**5,
      3: 3/4*a[3]*A**3 + 25/8*a[5]*A**5,
      5: 5/8*a[5]*A**5}

# passband reference
fs = 32e9; Np = int(round(fs*T)); tp = np.arange(Np)/fs
up = A*np.cos(2*np.pi*(fc+D)*tp) + A*np.cos(2*np.pi*(fc-D)*tp)
WP = np.fft.fft(F(up))/Np*2
pb = {m: WP[int(round((fc+m*D)*T))] for m in (1, 3, 5)}
for m in (1, 3, 5):
    print(f"m={m}: env={env[m].real:+.6e}  analytic={an[m]:+.6e}  passband={pb[m].real:+.6e}  "
          f"|env-pb|={abs(env[m]-pb[m]):.1e}")
# lower side identical by symmetry
print("lower IM3 env", W[binf(-3*D)].real)

# --- Test 3: describing function (K=1 shortcut) == zone-1 mini-HB for memoryless F
def df(F, u1, N=256):
    r = abs(u1)
    if r == 0: return 0j
    g = minihb(F, np.array([0, r]), N)[1]          # complex gain at real amplitude
    return g*u1/r
rng = np.random.default_rng(3)
errs = []
for Ff in (F, np.tanh, lambda u: u/(1+np.abs(u)**4)**0.25):
    for _ in range(20):
        x = rng.normal()+1j*rng.normal()
        errs.append(abs(df(Ff, x) - minihb(Ff, np.array([0, x, 0, 0]), 256)[1]))
print("describing-function max err", max(errs))
# AM-PM: memoryless real F gives zero AM-PM in zone 1 when only zone 1 is driven
print("AM-PM phase of G(r) for tanh:", np.angle(minihb(np.tanh, np.array([0, 2.0]), 256)[1]))
