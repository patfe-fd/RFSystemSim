"""Claim 2: fixed-carrier baseband equivalent, CW steps -> S(k fc + df)."""
import numpy as np
from t1_foh import foh

fc = 77e9; k = 1
# 2-pole complex rational bandpass around 77 GHz (positive-frequency model)
p = np.array([-2*np.pi*0.4e9 + 1j*2*np.pi*76.6e9, -2*np.pi*0.4e9 + 1j*2*np.pi*77.4e9])
Rr = np.array([2*np.pi*0.4e9*(1+0.2j), 2*np.pi*0.4e9*(1-0.2j)])
D = 0.0
S = lambda f: D + np.sum(Rr / (1j*2*np.pi*f - p))

h = 50e-12  # 20 GS/s envelope rate
for df in [-1.5e9, -0.4e9, 0.0, 0.3e9, 1.0e9, 3.0e9]:
    N = 4000
    t = np.arange(N) * h
    u = np.exp(1j*2*np.pi*df*t)  # CW at fc+df, step on at t=0
    qs = p - 1j*2*np.pi*k*fc
    x = np.zeros(2, complex); y = np.zeros(N, complex)
    co = [foh(qi, Ri, h) for qi, Ri in zip(qs, Rr)]
    for n in range(1, N):
        for i,(a,b,g) in enumerate(co):
            x[i] = a*x[i] + b*u[n] + g*u[n-1]
        y[n] = D*u[n] + x.sum()
    H_sim = y[-1] / u[-1]
    H_ref = S(k*fc + df)
    # FOH error on a rotating input: expected ~ (2π df h)^2/12-ish
    print(f"df={df/1e9:+.2f} GHz |S|={abs(H_ref):.4f} rel err={abs(H_sim-H_ref)/abs(H_ref):.2e}  "
          f"(2π df h)^2/12={(2*np.pi*df*h)**2/12:.1e}")
