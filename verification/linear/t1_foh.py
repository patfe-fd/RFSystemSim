"""Claim 1: FOH recursion coefficients vs high-accuracy ODE."""
import numpy as np
from scipy.integrate import solve_ivp

def foh(q, R, h):
    E = np.exp(q * h)
    a = E
    b = R * ((E - 1) / (q**2 * h) - 1 / q)
    g = R * (E / q - (E - 1) / (q**2 * h))
    return a, b, g

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    q = -2e8 + 1j * 2 * np.pi * 3e8   # rad/s, fast rotating
    R = 1e8 * (0.7 - 0.3j)
    h = 1e-9
    N = 60
    u = rng.standard_normal(N) + 1j * rng.standard_normal(N)
    t = np.arange(N) * h

    # recursion
    a, b, g = foh(q, R, h)
    x = np.zeros(N, complex)
    for n in range(1, N):
        x[n] = a * x[n-1] + b * u[n] + g * u[n-1]

    # reference: piecewise-linear u, solve real-valued ODE
    def uu(tt):
        return np.interp(tt, t, u.real) + 1j * np.interp(tt, t, u.imag)
    def f(tt, y):
        z = y[0] + 1j * y[1]
        d = q * z + R * uu(tt)
        return [d.real, d.imag]
    xr = np.zeros(N, complex)
    y = [0.0, 0.0]
    for n in range(1, N):  # integrate segment by segment (kinks at samples)
        s = solve_ivp(f, (t[n-1], t[n]), y, rtol=1e-11, atol=1e-14, method='DOP853')
        y = s.y[:, -1]; xr[n] = y[0] + 1j * y[1]
    err = np.max(abs(x - xr)) / np.max(abs(xr))
    print(f"[1a] FOH vs ODE rel max err: {err:.2e}")

    # feedthrough/history split: y[n] = D u[n] + x[n] = (D+b) u[n] + (a x[n-1] + g u[n-1])
    D = 0.1
    Deff = D + b
    y_split = np.array([Deff * u[n] + (a * x[n-1] + g * u[n-1]) for n in range(1, N)])
    y_dir = D * u[1:] + x[1:]
    print(f"[1b] split identity err: {np.max(abs(y_split - y_dir)):.2e}")

    # unconditional stability: |alpha|<1 for any h, bounded response with huge h
    for hh in [1e-12, 1e-9, 1e-6, 1e-3]:
        a2, b2, g2 = foh(q, R, hh)
        xx = 0
        for n in range(2000):
            xx = a2 * xx + b2 * 1 + g2 * 1
        print(f"[1c] h={hh:.0e} |alpha|={abs(a2):.3e} x_ss={xx:.4e} exact DC={-R/q:.4e}")

    # small-|q h| cancellation check
    for qh in [1e-3, 1e-5, 1e-7]:
        hh = qh / abs(q)
        a2, b2, g2 = foh(q, R, hh)
        # series reference: beta ≈ R h (1/2 + qh/6), gamma ≈ R h(1/2 + qh/3)
        bs = R * hh * (0.5 + q*hh/6 + (q*hh)**2/24); gs = R * hh * (0.5 + q*hh/3 + (q*hh)**2/8)
        print(f"[1d] |qh|={qh:.0e} rel err beta {abs(b2-bs)/abs(bs):.1e} gamma {abs(g2-gs)/abs(gs):.1e}")
