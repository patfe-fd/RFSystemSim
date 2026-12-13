"""Claim 4: chirp-frame delay formula + cubic Lagrange fractional delay; beat at S*tau."""
import numpy as np
from scipy.signal import hilbert

f0, B, T = 10e9, 1e9, 1e-6
S = B/T
phi = lambda t: 2*np.pi*(f0*t + 0.5*S*t**2)
xenv = lambda t: np.exp(1j*2*np.pi*3e6*t) * (1 + 0.3*np.cos(2*np.pi*5e6*t))  # smooth TX envelope
tau = 37.3e-9   # ~5.6 m target

# independent reference: delay the REAL passband signal, demodulate via Hilbert
hp = 0.1e-12
tp = np.arange(int(T/hp)+1)*hp
ypass = np.real(xenv(tp - tau) * np.exp(1j*phi(tp - tau)))
yref = hilbert(ypass) * np.exp(-1j*phi(tp))

# envelope implementation: ring buffer of x̃ samples at h, cubic Lagrange, carrier rotation
def lagrange3(buf, n_int, mu):
    # 4-tap cubic Lagrange around x[n-m-1..n-m+2], fractional position mu in [0,1)
    xm1, x0, x1, x2 = buf[n_int-1], buf[n_int], buf[n_int+1], buf[n_int+2]
    c0 = -mu*(mu-1)*(mu-2)/6; c1 = (mu+1)*(mu-1)*(mu-2)/2
    c2 = -(mu+1)*mu*(mu-2)/2; c3 = (mu+1)*mu*(mu-1)/6
    return c0*xm1 + c1*x0 + c2*x1 + c3*x2

for h in [4e-9, 2e-9, 1e-9]:
    N = int(T/h); t = np.arange(N+1)*h
    xs = xenv(t)
    m = int(np.floor(tau/h)); mu = tau/h - m
    y = np.full(N+1, np.nan, complex)
    for n in range(m+2, N-1):
        # x̃(t_n - tau) = x̃((n-m-mu)h): between samples n-m-1 and n-m, frac (1-mu) from n-m-1
        xd = lagrange3(xs, n-m-1, 1-mu)
        y[n] = xd * np.exp(-1j*2*np.pi*(f0 + S*t[n])*tau) * np.exp(1j*np.pi*S*tau**2)
    ok = ~np.isnan(y) & (t > 0.1e-6) & (t < 0.9e-6)
    r = np.interp(t[ok], tp, yref.real) + 1j*np.interp(t[ok], tp, yref.imag)
    e_tot = np.max(abs(y[ok]-r)) / np.max(abs(r))
    # formula alone (exact x̃(t-tau)):
    yf = xenv(t[ok]-tau)*np.exp(-1j*2*np.pi*(f0+S*t[ok])*tau)*np.exp(1j*np.pi*S*tau**2)
    print(f"[4] h={h*1e9:.0f} ns: formula-only err {np.max(abs(yf-r))/np.max(abs(r)):.2e}, "
          f"with cubic Lagrange err {e_tot:.2e}")

# beat frequency: IF = ỹ * conj(x̃_LO) with constant TX envelope
h = 1e-9; t = np.arange(int(T/h))*h
ybeat = np.exp(-1j*2*np.pi*(f0+S*t)*tau)*np.exp(1j*np.pi*S*tau**2)
F = np.fft.fft(ybeat*np.hanning(len(t)), 1 << 18); fr = np.fft.fftfreq(1 << 18, h)
fpk = fr[np.argmax(abs(F))]
print(f"[4] beat peak {fpk/1e6:.3f} MHz, S*tau = {S*tau/1e6:.3f} MHz (sign: complex beat is at -S*tau)")
