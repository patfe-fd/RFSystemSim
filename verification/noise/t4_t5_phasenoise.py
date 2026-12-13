"""T4: phase noise synthesis from L(f); PSD of exp(j phi) vs L(f).  (L = S_phi/2, S_phi one-sided)
T5: FMCW range correlation: beat phase = phi(t - tau) - phi(t), PSD = S_phi(f) * 4 sin^2(pi f tau).
"""
import numpy as np
from scipy.signal import welch
rng = np.random.default_rng(4)

def L_dBc(f):    # -90 dBc/Hz @100 kHz, 1/f^2, floor -150 dBc/Hz
    return 10 * np.log10(10 ** (-9.0) * (1e5 / np.maximum(f, 1.0)) ** 2 + 10 ** (-15.0))

def synth_phi(N, fs):
    """real phi with one-sided PSD S_phi = 2 L(f), FFT shaping (exact PSD, periodic record)."""
    f = np.fft.rfftfreq(N, 1 / fs)
    S1 = 2 * 10 ** (L_dBc(f) / 10); S1[0] = 0
    W = np.fft.rfft(rng.standard_normal(N))
    return np.fft.irfft(W * np.sqrt(S1 * fs / 2), N)        # two-sided S1/2 -> one-sided S1

fs, N = 200e6, 2 ** 22
phi = synth_phi(N, fs)
print(f"T4 rms phase = {np.std(phi):.3f} rad")
fw, P = welch(np.exp(1j * phi), fs, nperseg=2 ** 18, return_onesided=False, detrend=False)
worst = 0
for fo in [1e4, 1e5, 1e6, 1e7, 5e7]:
    i = np.argmin(abs(fw - fo))
    meas = 10 * np.log10(np.mean(P[i - 3:i + 4]) / np.mean(abs(np.exp(1j * phi)) ** 2))
    worst = max(worst, abs(meas - L_dBc(fo)) if fo >= 1e5 else 0)
    print(f"T4 offset {fo:9.0f} Hz: measured {meas:7.2f} dBc/Hz,  spec {L_dBc(fo):7.2f}")
assert worst < 0.5

# white-frequency-noise recursion alternative for the 1/f^2 part: phi[n]=phi[n-1]+sigma*w
h = 1 / fs; sigma = np.sqrt(2 * 1e-9 * (1e5) ** 2 * (2 * np.pi) ** 2 * h / (2 * np.pi) ** 2 * 1)  # see report
# S_phi(f) = sigma^2 h /(2 pi f h)^2 * 2 (one-sided, f<<fs) -> sigma^2 = S_phi(f0) * f0^2 * (2 pi)^2 h / 2
sigma = np.sqrt(2e-9 * (1e5) ** 2 * (2 * np.pi) ** 2 * h / 2)
phi_rw = np.cumsum(sigma * rng.standard_normal(N))
fw2, P2 = welch(np.exp(1j * phi_rw), fs, nperseg=2 ** 18, return_onesided=False, detrend=False)
i = np.argmin(abs(fw2 - 1e6)); m2 = 10 * np.log10(np.mean(P2[i - 3:i + 4]))
print(f"T4 random-walk synth @1MHz: {m2:.2f} dBc/Hz (spec w/o floor {10*np.log10(2e-9*(0.1)**2/2):.2f})")
assert abs(m2 - (-110.0)) < 0.5
print("T4 PASS")

# T5
fsel = [1e5, 4.5e5, 1.5e6, 7.3e6]   # avoid exact sin^2 nulls (f*tau integer)
worst = 0
for d in [1, 200]:                          # 5 ns and 1 us
    tau = d / fs
    dphi = np.roll(phi, d) - phi            # phi(t - tau) - phi(t)
    f5, P5 = welch(dphi, fs, nperseg=2 ** 18)          # one-sided
    for fo in fsel:
        i = np.argmin(abs(f5 - fo))
        meas = 10 * np.log10(np.mean(P5[i - 3:i + 4]))
        pred = 10 * np.log10(2 * 10 ** (L_dBc(fo) / 10) * 4 * np.sin(np.pi * fo * tau) ** 2)
        worst = max(worst, abs(meas - pred))
        print(f"T5 tau={tau*1e9:6.0f} ns f={fo:8.0f}: S_dphi meas {meas:7.2f}, pred {pred:7.2f} dB rad^2/Hz "
              f"(suppression vs 2S_phi: {pred-10*np.log10(2*2*10**(L_dBc(fo)/10)):6.1f} dB)")
assert worst < 1.0   # Welch scatter with 7-bin average
print("T5 PASS")
