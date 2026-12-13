"""T1: per-sample variance of a thermal noise wave in the peak-phasor complex envelope.
Reference: real passband thermal noise wave (one-sided PSD kT, units W/Hz since a(t)^2 is
instantaneous power), downconverted with 2 e^{-j w t} and low-passed to complex bandwidth 1/h.
"""
import numpy as np
rng = np.random.default_rng(1)
k, T = 1.380649e-23, 290.0
kT = k * T

# --- passband reference -------------------------------------------------
fs = 4e9; N = 2**21; fc = 1e9
a_pb = rng.standard_normal(N) * np.sqrt(kT * fs / 2)        # one-sided PSD kT
t = np.arange(N) / fs
bb = 2 * a_pb * np.exp(-2j * np.pi * fc * t)                 # a = Re{ã e^{jwt}}  -> ã = LPF{2 a e^{-jwt}}
h = 1 / 100e6                                                # envelope step -> complex BW 1/h = 100 MHz
X = np.fft.fft(bb); f = np.fft.fftfreq(N, 1 / fs)
X[np.abs(f) > 0.5 / h] = 0                                   # ideal LPF to [-1/2h, 1/2h]
env = np.fft.ifft(X)
var_meas = np.mean(np.abs(env) ** 2)
print(f"T1a passband->envelope: E|a|^2 = {var_meas:.4e},  2kT/h = {2*kT/h:.4e},  ratio = {var_meas/(2*kT/h):.4f}")

# --- envelope-domain generation, filter to B, delivered power -------------
M = 2**20
a = np.sqrt(kT / h) * (rng.standard_normal(M) + 1j * rng.standard_normal(M))   # E|a|^2 = 2kT/h
B = 7e6
A = np.fft.fft(a); fe = np.fft.fftfreq(M, h)
A[np.abs(fe - 3e6) > B / 2] = 0                              # ideal bandpass, offset from carrier
y = np.fft.ifft(A)
P = np.mean(np.abs(y) ** 2) / 2                              # available power = |a|^2/2
print(f"T1b bandpass B={B/1e6} MHz: P = {P:.4e} W,  kTB = {kT*B:.4e} W,  ratio = {P/(kT*B):.4f}")
assert abs(var_meas / (2 * kT / h) - 1) < 0.02 and abs(P / (kT * B) - 1) < 0.02
print("T1 PASS")
