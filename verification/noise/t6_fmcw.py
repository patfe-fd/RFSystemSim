"""T6: FMCW beat sign/phase in the chirp frame, delay formula of Sec. 3.3 vs passband, and range-FFT SNR.
"""
import numpy as np
rng = np.random.default_rng(6)
# scaled-down chirp so passband is cheap
f0, B, Tc = 200e6, 100e6, 10e-6; S = B / Tc
fs = 4e9; N = int(Tc * fs); t = np.arange(N) / fs
tau = 213.7e-9
phi = lambda tt: 2 * np.pi * (f0 * tt + 0.5 * S * tt ** 2)
rx_pb = np.cos(phi(t - tau)) * (t >= tau)                         # real passband echo, unit amplitude
# envelope of the passband echo in the chirp frame: LPF{2 x e^{-j phi(t)}}
X = np.fft.fft(2 * rx_pb * np.exp(-1j * phi(t))); f = np.fft.fftfreq(N, 1 / fs)
X[np.abs(f) > 60e6] = 0
env_pb = np.fft.ifft(X)
env_formula = np.exp(-2j * np.pi * (f0 + S * t) * tau) * np.exp(1j * np.pi * S * tau ** 2)  # Sec. 3.3
sl = slice(int(1e-6 * fs), int(9e-6 * fs))
err = np.max(abs(env_pb[sl] - env_formula[sl]))
print(f"T6a delay formula vs passband envelope: max |err| = {err:.2e}")
assert err < 1e-2

# mixer y = g/2 a_RF conj(a_LO), LO envelope = 1 (same frame) -> complex beat
g = 1.0
beat = g / 2 * env_formula * np.conj(1.0)
inst_f = np.diff(np.unwrap(np.angle(beat[sl]))) * fs / (2 * np.pi)
ph0 = np.angle(beat[0])
print(f"T6b complex beat freq = {inst_f.mean()/1e6:.4f} MHz  (S*tau = {S*tau/1e6:.4f} MHz) -> sign NEGATIVE")
print(f"    phase at t=0 = {ph0:.5f} rad; -(2pi f0 tau - pi S tau^2) wrapped = "
      f"{np.angle(np.exp(-1j*(2*np.pi*f0*tau-np.pi*S*tau**2))):.5f}")
assert abs(inst_f.mean() + S * tau) < 1e3
# real mixer vs passband product LPF
prod = rx_pb * np.cos(phi(t))
P = np.fft.fft(prod); P[np.abs(f) > 60e6] = 0; if_pb = np.fft.ifft(P).real
err2 = np.max(abs(if_pb[sl] - np.real(beat[sl])))
print(f"T6c real IF: passband LPF{{rx*lo}} vs Re{{g/2 a conj(l)}}: max err = {err2:.2e}  "
      f"(= 0.5 cos(2pi S tau t + 2pi f0 tau - pi S tau^2))")
assert err2 < 5e-3

# T6d range-FFT SNR (complex IQ, rectangular window): SNR = Pr * Tc / (k T0 F)
k, T0, F = 1.380649e-23, 290.0, 10 ** 1.2
h = 1 / 20e6; Nn = int(Tc / h) * 4; Tc2 = Nn * h
Pr = 1e-14                                             # received power (W) = |A|^2/2
A = np.sqrt(2 * Pr); fb = 3.3e6 + 0.5 / Tc2 * 0     # on-bin tone
fb = round(fb * Tc2) / Tc2
tn = np.arange(Nn) * h
runs, snrs = 200, []
sig_bin = None
noise = []
for r in range(runs):
    n = np.sqrt(k * T0 * F / h) * (rng.standard_normal(Nn) + 1j * rng.standard_normal(Nn))   # E|n|^2 = 2kT0F/h
    Y = np.fft.fft(A * np.exp(2j * np.pi * fb * tn) + n)
    kb = int(round(fb * Tc2))
    noise.append(np.mean(abs(np.delete(Y, kb)) ** 2))
    sig_bin = abs(np.fft.fft(A * np.exp(2j * np.pi * fb * tn))[kb]) ** 2
snr = sig_bin / np.mean(noise)
pred = Pr * Tc2 / (k * T0 * F)
print(f"T6d complex IQ range-FFT SNR: sim {10*np.log10(snr):.2f} dB, Pr*T/(kT0F) = {10*np.log10(pred):.2f} dB")
assert abs(10 * np.log10(snr / pred)) < 0.2
# real IF (I only): signal bin |A/2|^2 N^2, noise var halves -> SNR 3 dB lower
snr_r = (abs(A / 2) ** 2 * Nn ** 2) / (Nn * k * T0 * F / h)
print(f"T6d real-IF (I only) SNR = {10*np.log10(snr_r):.2f} dB  (= complex - 3.01 dB)")
print("T6 PASS")
