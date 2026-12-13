"""T2: Bosma noise waves C = kT (I - S S^H) (rms, per Hz) -> peak/per-sample: C_s = (2/h) kT (I - S S^H).
Checks: thermal equilibrium with matched and mismatched terminations, and Friis for a pad + 2 amplifiers.
"""
import numpy as np
rng = np.random.default_rng(2)
k = 1.380649e-23; T0 = 290.0; h = 1e-8; M = 400_000

def cgauss(C, n):
    """correlated complex Gaussian samples, E[x x^H] = C, C PSD (possibly singular)."""
    w, V = np.linalg.eigh((C + C.conj().T) / 2)
    L = V * np.sqrt(np.clip(w, 0, None))
    z = (rng.standard_normal((C.shape[0], n)) + 1j * rng.standard_normal((C.shape[0], n))) / np.sqrt(2)
    return L @ z

def thermal(T, n, gamma=0.0):           # wave emitted by a load at T with reflection gamma
    return cgauss(np.array([[2 * k * T / h * (1 - abs(gamma) ** 2)]]), n)[0]

def bosma(S, T):
    return 2 * k * T / h * (np.eye(len(S)) - S @ S.conj().T)

# 6 dB matched pad
L = 10 ** (-6 / 20)
pad = np.array([[0, L], [L, 0]], complex)
# lossy mismatched 2-port (passive, reciprocal)
lossy = np.array([[0.3 + 0.2j, 0.6 - 0.3j], [0.6 - 0.3j, -0.25 + 0.1j]])
assert np.linalg.svd(lossy, compute_uv=False).max() < 1
for name, S in [("6dB pad", pad), ("lossy mismatched", lossy)]:
    for gL in [(0, 0), (0.5j, -0.4 + 0.3j)]:
        bn = cgauss(bosma(S, T0), M)
        GL = np.diag(gL)
        c = np.vstack([thermal(T0, M, gL[0]), thermal(T0, M, gL[1])])
        # a = GL b + c ; b = S a + bn  ->  (I - GL S) a = GL bn + c
        a = np.linalg.solve(np.eye(2) - GL @ S, GL @ bn + c)
        b = S @ a + bn
        net = (np.mean(np.abs(a) ** 2, 1) - np.mean(np.abs(b) ** 2, 1)) / 2   # net power into network per port
        ref = k * T0 / h
        print(f"T2 {name:17s} loads Γ={gL}: net port power/(kT/h) = {np.round(net/ref,4)},  "
              f"|b|^2/2 /(kT/h) = {np.round(np.mean(np.abs(b)**2,1)/2/ref,4)}")
        assert np.all(np.abs(net / ref) < 0.01)

# Friis: pad(T0) -> amp1 (G1,F1) -> amp2 (G2,F2), matched, amps as noiseless gain + input noise wave 2k T0 (F-1)/h
G1, F1, G2, F2 = 10 ** 1.5, 10 ** 0.15, 10 ** 2.0, 10 ** 0.5
src = thermal(T0, M)
bn = cgauss(bosma(pad, T0), M)
x = pad[1, 0] * src + bn[1]                                   # pad output wave
x = np.sqrt(G1) * (x + thermal(T0 * (F1 - 1), M))
x = np.sqrt(G2) * (x + thermal(T0 * (F2 - 1), M))
Fpad = 1 / L ** 2
F_friis = Fpad + (F1 - 1) / L ** 2 + (F2 - 1) / (L ** 2 * G1)
F_sim = np.mean(np.abs(x) ** 2) / 2 / (k * T0 / h) / (L ** 2 * G1 * G2)
print(f"T2 Friis: NF_sim = {10*np.log10(F_sim):.3f} dB, NF_Friis = {10*np.log10(F_friis):.3f} dB")
assert abs(F_sim / F_friis - 1) < 0.01
print("T2 PASS")
