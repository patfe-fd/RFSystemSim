"""T3: active-block noise.
(a) matched: input-referred wave with E|c|^2 = 2 k T0 (F-1)/h  -> output density kT0 G F.
(b) Fmin, Gamma_opt, Rn -> chain (ABCD) sources v_n, i_n -> input noise-wave pair (c_a, c_b), check F(Gamma_s).
Convention: [V;I]_ext = ABCD [V2;-I2] + [v_n; i_n]  => noiseless core sees a' = a - c_a, b = b' + c_b with
  c_a = (v_n + Z0 i_n)/(2 sqrt Z0),  c_b = (v_n - Z0 i_n)/(2 sqrt Z0)   (sign fixed below by the check).
"""
import numpy as np
rng = np.random.default_rng(3)
k = 1.380649e-23; T0 = 290.0; h = 1e-8; M = 400_000; Z0 = 50.0

def cg(C, n):
    w, V = np.linalg.eigh((C + C.conj().T) / 2)
    z = (rng.standard_normal((len(C), n)) + 1j * rng.standard_normal((len(C), n))) / np.sqrt(2)
    return (V * np.sqrt(np.clip(w, 0, None))) @ z

# (a)
G, F = 10 ** 2.0, 10 ** 0.3
s = cg(np.array([[2 * k * T0 / h]]), M)[0]
c = cg(np.array([[2 * k * T0 * (F - 1) / h]]), M)[0]
out = np.sqrt(G) * (s + c)
dens = np.mean(abs(out) ** 2) / 2 * h
print(f"T3a out density / (kT0 G F) = {dens/(k*T0*G*F):.4f}")
assert abs(dens / (k * T0 * G * F) - 1) < 0.01

# (b)
NFmin, Rn, Gopt = 1.0, 8.0, 0.45 * np.exp(1j * np.deg2rad(60))
Fmin = 10 ** (NFmin / 10)
Yopt = (1 - Gopt) / (1 + Gopt) / Z0
Gc = (Fmin - 1) / (2 * Rn) - Yopt.real
Yc = Gc - 1j * Yopt.imag
Gu = Rn * (Yopt.real ** 2 - Gc ** 2)
# rms per Hz: <|v|^2> = 4kT0 Rn, i = Yc v + i_u, <|i_u|^2> = 4 kT0 Gu ; peak/per-sample: x 2/h
Cvi = 4 * k * T0 * np.array([[Rn, Rn * np.conj(Yc)], [Yc * Rn, abs(Yc) ** 2 * Rn + Gu]]) * 2 / h
Tw = np.array([[1, Z0], [1, -Z0]]) / (2 * np.sqrt(Z0))
Cw = Tw @ Cvi @ Tw.conj().T        # [[<|c_a|^2>, <c_a c_b*>], [., <|c_b|^2>]]
S11 = 0.2 - 0.3j                     # unilateral core (S12=0): result independent of S11
vi = cg(Cvi, M); ca, cb = Tw @ vi
worst = 0
for Gs in [0, Gopt, 0.5, -0.3 + 0.6j, 0.7j]:
    a_s = cg(np.array([[2 * k * T0 / h * (1 - abs(Gs) ** 2)]]), M)[0]
    # a = Gs b + a_s ; b = S11 a' + c_b ; a' = a - c_a  ->  a' (1 - Gs S11) = a_s + Gs c_b - c_a
    for sgn in (+1,):
        ap = (a_s + Gs * cb - ca) / (1 - Gs * S11)
        F_sim = np.mean(abs(ap) ** 2) / np.mean(abs(a_s / (1 - Gs * S11)) ** 2)
    F_cls = Fmin + 4 * Rn / Z0 * abs(Gs - Gopt) ** 2 / ((1 - abs(Gs) ** 2) * abs(1 + Gopt) ** 2)
    # closed form from the wave correlations
    F_cf = 1 + (Cw[0, 0] + abs(Gs) ** 2 * Cw[1, 1] - 2 * np.real(np.conj(Gs) * Cw[0, 1])) / (2 * k * T0 / h * (1 - abs(Gs) ** 2))
    worst = max(worst, abs(F_sim / F_cls - 1), abs(F_cf.real / F_cls - 1))
    print(f"T3b Γs={Gs!s:22}: NF_sim={10*np.log10(F_sim):.3f}  NF_closed={10*np.log10(F_cf.real):.3f}  NF_classic={10*np.log10(F_cls):.3f} dB")
assert worst < 0.01
print("T3b wave correlation (x h/(2kT0)), i.e. T_x/T0:  |c_a|^2 =", np.round(Cw[0,0]*h/(2*k*T0),4),
      " |c_b|^2 =", np.round(Cw[1,1]*h/(2*k*T0),4), " c_a c_b* =", np.round(Cw[0,1]*h/(2*k*T0),4))
print("T3 PASS")
