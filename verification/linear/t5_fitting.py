"""Claim 5: band-limited complex-pole fitting (complex VF vs scipy AAA), delay extraction, passivity."""
import numpy as np, skrf as rf, warnings
from scipy.interpolate import AAA
warnings.filterwarnings("ignore")

# ---------------- reference 2-port: 3rd-order lumped bandpass @77 GHz (Z0=30, renorm to 50) + lossy line
fband = rf.Frequency(72, 82, 401, 'GHz')
f = fband.f; w0 = 2*np.pi*77e9; D = 5/77; Z = 30.0
m = rf.media.DefinedGammaZ0(fband, z0=Z)
g = [1.0, 2.0, 1.0]
ser = lambda gk: m.inductor(gk*Z/(w0*D)) ** m.capacitor(D/(w0*gk*Z))
shu = lambda gk: m.shunt_inductor(D*Z/(w0*gk)) ** m.shunt_capacitor(gk/(w0*D*Z))
bp = ser(g[0]) ** shu(g[1]) ** ser(g[2])
bp.renormalize(50)
mm = rf.media.DefinedGammaZ0(fband, z0=50, gamma=(0.02 + 1j)*2*np.pi*fband.f/3e8)  # lossy line
L_line = 0.3
line = mm.line(L_line, 'm')          # ~1 ns: ~10 phase cycles over band
net = bp ** line
Sd = net.s                            # (F, 2, 2)
s = 1j*2*np.pi*f
print(f"[5] data passivity max sigma: {np.max(np.linalg.svd(Sd, compute_uv=False)):.4f}")

# ---------------- complex vector fitting (common poles, no conjugate constraint)
def cvf(s, H, P, n_iter=20, scale=1e10):
    """H: (F, M) responses. Returns poles p (P,), residues R (P, M), D (M,). Model: D + sum R/(s-p)."""
    sn = s/scale; F, M = H.shape
    im = np.linspace(sn.imag.min(), sn.imag.max(), P)
    p = -0.01*(im.max()-im.min()) + 1j*im   # complex starting poles spread over band
    for _ in range(n_iter):
        Phi = 1/(sn[:, None] - p[None, :])               # (F, P)
        # unknowns per response: [R_m (P), D_m (1)], shared sigma residues c (P)
        A = np.zeros((F*M, M*(P+1) + P), complex); b = H.T.reshape(-1)
        for k in range(M):
            r = slice(k*F, (k+1)*F)
            A[r, k*(P+1):k*(P+1)+P] = Phi; A[r, k*(P+1)+P] = 1
            A[r, M*(P+1):] = -H[:, k:k+1]*Phi
        x = np.linalg.lstsq(np.vstack([A.real, A.imag]) if False else A, b, rcond=None)[0]
        c = x[M*(P+1):]
        p = np.linalg.eigvals(np.diag(p) - np.outer(np.ones(P), c))
        p = np.where(p.real > 0, -p.real + 1j*p.imag, p)  # stabilise
    Phi = 1/(sn[:, None] - p[None, :])
    A = np.hstack([Phi, np.ones((F, 1))])
    X = np.linalg.lstsq(A, H, rcond=None)[0]
    return p*scale, X[:P]*scale, X[P]

def evalm(s, p, R, Dc):
    return Dc[None, :] + (1/(s[:, None]-p[None, :])) @ R

def rel_err(H, Hf): return np.max(abs(H-Hf))/np.max(abs(H))

def passivity(p, R, Dc, fmin, fmax):
    ff = np.linspace(fmin, fmax, 4001); Hs = evalm(1j*2*np.pi*ff, p, R, Dc).reshape(-1, 2, 2)
    return np.max(np.linalg.svd(Hs, compute_uv=False))

H = Sd.reshape(len(f), 4)
# delay extraction: tau0 from S21 phase slope of the line part (here estimate from group delay at band centre)
gd = -np.gradient(np.unwrap(np.angle(Sd[:, 1, 0])), 2*np.pi*f)
tau_gdmin = np.min(gd)
tau0 = L_line/3e8   # physical (known) line delay; min-group-delay estimate over-extracts
print(f'[5] min group delay {tau_gdmin*1e12:.0f} ps vs physical {tau0*1e12:.0f} ps')
Hx = H.copy(); Hx[:, [1, 2]] *= np.exp(+1j*2*np.pi*f*tau0)[:, None]   # S21/S12 carry the line delay
Hx[:, 3] *= np.exp(+1j*2*np.pi*f*2*tau0)[:, None][:, 0]               # S22 sees round trip (approx.)


for P in [4, 6, 8, 12, 20, 30]:
    e_raw = rel_err(H, evalm(s, *cvf(s, H, P)))
    pr = cvf(s, Hx, P)
    e_ext = rel_err(Hx, evalm(s, *pr))
    print(f"[5] cVF P={P:2d}: err raw {e_raw:.1e} | with delay extraction {e_ext:.1e} "
          f"| max sigma(fit,71-83GHz) {passivity(*pr, 71e9, 83e9):.4f}")

# ---------------- AAA (scipy) per element on the delay-extracted data
z = s/1e10
for k, name in enumerate(['S11', 'S21', 'S12', 'S22']):
    a = AAA(z, Hx[:, k], rtol=1e-9)
    pol, res = a.poles(), a.residues()
    zinf = 1e3*(1+1j)                                   # constant term = r(inf) for type (m-1,m-1)
    Dk = a(zinf) - np.sum(res/(zinf-pol))
    Hrec = Dk + np.sum(res[None, :]/(z[:, None]-pol[None, :]), 1)
    print(f"[5] AAA {name}: {len(pol)} poles, {np.sum(pol.real > 0)} unstable, "
          f"poles inside band hull {np.sum((pol.imag > z.imag.min()) & (pol.imag < z.imag.max()) & (abs(pol.real) < 0.05))}, "
          f"pole-res recon err {rel_err(Hx[:, k], Hrec):.1e}")
# AAA poles -> common pole set -> LS residues (hybrid)
a = AAA(z, Hx[:, 1], rtol=1e-6); pol = a.poles()
pol = np.where(pol.real > 0, -pol.real+1j*pol.imag, pol)*1e10
Phi = np.hstack([1/(s[:, None]-pol[None, :]), np.ones((len(s), 1))])
X = np.linalg.lstsq(Phi, Hx, rcond=None)[0]
print(f"[5] hybrid AAA-poles(S21,{len(pol)})+LS residues all 4 elems: err {rel_err(Hx, Phi@X):.1e}")

# automatic tau0: 1-D search minimizing low-order cVF residual (S21 only)
from scipy.optimize import minimize_scalar
def cost(t0):
    h21 = (Sd[:, 1, 0]*np.exp(1j*2*np.pi*f*t0))[:, None]
    return rel_err(h21, evalm(s, *cvf(s, h21, 4, n_iter=8)))
opt = minimize_scalar(cost, bounds=(0.5e-9, 1.1e-9), method='bounded', options={'xatol': 1e-13})
print(f"[5] auto tau0 search (P=4 cVF on S21): {opt.x*1e12:.2f} ps, residual {opt.fun:.1e}")
