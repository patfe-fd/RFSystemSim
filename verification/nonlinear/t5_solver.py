"""Test 5/6: wave interconnection + per-step Newton (Schur on nonlinear port), non-holomorphic Jacobian."""
import numpy as np
from scipy.optimize import fsolve

# ---- blocks (zone 1 only, peak phasors) -------------------------------------
Gs = 0.2*np.exp(0.5j)                        # source internal reflection
S11, S12, S21, S22 = 0.3*np.exp(-1j), 0.08*np.exp(2j), 10*np.exp(0.3j), 0.4*np.exp(0.8j)
a3 = -2.0                                   # F(u) = a1 u + a3 u^3 (a1 inside S21)
c3 = 0.75*a3*S21/10                         # zone-1 cubic term of describing function, scaled with S21 phase
fnl  = lambda x: c3*abs(x)**2*x             # nonlinear remainder at amp output, driven by a1
A_w  = lambda x: c3*2*abs(x)**2             # Wirtinger d f / d x
B_w  = lambda x: c3*x**2                    # Wirtinger d f / d x*
# load: one-pole reflection in envelope domain, FOH exact recursion (concept 4.4)
DL, RL, qL, h = 0.1, 2e8*np.exp(0.4j), -3e8 - 2j*np.pi*50e6, 1e-9
al = np.exp(qL*h)
be = RL*((al-1)/(qL**2*h) - 1/qL)
ga = RL*(al/qL - (al-1)/(qL**2*h))
GL_dc = DL - RL/qL                          # steady-state reflection (envelope DC)

# ports: 0 src, 1 amp-in, 2 amp-out, 3 load ; Gamma connects 0<->1, 2<->3
P = np.zeros((4, 4)); P[0, 1] = P[1, 0] = P[2, 3] = P[3, 2] = 1
D = np.zeros((4, 4), complex)
D[0, 0] = Gs; D[1, 1] = S11; D[1, 2] = S12; D[2, 1] = S21; D[2, 2] = S22; D[3, 3] = DL + be
M = np.eye(4) - P @ D
Minv = np.linalg.inv(M)                      # factorize once (fixed frame, constant h)
NLin, NLout = 1, 2                           # f at port 2 depends on a at port 1

def realJ(A, B):
    """2x2 real Jacobian of f(x) with df = A dx + B dx*  (cols: d/dRe, d/dIm)."""
    c1, c2 = A + B, 1j*(A - B)
    return np.array([[c1.real, c2.real], [c1.imag, c2.imag]])

def step(hvec, s, x0, holomorphic=False, tol=1e-12, maxit=50):
    c = Minv @ (P @ hvec + s)
    G = (Minv @ P)[:, NLout]                 # response of all a to unit f at NLout
    x = x0
    for it in range(1, maxit+1):
        r = x - c[NLin] - G[NLin]*fnl(x)
        if abs(r) < tol: break
        if holomorphic:                      # wrong: ignores d/dx*
            x = x - r/(1 - G[NLin]*A_w(x))
        else:
            J = np.eye(2) - realJ(G[NLin]*A_w(x), G[NLin]*B_w(x))
            dx = np.linalg.solve(J, [r.real, r.imag]); x = x - (dx[0] + 1j*dx[1])
    a = c + G*fnl(x)
    return a, it-1

# --- (a) small-signal check vs closed-form mismatch cascade (static load = GL_dc)
bs = 1e-6
hs = np.zeros(4, complex); hs[3] = (al*0 + ga*0)    # no history yet
# steady state: run recursion until settled
x3 = 0; a_prev = np.zeros(4, complex); x = 0j
for n in range(2000):
    hvec = np.zeros(4, complex); hvec[3] = al*x3 + ga*a_prev[3]
    s = np.zeros(4, complex); s[1] = bs        # source wave injected toward amp input...
    # source modelled as block 0 with D=Gs; its emitted wave enters via s at port 1 (a1 = b0 + bs)
    a, it = step(hvec, s, x)
    x3 = al*x3 + be*a[3] + ga*a_prev[3]; a_prev = a; x = a[NLin]
GL = GL_dc
Gin = S11 + S12*S21*GL/(1 - S22*GL)
a1_cf = bs/(1 - Gs*Gin)
b2_cf = S21*a1_cf/(1 - S22*GL)
print("small-signal a1 rel.err:", abs(a[1]-a1_cf)/abs(a1_cf), " b2(=a_load) rel.err:", abs(a[3]-b2_cf)/abs(b2_cf))

# --- (b) large signal, time-varying drive: Newton (warm start) vs fsolve on full system
def full_residual(z, hvec, s):
    a = z[:4] + 1j*z[4:]
    b = D @ a + hvec; b[NLout] += fnl(a[NLin])
    r = a - P @ b - s
    return np.r_[r.real, r.imag]

x3 = 0; a_prev = np.zeros(4, complex); x = 0j
its, errs, its_h = [], [], []
for n in range(400):
    bsn = 1.0*np.sin(np.pi*n/400)**2*np.exp(2j*np.pi*5e6*n*h)   # into compression
    hvec = np.zeros(4, complex); hvec[3] = al*x3 + ga*a_prev[3]
    s = np.zeros(4, complex); s[1] = bsn
    a, it = step(hvec, s, x)
    _, ith = step(hvec, s, x, holomorphic=True)
    if n % 40 == 0:
        z = fsolve(full_residual, np.r_[a_prev.real, a_prev.imag], args=(hvec, s), xtol=1e-13)
        errs.append(np.max(abs(z[:4]+1j*z[4:] - a)))
    its.append(it); its_h.append(ith)
    if n == 200: a_peak = a[NLin]
    x3 = al*x3 + be*a[3] + ga*a_prev[3]; a_prev = a; x = a[NLin]
print("max |a_newton - a_fsolve|:", max(errs))
print("Newton iters (real 2x2 J): mean %.2f max %d" % (np.mean(its), max(its)))
print("Newton iters (holomorphic J, wrong): mean %.2f max %d" % (np.mean(its_h), max(its_h)))
print("peak gain compression (dB):", 20*np.log10(abs(1+c3/S21*abs(a_peak)**2)))

# --- 6: mini-HB Jacobian via FFT of F'(u) vs finite differences (tanh, K=3)
from t1_minihb import minihb
def hbjac(Fp, uz, N):
    K = len(uz)-1; th = 2*np.pi*np.arange(N)/N
    u = np.real(np.exp(1j*np.outer(th, np.arange(K+1))) @ uz); d = Fp(u)
    J = np.zeros((K+1, 2*(K+1)), complex)
    for m in range(K+1):
        for col, pert in ((2*m, np.cos(m*th)), (2*m+1, -np.sin(m*th))):
            W = np.fft.fft(d*pert)/N; J[:, col] = 2*W[:K+1]; J[0, col] = W[0].real
    return J
uz = np.array([0.1, 0.8+0.3j, 0.2-0.1j, 0.05j])
J = hbjac(lambda u: 1/np.cosh(u)**2, uz, 32)
Jfd = np.zeros_like(J); e = 1e-7
for m in range(4):
    for col, dz in ((2*m, e), (2*m+1, 1j*e)):
        up = uz.copy(); up[m] += dz; dn = uz.copy(); dn[m] -= dz
        Jfd[:, col] = (minihb(np.tanh, up, 32) - minihb(np.tanh, dn, 32))/(2*e)
print("HB Jacobian (FFT of F') vs FD max err:", np.max(abs(J[:, 1:]-Jfd[:, 1:])), "(zone-0 Im column irrelevant: u0 real)")
