"""Test 1: per-step mini harmonic balance (concept 5.2) vs analytic polynomial; aliasing bound."""
import numpy as np

def minihb(F, uz, N):
    """uz: zone envelopes [u0 (real), u1..uK]; returns w0..wK."""
    K = len(uz) - 1
    th = 2*np.pi*np.arange(N)/N
    k = np.arange(K+1)
    u = np.real(np.exp(1j*np.outer(th, k)) @ uz)
    w = F(u)
    W = np.fft.fft(w)/N
    out = 2*W[:K+1]; out[0] = W[0].real
    return out

res = {}
# --- polynomial up to order 5, single tone A cos(theta+phi): analytic zone outputs
a = [0.0, 10.0, 0.0, -2.0, 0.3, 0.5]      # a0..a5
F = lambda u: sum(c*u**i for i, c in enumerate(a))
A, ph = 0.7, 0.4
u1 = A*np.exp(1j*ph)
w = minihb(F, np.array([0, u1, 0, 0]), 64)
an = {0: a[0] + a[2]*A**2/2 + a[4]*3*A**4/8,
      1: a[1]*A + 3/4*a[3]*A**3 + 5/8*a[5]*A**5,
      2: a[2]*A**2/2 + a[4]*A**4/2,
      3: a[3]*A**3/4 + 5/16*a[5]*A**5}
err = max(abs(w[k] - an[k]*np.exp(1j*k*ph)*(1 if k else 1)) if k else abs(w[0]-an[0]) for k in range(4))
res['poly_single_tone_maxerr'] = err

# --- with DC + 2nd + 3rd zone inputs: compare vs brute force (huge N)
rng = np.random.default_rng(0)
for name, Ff in [('poly5', F), ('tanh', np.tanh),
                 ('rapp', lambda u: u/(1+np.abs(u/0.8)**(2*2))**(1/(2*2)))]:
    uz = np.r_[0.1, rng.normal(size=3)*0.5 + 1j*rng.normal(size=3)*0.5]
    ref = minihb(Ff, uz, 4096)
    res[f'{name}_N64_vs_N4096'] = np.max(abs(minihb(Ff, uz, 64)-ref))

# --- aliasing: minimum N for exact result with polynomial order NNL and K zones
def minN(K, NNL):
    rng = np.random.default_rng(1)
    coeff = rng.normal(size=NNL+1)
    Fp = lambda u: sum(c*u**i for i, c in enumerate(coeff))
    uz = np.r_[0.3, rng.normal(size=K)+1j*rng.normal(size=K)]
    ref = minihb(Fp, uz, 1024)
    for N in range(K+1, 200):
        if np.max(abs(minihb(Fp, uz, N)-ref)) < 1e-9*np.max(abs(ref)):
            # must also hold for all larger N
            if all(np.max(abs(minihb(Fp, uz, M)-ref)) < 1e-9*np.max(abs(ref)) for M in range(N, N+10)):
                return N
table = []
for K in (1, 2, 3):
    for NNL in (3, 5, 7):
        table.append((K, NNL, minN(K, NNL), K*(NNL+1)+1, 2*K*NNL+1))
res['minN_table(K,NNL,found,K(NNL+1)+1,concept)'] = table
# single-tone-in-zone1-only special case: only input zone 1 -> harmonics up to NNL
res['note'] = 'K(NNL+1)+1 is the general necessary+sufficient bound (all zones driven).'
for k, v in res.items():
    print(k, v)
