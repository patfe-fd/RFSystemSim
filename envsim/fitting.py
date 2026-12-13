"""Complex rational fitting per zone band (Section 4.1).

Complex vector fitting with *common* poles and no conjugate-pair constraint
(verified: P=4 reaches 3e-9 on a delay-extracted coupled-resonator 2-port;
scipy AAA gives per-element pole sets with spurious unstable poles, so it is
not used here).  The frequency axis is shifted to the band centre and scaled
to the half-bandwidth for conditioning.
"""
from __future__ import annotations

import numpy as np

from .blocks.linear import PoleResidue


def complex_vf(f, H, n_poles, n_iter=15):
    """f: (F,) Hz, H: (F, M) complex.  Returns poles (P,), R (P, M), D (M,), rms rel error."""
    s = 2j * np.pi * np.asarray(f, float)
    sc = 0.5 * (s[0] + s[-1])
    scale = max(0.5 * abs(s[-1] - s[0]), 1.0)
    sn = (s - sc) / scale
    F, M = H.shape
    P = int(n_poles)
    im = np.linspace(-1, 1, P)
    p = -0.05 + 1j * im
    for _ in range(n_iter):
        Phi = 1.0 / (sn[:, None] - p[None, :])
        A = np.zeros((F * M, M * (P + 1) + P), complex)
        for m in range(M):
            r = slice(m * F, (m + 1) * F)
            A[r, m * (P + 1):m * (P + 1) + P] = Phi
            A[r, m * (P + 1) + P] = 1.0
            A[r, M * (P + 1):] = -H[:, m:m + 1] * Phi
        x = np.linalg.lstsq(A, H.T.reshape(-1), rcond=None)[0]
        c = x[M * (P + 1):]
        p = np.linalg.eigvals(np.diag(p) - np.outer(np.ones(P), c))
        p = np.where(p.real > 0, -p.real + 1j * p.imag, p)       # flip unstable poles
    Phi = 1.0 / (sn[:, None] - p[None, :])
    A = np.hstack([Phi, np.ones((F, 1))])
    X = np.linalg.lstsq(A, H, rcond=None)[0]
    Hf = A @ X
    err = np.sqrt(np.mean(np.abs(Hf - H) ** 2)) / max(np.sqrt(np.mean(np.abs(H) ** 2)), 1e-30)
    poles = p * scale + sc
    R = X[:P] * scale
    D = X[P]
    return poles, R, D, err


def fit_rational(f, S, n_poles=8, enforce_passive=True):
    """Fit S (F, n, n) on band f with common complex poles -> PoleResidue."""
    S = np.asarray(S, complex)
    F, n, _ = S.shape
    poles, R, D, err = complex_vf(f, S.reshape(F, n * n), n_poles)
    model = PoleResidue(poles, R.reshape(-1, n, n), D.reshape(n, n))
    model.rms_error = err
    if enforce_passive:
        smax = passivity_margin(model, f)
        model.sigma_max = smax
        if smax > 1.0:
            # simple, conservative enforcement: uniform scaling (keeps poles, tiny change if smax≈1)
            g = 1.0 / smax * (1 - 1e-9)
            model.residues *= g
            model.D *= g
            model.sigma_max = passivity_margin(model, f)
    return model


def passivity_margin(model: PoleResidue, f):
    fd = np.linspace(f[0], f[-1], 4 * len(f))
    S = model(fd)
    return float(np.max(np.linalg.svd(S, compute_uv=False)))
