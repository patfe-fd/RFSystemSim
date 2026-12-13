"""Time-stepping envelope simulator (Section 6).

Per step n:
  1. every block supplies D_eff (feedthrough) and h (history incl. sources/noise)
  2. a = Gamma b,  b = D a + h + f(a)   ->   (I - Gamma D) a - Gamma f(a) = Gamma h
  3. linear: one LU solve (cached when all feedthroughs are constant)
     nonlinear: Newton on [Re a; Im a] with real 2x2 Jacobian blocks
  4. blocks update their states
"""
from __future__ import annotations

from dataclasses import dataclass, field
import time
import numpy as np
from scipy.linalg import lu_factor, lu_solve

from .blocks.base import SimContext
from .circuit import Circuit


@dataclass
class SimConfig:
    h: float = 1e-9               # step [s]
    n_steps: int = 2000
    K: int = 1                    # highest harmonic zone (zones 0..K)
    noise: bool = False
    temperature: float = 290.0
    seed: int | None = 1
    newton_tol: float = 1e-10
    newton_maxit: int = 25

    @classmethod
    def from_dict(cls, d):
        d = dict(d or {})
        if "duration" in d:
            dur = d.pop("duration")
            d.setdefault("n_steps", int(round(dur / d.get("h", cls.h))))
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def to_dict(self):
        return dict(self.__dict__)


class Simulator:
    def __init__(self, circuit: Circuit, config: SimConfig):
        self.c = circuit
        self.cfg = config
        self.warnings = circuit.validate()

    def _setup(self):
        cfg = self.cfg
        ctx = SimContext(h=cfg.h, n_steps=cfg.n_steps, K=cfg.K, frames=self.c.frames,
                         noise=cfg.noise, temperature=cfg.temperature,
                         rng=np.random.default_rng(cfg.seed))
        self.ctx = ctx
        self.blocks = list(self.c.blocks.values())
        off = 0
        self.slices = {}
        used = {p for c in self.c.connections for p in c}
        for b in self.blocks:
            b.connected = {port for port in b.ports if f"{b.name}.{port}" in used}
            b.setup(ctx)
            self.slices[b.name] = slice(off, off + b.size())
            off += b.size()
        M = off
        self.M = M
        partner = -np.ones(M, int)
        Z = ctx.Z
        for p1, p2 in self.c.connections:
            (b1, i1), (b2, i2) = self.c.split(p1), self.c.split(p2)
            s1, s2 = self.slices[b1.name].start + i1 * Z, self.slices[b2.name].start + i2 * Z
            for k in range(Z):
                partner[s1 + k] = s2 + k
                partner[s2 + k] = s1 + k
        self.partner = partner
        self.conn = partner >= 0
        self.nl_blocks = [b for b in self.blocks if b.has_nonlinear]
        self.const_D = all(b.feedthrough_constant for b in self.blocks)
        # port index for results
        self.port_index = {}
        for b in self.blocks:
            s = self.slices[b.name].start
            for i, port in enumerate(b.ports):
                self.port_index[f"{b.name}.{port}"] = s + i * Z

    def _gamma(self, x):
        """(Gamma x)[i] = x[partner[i]] for connected ports, else 0 (works on vectors and row-stacked matrices)."""
        out = np.zeros_like(x)
        out[self.conn] = x[self.partner[self.conn]]
        return out

    def _assemble_D(self, n):
        D = np.zeros((self.M, self.M), complex)
        for b in self.blocks:
            s = self.slices[b.name]
            D[s, s] = b.feedthrough(n)
        return D

    def run(self, progress=None, record=None):
        t_start = time.time()
        self._setup()
        cfg, M = self.cfg, self.M
        N = cfg.n_steps
        A_rec = np.zeros((N, M), complex)
        B_rec = np.zeros((N, M), complex)
        I = np.eye(M)
        newton_its = np.zeros(N, np.int16)
        self.newton_fail = 0
        # nonlinear port variables (Schur complement): f depends on and acts on these indices only
        P = np.concatenate([np.arange(self.slices[b.name].start, self.slices[b.name].stop)
                            for b in self.nl_blocks]) if self.nl_blocks else np.zeros(0, int)
        self.P = P
        m = P.size
        aP = np.zeros(m, complex)
        for n in range(N):
            if n == 0 or not self.const_D:
                D = self._assemble_D(n)
                lu = lu_factor(I - self._gamma(D))
                if m:
                    GammaP = np.zeros((M, m), complex)          # Gamma restricted to columns P
                    GammaP[self.conn, :] = I[self.partner[self.conn]][:, P]
                    T = lu_solve(lu, GammaP)[P]                 # (m, m)
                    Tr = np.block([[T.real, -T.imag], [T.imag, T.real]])
            hv = np.concatenate([b.history(n) for b in self.blocks])
            a_lin = lu_solve(lu, self._gamma(hv))
            if m:
                aP, fP, its = self._newton(n, a_lin[P], T, Tr, aP)
                newton_its[n] = its
                if its < 0:
                    self.newton_fail += 1
                fvec = np.zeros(M, complex); fvec[P] = fP
                a = a_lin + lu_solve(lu, self._gamma(fvec))
                b = D @ a + hv + fvec
            else:
                a = a_lin
                b = D @ a + hv
            for blk in self.blocks:
                s = self.slices[blk.name]
                blk.update(n, a[s], b[s])
            A_rec[n] = a
            B_rec[n] = b
            if progress and (n % max(N // 100, 1) == 0 or n == N - 1):
                progress(n + 1, N)
        if self.newton_fail:
            self.warnings.append(f"Newton did not converge in {self.newton_fail} steps (maxit {cfg.newton_maxit})")
        newton_its = np.abs(newton_its)
        from .results import Result
        return Result(self, A_rec, B_rec, newton_its, time.time() - t_start)

    def _fP(self, n, aP):
        out = np.empty_like(aP)
        o = 0
        for b in self.nl_blocks:
            L = b.size()
            out[o:o + L] = b.nonlinear(n, aP[None, o:o + L])[0]
            o += L
        return out

    def _JP(self, n, aP):
        m = aP.size
        J = np.zeros((2 * m, 2 * m))
        o = 0
        for b in self.nl_blocks:
            L = b.size()
            Jl = b.jacobian(n, aP[o:o + L])
            ri = np.r_[o:o + L, m + o:m + o + L]
            J[np.ix_(ri, ri)] = Jl
            o += L
        return J

    def _newton(self, n, c, T, Tr, a0):
        """Solve aP = c + T f(aP) (Schur complement on nonlinear ports) with real 2x2 Jacobians.
        Chord/Newton hybrid: the factorised Jacobian is reused across iterations and steps
        and refreshed whenever the contraction rate degrades."""
        m = c.size
        a = a0.copy()
        tol = self.cfg.newton_tol
        if n == 0:
            self._Jlu = None
        res_prev = None
        for it in range(1, self.cfg.newton_maxit + 1):
            f = self._fP(n, a)
            G = a - c - T @ f
            Gr = np.r_[G.real, G.imag]
            res = np.max(np.abs(Gr))
            if res <= tol * (1 + np.max(np.abs(a))):
                return a, f, it
            if self._Jlu is None or (res_prev is not None and res > 0.1 * res_prev):
                J = np.eye(2 * m) - Tr @ self._JP(n, a)
                self._Jlu = lu_factor(J)
            dx = lu_solve(self._Jlu, -Gr)
            a = a + dx[:m] + 1j * dx[m:]
            res_prev = res
        return a, self._fP(n, a), -it        # negative: not converged
