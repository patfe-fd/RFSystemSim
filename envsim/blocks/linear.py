"""Linear blocks: complex-pole rational models per harmonic zone (Section 4).

Per zone k and pole i (state x_i is an n-vector):

    dx_i/dt = (p_i - j k 2 pi f_c(t)) x_i + R_i u ,   y = D u + sum_i x_i

discretised exactly for a first-order-hold input (eq. 4.4).  In a chirp frame
the effective pole of step n is  q = p - j k dphi_n / h  (average carrier over
the step), which makes alpha = exp(q h) exact for the homogeneous part.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .base import Block, Param, ACNotSupportedError
from .impedance import Impedance, impedance_params, Z0_DEFAULT


def _broadcast_S(S0, f):
    """Frequency-flat S0 (P, P) -> (F, P, P) for the AC interface."""
    S0 = np.atleast_2d(np.asarray(S0, complex))
    return np.broadcast_to(S0, (np.size(f),) + S0.shape).copy()


@dataclass
class PoleResidue:
    """S(f) ~ D + sum_i R_i / (j 2 pi f - p_i)   (n x n matrices)."""
    poles: np.ndarray          # (P,)
    residues: np.ndarray       # (P, n, n)
    D: np.ndarray              # (n, n)

    @classmethod
    def constant(cls, S):
        S = np.atleast_2d(np.asarray(S, complex))
        n = S.shape[0]
        return cls(np.zeros(0, complex), np.zeros((0, n, n), complex), S)

    @property
    def n(self):
        return self.D.shape[0]

    def __call__(self, f):
        f = np.atleast_1d(np.asarray(f, float))
        s = 2j * np.pi * f
        out = np.broadcast_to(self.D, (f.size,) + self.D.shape).astype(complex).copy()
        for p, R in zip(self.poles, self.residues):
            out += R[None] / (s - p)[:, None, None]
        return out

    def to_dict(self):
        return {"poles": [[c.real, c.imag] for c in self.poles],
                "residues": np.stack([self.residues.real, self.residues.imag], -1).tolist(),
                "D": np.stack([self.D.real, self.D.imag], -1).tolist()}


def foh_coefficients(q, h):
    """alpha, beta', gamma' (per unit residue) of the exact FOH recursion.
    Series expansion near q h = 0 avoids cancellation."""
    q = np.asarray(q, complex)
    z = q * h
    alpha = np.exp(z)
    small = np.abs(z) < 1e-2
    zs = np.where(small, 1.0, z)
    qs = np.where(small, 1.0, q)
    beta = (alpha - 1) / (qs ** 2 * h) - 1 / qs
    gamma = alpha / qs - (alpha - 1) / (qs ** 2 * h)
    beta_s = h * (0.5 + z / 6 + z ** 2 / 24 + z ** 3 / 120 + z ** 4 / 720)
    gamma_s = h * (0.5 + z / 3 + z ** 2 / 8 + z ** 3 / 30 + z ** 4 / 144)
    return alpha, np.where(small, beta_s, beta), np.where(small, gamma_s, gamma)


class LinearBlock(Block):
    """Generic linear n-port given per-zone PoleResidue models.

    Subclasses implement ``build_models()`` returning {zone: PoleResidue}.
    Zones without a model are treated as matched and isolating (S = 0) unless
    the subclass provides ``default_zone_model(k)``.
    """
    TYPE = "linear"
    CATEGORY = "linear"
    noise_passive = True       # Bosma noise waves when global noise is on

    def build_models(self) -> dict:
        raise NotImplementedError

    def default_zone_model(self, k):
        return PoleResidue.constant(np.zeros((self.n_ports, self.n_ports)))

    def setup(self, ctx):
        super().setup(ctx)
        fr = ctx.frame(self.p["frame"])
        models = self.build_models()
        Z, n = ctx.Z, self.n_ports
        self.models = {}
        for k in range(Z):
            if fr.is_baseband and k > 0:
                self.models[k] = PoleResidue.constant(np.zeros((n, n)))
            else:
                self.models[k] = models.get(k) or self.default_zone_model(k)
        has_poles = any(m.poles.size for m in self.models.values())
        self.varying = fr.kind == "chirp" and fr.slope != 0 and has_poles
        dphi = ctx.dphi(self.p["frame"]) if self.varying else np.full(1, 2 * np.pi * fr.fc(0.0) * ctx.h)
        self.feedthrough_constant = not self.varying
        self.coef = {}
        for k, m in self.models.items():
            if m.poles.size == 0:
                self.coef[k] = None
                continue
            if self.varying:
                q = m.poles[None, :] - 1j * k * dphi[:, None] / ctx.h          # (N, P)
            else:
                q = (m.poles - 1j * k * dphi[0] / ctx.h)[None, :]                # (1, P)
            self.coef[k] = foh_coefficients(q, ctx.h)
        self.x = {k: np.zeros((m.poles.size, n), complex) for k, m in self.models.items()}
        self.u_prev = np.zeros((Z, n), complex)
        self._D_cache = None
        # Bosma noise waves (zone 1, or zone 0 for baseband frames)
        self.noise = None
        if ctx.noise and self.noise_passive:
            kz = 0 if fr.is_baseband else 1
            S = self.models[kz](kz * fr.f0)[0]
            C = ctx.noise_var(ctx.temperature if self.p.get("temperature") is None else self.p["temperature"]) * \
                (np.eye(n) - S @ S.conj().T)
            C = 0.5 * (C + C.conj().T)
            self.noise_zone = kz
            self.noise = ctx.correlated_noise(C, ctx.n_steps)        # (N, n)

    def _row(self, coef, n):
        a, b, g = coef
        r = n if a.shape[0] > 1 else 0
        return a[r], b[r], g[r]

    def feedthrough(self, n):
        if self._D_cache is not None and not self.varying:
            return self._D_cache
        Z, npt = self.ctx.Z, self.n_ports
        Dl = np.zeros((npt * Z, npt * Z), complex)
        for k, m in self.models.items():
            Dk = m.D.astype(complex)
            if self.coef[k] is not None:
                _, beta, _ = self._row(self.coef[k], n)
                Dk = Dk + np.einsum("p,pij->ij", beta, m.residues)
            Dl[k::Z, k::Z] = Dk
        if not self.varying:
            self._D_cache = Dl
        return Dl

    def history(self, n):
        Z, npt = self.ctx.Z, self.n_ports
        hv = np.zeros((npt, Z), complex)
        for k, m in self.models.items():
            if self.coef[k] is None:
                continue
            alpha, _, gamma = self._row(self.coef[k], n)
            Ru = np.einsum("pij,j->pi", m.residues, self.u_prev[k])
            hv[:, k] = (alpha[:, None] * self.x[k] + gamma[:, None] * Ru).sum(0)
        if self.noise is not None:
            hv[:, self.noise_zone] += self.noise[n]
        return hv.reshape(-1)

    def update(self, n, a, b):
        Z, npt = self.ctx.Z, self.n_ports
        u = a.reshape(npt, Z).T                                # (Z, n)
        for k, m in self.models.items():
            if self.coef[k] is None:
                continue
            alpha, beta, gamma = self._row(self.coef[k], n)
            Ru_now = np.einsum("pij,j->pi", m.residues, u[k])
            Ru_prev = np.einsum("pij,j->pi", m.residues, self.u_prev[k])
            self.x[k] = alpha[:, None] * self.x[k] + beta[:, None] * Ru_now + gamma[:, None] * Ru_prev
        self.u_prev = u.copy()


# =================================================================== constants
class ConstantSBlock(LinearBlock):
    """Frequency-flat S-matrix (same in every RF zone, zone 0 given by S_dc)."""
    def S(self):
        raise NotImplementedError

    def S_dc(self):
        return self.S().real * 0.0

    def s_matrix(self, f, ctx):
        """AC: the same constant matrices as the envelope model (S_dc for baseband-frame blocks)."""
        bb = ctx.frame(self.p["frame"]).is_baseband
        S = self.S_dc() if bb else self.S()
        if not np.any(S) and self.n_ports > 1:
            ctx.warnings.append(f"{self.TYPE} '{self.name}' has S = 0 in frame '{self.p['frame']}' "
                                f"(no model for this frame kind, as in the envelope mode)")
        return _broadcast_S(S, f)

    def build_models(self):
        S = self.S()
        out = {0: PoleResidue.constant(self.S_dc())}
        for k in range(1, self.ctx.Z):
            out[k] = PoleResidue.constant(S)
        return out


def check_port_number(blk):
    """Validate the optional AC port number of a source/termination block."""
    n = blk.p.get("port")
    if n is not None and n < 1:
        raise ValueError(f"{blk.TYPE} '{blk.name}': port number must be >= 1 (got {n})")


def _polar(mag_db, phase_deg):
    return 10 ** (mag_db / 20) * np.exp(1j * np.deg2rad(phase_deg))


class Termination(ConstantSBlock):
    """One-port load with an impedance model (see envsim/blocks/impedance.py).

    z_mode gamma / z / open / short: frequency-flat Γ (constant S, as before); rlc_series /
    rlc_parallel: rational Γ(s) as a PoleResidue per RF zone (exact FOH recursion, chirp frames
    included), zone 0 and baseband frames use the real DC value Γ(0).  Thermal noise: Bosma
    k T (1 - |Γ|²) at the block temperature (envelope mode: evaluated at the zone centre k·f0,
    white over the envelope band; AC: at every frequency).  ``port`` (int >= 1) marks the block
    as an external AC port; the number sets the S-parameter order."""
    TYPE = "termination"
    CATEGORY = "passive"
    DESCRIPTION = ("One-port load: Γ, R + jX, series/parallel RLC, open or short (emits thermal noise). "
                   "Set 'port' to use it as a numbered AC port.")
    PORTS = ["p"]
    PARAMS = impedance_params() + [
        Param("port", "int", None, "", "AC port number (>= 1; empty = not a numbered port)", min=1),
        Param("temperature", "float", None, "K", "noise temperature (empty = global)")]

    def __init__(self, name, **params):
        super().__init__(name, **params)
        self.imp = Impedance(self.p, f"termination '{name}'")
        check_port_number(self)

    def S(self):
        """Constant modes: Γ in every RF zone (rational modes use build_models/s_matrix)."""
        return np.array([[self.imp.gamma(0.0)]])

    def S_dc(self):
        return np.array([[self.imp.gamma_dc()]])

    def build_models(self):
        if not self.imp.is_rational:
            return super().build_models()
        out = {0: PoleResidue.constant(self.S_dc())}
        pr = self.imp.pole_residue()
        for k in range(1, self.ctx.Z):
            out[k] = pr
        return out

    def s_matrix(self, f, ctx):
        """AC: Γ(f) at the physical frequencies (real DC value for baseband-frame blocks)."""
        f = np.atleast_1d(np.asarray(f, float))
        z0 = getattr(ctx, "z0", Z0_DEFAULT)
        if ctx.frame(self.p["frame"]).is_baseband:
            return _broadcast_S([[self.imp.gamma_dc(z0)]], f)
        return self.imp.gamma(f, z0).reshape(-1, 1, 1)


class Attenuator(ConstantSBlock):
    TYPE = "attenuator"
    CATEGORY = "passive"
    DESCRIPTION = "Matched attenuator / phase shifter (reciprocal)."
    PORTS = ["in", "out"]
    PARAMS = [Param("loss_db", "float", 3.0, "dB"),
              Param("phase_deg", "float", 0.0, "deg"),
              Param("temperature", "float", None, "K", "noise temperature (empty = global)")]

    def S(self):
        t = _polar(-self.p["loss_db"], self.p["phase_deg"])
        return np.array([[0, t], [t, 0]])

    def S_dc(self):
        t = 10 ** (-self.p["loss_db"] / 20)
        return np.array([[0, t], [t, 0]])


class Mismatch(ConstantSBlock):
    """Lossless step discontinuity with reflection Γ (useful for reflection studies)."""
    TYPE = "mismatch"
    CATEGORY = "passive"
    DESCRIPTION = "Lossless reciprocal discontinuity with reflection Γ seen from port 1."
    PORTS = ["p1", "p2"]
    PARAMS = [Param("gamma_mag", "float", 0.2, "", min=0, max=0.999),
              Param("gamma_phase_deg", "float", 0.0, "deg")]

    def S(self):
        g = self.p["gamma_mag"] * np.exp(1j * np.deg2rad(self.p["gamma_phase_deg"]))
        t = np.sqrt(1 - abs(g) ** 2)
        return np.array([[g, t], [t, -np.conj(g)]])

    def S_dc(self):
        return self.S().real


class Splitter(ConstantSBlock):
    TYPE = "splitter"
    CATEGORY = "passive"
    DESCRIPTION = "Ideal Wilkinson divider/combiner (port 'sum', outputs 'a', 'b')."
    PORTS = ["sum", "a", "b"]
    PARAMS = [Param("temperature", "float", None, "K", "noise temperature (empty = global)")]

    def S(self):
        t = -1j / np.sqrt(2)
        return np.array([[0, t, t], [t, 0, 0], [t, 0, 0]])


class Circulator(ConstantSBlock):
    TYPE = "circulator"
    CATEGORY = "passive"
    DESCRIPTION = "Circulator 1→2→3→1 with finite isolation."
    PORTS = ["p1", "p2", "p3"]
    PARAMS = [Param("loss_db", "float", 0.3, "dB"),
              Param("isolation_db", "float", 25.0, "dB"),
              Param("temperature", "float", None, "K", "noise temperature (empty = global)")]

    def S(self):
        t = 10 ** (-self.p["loss_db"] / 20)
        i = 10 ** (-self.p["isolation_db"] / 20)
        # isolation path with 180 deg phase: sigma_max = sqrt(t^2 + t i + i^2) (minimum over the phase),
        # passive for all practical loss/isolation pairs while |S21| and |S12| keep their specified values;
        # only if that is still > 1 (e.g. loss 0 dB with finite isolation) is S scaled down, with a warning
        S = np.array([[0, -i, t], [t, 0, -i], [-i, t, 0]], complex)
        smax = np.linalg.svd(S, compute_uv=False).max()
        if smax > 1 + 1e-12:
            import warnings
            warnings.warn(f"circulator '{self.name}': loss {self.p['loss_db']} dB with isolation "
                          f"{self.p['isolation_db']} dB is not passive; S scaled by 1/{smax:.6f}")
            S = S / smax
        return S


class Coupler(ConstantSBlock):
    TYPE = "coupler"
    CATEGORY = "passive"
    DESCRIPTION = "Ideal directional coupler: in→thru, in→cpl (coupling), iso port."
    PORTS = ["in", "thru", "cpl", "iso"]
    PARAMS = [Param("coupling_db", "float", 10.0, "dB"),
              Param("directivity_db", "float", 30.0, "dB"),
              Param("temperature", "float", None, "K", "noise temperature (empty = global)")]

    def S(self):
        c = 10 ** (-self.p["coupling_db"] / 20)
        d = c * 10 ** (-self.p["directivity_db"] / 20)
        t = np.sqrt(1 - c ** 2 - d ** 2)
        jc = 1j * c
        S = np.array([[0, t, jc, d], [t, 0, d, jc], [jc, d, 0, t], [d, jc, t, 0]])
        return S / max(1.0, np.linalg.svd(S, compute_uv=False).max())   # finite directivity -> keep passive


# =================================================================== rational
class RationalBlock(LinearBlock):
    """Linear block defined by an S(f) function, fitted per zone band (Section 4.1)."""
    n_poles_default = 8

    def S_of_f(self, f):          # (F,) -> (F, n, n)
        raise NotImplementedError

    def fit_band(self, k):
        fr = self.ctx.frame(self.p["frame"])
        half = 0.5 / self.ctx.h
        if fr.kind == "chirp":
            span = fr.slope * (fr.t_ramp if np.isfinite(fr.t_ramp) else self.ctx.n_steps * self.ctx.h)
            lo, hi = fr.f0, fr.f0 + span
        else:
            lo = hi = fr.f0
        return k * lo - half, k * hi + half

    def s_matrix(self, f, ctx):
        """AC: the analytic S(f) directly (no rational fit); baseband frame -> real DC value as in envelope mode."""
        f = np.atleast_1d(np.asarray(f, float))
        if ctx.frame(self.p["frame"]).is_baseband:
            return _broadcast_S(self.S_of_f(np.array([0.0]))[0].real, f)
        return np.asarray(self.S_of_f(f), complex)

    def build_models(self):
        from ..fitting import fit_rational
        fr = self.ctx.frame(self.p["frame"])
        out = {}
        try:
            out[0] = PoleResidue.constant(self.S_of_f(np.array([0.0]))[0].real)
        except Exception:
            pass
        if fr.is_baseband:
            return out
        for k in range(1, self.ctx.Z):
            f1, f2 = self.fit_band(k)
            f = np.linspace(f1, f2, 401)
            S = self.S_of_f(f)
            out[k] = fit_rational(f, S, n_poles=self.p.get("n_poles") or self.n_poles_default)
            self.fit_error = getattr(out[k], "rms_error", None)
        return out


def lc_bandpass_S(f, f0, bw, order, ripple_db=0.0, z0=50.0):
    """Doubly terminated LC ladder bandpass (Butterworth / Chebyshev) -> S (F,2,2).
    Passive and reciprocal by construction (ABCD cascade)."""
    N = int(order)
    if ripple_db <= 0:
        g = [2 * np.sin((2 * i - 1) * np.pi / (2 * N)) for i in range(1, N + 1)]
        gl = 1.0
    else:
        beta = np.log(1 / np.tanh(ripple_db / 17.37))
        gam = np.sinh(beta / (2 * N))
        a = [np.sin((2 * i - 1) * np.pi / (2 * N)) for i in range(1, N + 1)]
        b = [gam ** 2 + np.sin(i * np.pi / N) ** 2 for i in range(1, N + 1)]
        g = [2 * a[0] / gam]
        for i in range(1, N):
            g.append(4 * a[i - 1] * a[i] / (b[i - 1] * g[i - 1]))
        gl = 1.0 if N % 2 else 1 / np.tanh(beta / 4) ** 2
    w0 = 2 * np.pi * f0
    fbw = bw / f0
    s = 2j * np.pi * np.asarray(f, float)
    s = np.where(s == 0, 1e-30j, s)
    A = np.ones_like(s); B = np.zeros_like(s); C = np.zeros_like(s); Dm = np.ones_like(s)
    for i, gi in enumerate(g):
        if i % 2 == 0:   # shunt parallel LC
            Cp = gi / (fbw * w0 * z0); Lp = fbw * z0 / (gi * w0)
            Y = s * Cp + 1 / (s * Lp)
            A, B, C, Dm = A + B * Y, B, C + Dm * Y, Dm
        else:            # series LC
            Ls = gi * z0 / (fbw * w0); Cs = fbw / (gi * w0 * z0)
            Zs = s * Ls + 1 / (s * Cs)
            A, B, C, Dm = A, A * Zs + B, C, C * Zs + Dm
    zl = z0 * gl
    # S-parameters for source z0 / load zl -> renormalise to z0 by adding ideal transformer if gl != 1
    den = A * zl + B + C * z0 * zl + Dm * z0
    S11 = (A * zl + B - C * z0 * zl - Dm * z0) / den
    S21 = 2 * np.sqrt(z0 * zl) / den
    S22 = (-A * zl + B - C * z0 * zl + Dm * z0) / den
    S = np.empty(s.shape + (2, 2), complex)
    S[..., 0, 0] = S11; S[..., 0, 1] = S21; S[..., 1, 0] = S21; S[..., 1, 1] = S22
    return S


class BandpassFilter(RationalBlock):
    TYPE = "bandpass"
    CATEGORY = "linear"
    DESCRIPTION = "LC-ladder bandpass (Butterworth/Chebyshev), fitted per zone with complex poles."
    PORTS = ["in", "out"]
    PARAMS = [Param("f_center", "float", 77e9, "Hz"),
              Param("bandwidth", "float", 4e9, "Hz"),
              Param("order", "int", 3, "", min=1, max=9),
              Param("ripple_db", "float", 0.0, "dB", "0 = Butterworth"),
              Param("n_poles", "int", 0, "", "fit order (0 = 2*order)"),
              Param("temperature", "float", None, "K", "noise temperature (empty = global)")]

    def build_models(self):
        if not self.p["n_poles"]:
            self.p["n_poles"] = 2 * self.p["order"]
        return super().build_models()

    def S_of_f(self, f):
        return lc_bandpass_S(f, self.p["f_center"], self.p["bandwidth"], self.p["order"], self.p["ripple_db"])


class TouchstoneBlock(RationalBlock):
    TYPE = "touchstone"
    CATEGORY = "linear"
    DESCRIPTION = "Measured/simulated S-parameters from a Touchstone file (scikit-rf), renormalised and fitted per zone."
    PARAMS = [Param("path", "str", "", help="Touchstone file (.s1p, .s2p, ...)"),
              Param("n_ports_file", "int", 2, help="number of ports in the file"),
              Param("z0", "float", 50.0, "Ω", "renormalisation impedance"),
              Param("n_poles", "int", 10),
              Param("temperature", "float", None, "K", "noise temperature (empty = global)")]

    @property
    def ports(self):
        return [f"p{i + 1}" for i in range(self.p["n_ports_file"])]

    @classmethod
    def ports_static(cls):
        return ["p1", "p2"]

    def setup(self, ctx):
        import skrf as rf
        net = rf.Network(self.p["path"])
        net.renormalize(self.p["z0"])
        self._f, self._S = net.f, net.s
        self.p["n_ports_file"] = net.nports
        super().setup(ctx)

    def ac_setup(self, ctx):
        super().ac_setup(ctx)
        import skrf as rf
        if abs(float(self.p["z0"]) - ctx.z0) > 1e-12 * ctx.z0:
            raise ValueError(f"touchstone '{self.name}': z0 = {self.p['z0']} Ω differs from the AC reference "
                             f"impedance sim.z0 = {ctx.z0} Ω; all blocks must share the common Z0")
        net = rf.Network(self.p["path"])
        net.renormalize(ctx.z0)
        self._net = net
        self.p["n_ports_file"] = net.nports

    def s_matrix(self, f, ctx):
        """AC: measured data through scikit-rf (renormalised, linear Re/Im interpolation),
        no rational fit, exact at the data points; no extrapolation outside the data range."""
        import skrf as rf
        f = np.atleast_1d(np.asarray(f, float))
        net = self._net
        lo, hi = net.f[0], net.f[-1]
        bad = (f < lo) | (f > hi)
        if bad.any():
            raise ValueError(f"touchstone '{self.name}': AC frequencies {f[bad].min():.6g}-{f[bad].max():.6g} Hz "
                             f"outside the file data range {lo:.6g}-{hi:.6g} Hz (no extrapolation)")
        if ctx.frame(self.p["frame"]).is_baseband:
            raise ACNotSupportedError(f"touchstone '{self.name}': baseband frame not supported in AC")
        fu, inv = np.unique(f, return_inverse=True)
        on_grid = np.isin(fu, net.f)
        out = np.empty((fu.size, net.nports, net.nports), complex)
        if on_grid.any():
            out[on_grid] = net.s[np.searchsorted(net.f, fu[on_grid])]
        if (~on_grid).any():
            sub = net.interpolate(rf.Frequency.from_f(fu[~on_grid], unit="hz"), kind="linear", coords="cart")
            out[~on_grid] = sub.s
        return out[inv.reshape(-1)]

    PASSIVITY_TOL = 1e-3      # measured data: tolerate tiny non-passivity (noise clipped, warned)

    def noise_correlation(self, f, ctx):
        """Bosma from the measured data; slight non-passivity (sigma_max - 1 <= PASSIVITY_TOL, measurement
        noise) is tolerated by clipping the negative eigenvalues of C, with a warning."""
        from .base import bosma_correlation
        S = self.s_matrix(f, ctx)
        smax = np.linalg.svd(S, compute_uv=False).max()
        if smax > 1 + self.PASSIVITY_TOL:
            raise ACNotSupportedError(f"touchstone '{self.name}': data are active (sigma_max = {smax:.6f}); "
                                      f"Bosma noise needs passive data")
        C = bosma_correlation(S, self.ac_temperature(ctx))
        if smax > 1 + 1e-9:
            ctx.warnings.append(f"touchstone '{self.name}': slightly non-passive data (sigma_max = {smax:.6f}); "
                                f"negative noise eigenvalues clipped")
            w, V = np.linalg.eigh(C)
            C = (V * np.clip(w, 0, None)[:, None, :]) @ np.swapaxes(V.conj(), -1, -2)
        return C

    def S_of_f(self, f):
        f = np.asarray(f, float)
        if f.size > 1 and (f.min() < self._f[0] or f.max() > self._f[-1]):
            import warnings
            warnings.warn(f"{self.name}: fit band {f.min():.4g}-{f.max():.4g} Hz exceeds file data; S held constant outside")
        out = np.empty(f.shape + self._S.shape[1:], complex)
        for i in range(self._S.shape[1]):
            for j in range(self._S.shape[2]):
                out[:, i, j] = np.interp(f, self._f, self._S[:, i, j].real) + \
                    1j * np.interp(f, self._f, self._S[:, i, j].imag)
        return out


# =================================================================== baseband
class IFFilter(LinearBlock):
    """Unilateral analog baseband filter (zone 0, real system -> conjugate poles)."""
    TYPE = "if_filter"
    CATEGORY = "baseband"
    DESCRIPTION = "Analog IF filter (Butterworth LP/HP/BP) with gain; buffered (matched, unilateral). Use frame 'bb'."
    PORTS = ["in", "out"]
    PARAMS = [Param("kind", "choice", "lowpass", choices=["lowpass", "highpass", "bandpass"]),
              Param("f1", "float", 20e6, "Hz", "cut-off (LP/HP) or lower edge (BP)"),
              Param("f2", "float", 0.0, "Hz", "upper edge (BP)"),
              Param("order", "int", 4, min=1, max=10),
              Param("gain_db", "float", 0.0, "dB")]
    noise_passive = False

    def port_frame(self, port):
        return self.p["frame"]

    def _butter(self):
        from scipy import signal
        kind = {"lowpass": "low", "highpass": "high", "bandpass": "band"}[self.p["kind"]]
        wn = 2 * np.pi * (self.p["f1"] if kind != "band" else np.array([self.p["f1"], self.p["f2"]]))
        return signal.butter(self.p["order"], wn, btype=kind, analog=True)

    def s_matrix(self, f, ctx):
        """AC: S21 = g H(j 2 pi f) at the (baseband) frequency f; matched, unilateral."""
        from scipy import signal
        f = np.atleast_1d(np.asarray(f, float))
        S = np.zeros((f.size, 2, 2), complex)
        if ctx.frame(self.p["frame"]).is_baseband:      # RF frames: the envelope model has no zone >= 1 path
            b, a = self._butter()
            _, H = signal.freqs(b, a, worN=2 * np.pi * f)
            S[:, 1, 0] = 10 ** (self.p["gain_db"] / 20) * H
        else:
            ctx.warnings.append(f"if_filter '{self.name}' is in RF frame '{self.p['frame']}': no RF model, S = 0 "
                                f"(as in the envelope mode); use frame 'bb'")
        return S

    def noise_correlation(self, f, ctx):
        """Noiseless, as in the envelope model."""
        return np.zeros((np.size(f), 2, 2), complex)

    def build_models(self):
        from scipy import signal
        kind = {"lowpass": "low", "highpass": "high", "bandpass": "band"}[self.p["kind"]]
        wn = 2 * np.pi * (self.p["f1"] if kind != "band" else np.array([self.p["f1"], self.p["f2"]]))
        b, a = signal.butter(self.p["order"], wn, btype=kind, analog=True)
        r, p, kdir = signal.residue(b, a)
        g = 10 ** (self.p["gain_db"] / 20)
        npt = 2
        R = np.zeros((p.size, npt, npt), complex)
        R[:, 1, 0] = g * r
        D = np.zeros((npt, npt), complex)
        D[1, 0] = g * (kdir[0] if len(kdir) else 0.0)
        return {0: PoleResidue(p.astype(complex), R, D)}


class BasebandGain(ConstantSBlock):
    TYPE = "bb_gain"
    CATEGORY = "baseband"
    DESCRIPTION = "Ideal buffered baseband amplifier (zone 0)."
    PORTS = ["in", "out"]
    PARAMS = [Param("gain_db", "float", 20.0, "dB")]
    noise_passive = False

    def S(self):
        return np.zeros((2, 2))

    def S_dc(self):
        g = 10 ** (self.p["gain_db"] / 20)
        return np.array([[0, 0], [g, 0]])

    def noise_correlation(self, f, ctx):
        """Noiseless, as in the envelope model."""
        return np.zeros((np.size(f), 2, 2), complex)
