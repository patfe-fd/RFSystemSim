"""Impedance model shared by the 'termination' and 'source' blocks.

All waves stay normalised to the common real reference Z0 (50 Ω); an impedance enters
as its reflection coefficient

    Γ(f) = (Z(f) - Z0) / (Z(f) + Z0)

Modes (parameter ``z_mode``)
----------------------------
gamma         constant Γ = gamma_mag · e^{j gamma_phase_deg}  (legacy default; zone 0 / DC: Re Γ)
z             constant Z = r + j x.  jX is frequency independent, i.e. exact at one frequency
              only -- use an RLC mode for multi-zone or harmonic-balance work.  DC: X dropped, Γ(r).
rlc_series    Z(s) = r + s l + 1/(s c)          (l empty: L = 0, c empty: C = ∞)
rlc_parallel  Y(s) = 1/r + s c + 1/(s l)        (l empty: L = ∞, c empty: C = 0, r = inf: R absent)
open, short   Γ = +1 / -1 (noiseless)

RLC reflections are rational in s = j 2π f with real coefficients (conjugate or real poles),
represented as a 1×1 :class:`PoleResidue` so the exact FOH envelope recursion applies per
zone (including the time-varying poles of a chirp frame).  The DC value Γ(0) is the physical
one (series C -> open, parallel L -> short) and real.

Noise: a passive impedance at temperature T is a noisy resistor, Bosma k T (1 - |Γ|²);
open/short (|Γ| = 1) and lossless LC are noiseless automatically.
"""
from __future__ import annotations

import warnings
import numpy as np

from .base import Param

Z_MODES = ["gamma", "z", "rlc_series", "rlc_parallel", "open", "short"]
Z0_DEFAULT = 50.0
POLE_SPLIT = 1e-6          # relative split of a (critically damped) double pole; model error ~ POLE_SPLIT^2


def impedance_params(with_phase=True):
    """Param list of the impedance model (JSON-serialisable, the UI builds the form from it)."""
    return [Param("z_mode", "choice", "gamma",
                  help="impedance model: gamma (Γ), z (R + jX, constant), rlc_series, rlc_parallel, open, short",
                  choices=Z_MODES),
            Param("gamma_mag", "float", 0.0, "", "|Γ| (z_mode = gamma)", min=0, max=1),
            Param("gamma_phase_deg", "float", 0.0, "deg", "∠Γ (z_mode = gamma)"),
            Param("r", "float", 50.0, "Ω", "resistance (z, rlc_*); rlc_parallel: inf = no R", min=0),
            Param("x", "float", 0.0, "Ω", "reactance, frequency independent (z_mode = z)"),
            Param("l", "float", None, "H", "inductance (rlc_*; empty = absent)", min=0),
            Param("c", "float", None, "F", "capacitance (rlc_*; empty = absent)", min=0)]


IMPEDANCE_KEYS = ("z_mode", "gamma_mag", "gamma_phase_deg", "r", "x", "l", "c")


def _eng(v, unit):
    if v == 0:
        return f"0 {unit}"
    e = int(np.floor(np.log10(abs(v)) / 3))
    e = max(-5, min(3, e))
    pre = {-5: "f", -4: "p", -3: "n", -2: "µ", -1: "m", 0: "", 1: "k", 2: "M", 3: "G"}[e]
    return f"{v / 10 ** (3 * e):.4g} {pre}{unit}"


class Impedance:
    """Validated impedance of one block (``owner`` is used in error messages)."""

    def __init__(self, p: dict, owner: str):
        self.owner = owner
        self.mode = p.get("z_mode") or "gamma"
        if self.mode not in Z_MODES:
            raise ValueError(f"{owner}: z_mode '{self.mode}' not in {Z_MODES}")
        self.p = {k: p.get(k) for k in IMPEDANCE_KEYS}
        m = self.mode

        def num(k):
            v = self.p[k]
            return None if v is None else float(v)

        if m == "gamma":
            g = float(self.p["gamma_mag"] or 0.0)
            if not (0.0 <= g <= 1.0):
                raise ValueError(f"{owner}: gamma_mag = {g} must be in [0, 1] (passive)")
            self.g0 = g * np.exp(1j * np.deg2rad(float(self.p["gamma_phase_deg"] or 0.0)))
        elif m == "z":
            r, x = num("r"), num("x")
            if r is None or not np.isfinite(r) or r < 0:
                raise ValueError(f"{owner}: z_mode 'z' needs a finite resistance r >= 0 (got {r})")
            if x is None or not np.isfinite(x):
                raise ValueError(f"{owner}: z_mode 'z' needs a finite reactance x (got {x})")
            self.R, self.X = r, x
        elif m in ("rlc_series", "rlc_parallel"):
            r, l, c = num("r"), num("l"), num("c")
            for k, v in (("l", l), ("c", c)):
                if v is not None and (not np.isfinite(v) or v < 0):
                    raise ValueError(f"{owner}: {k} = {v} must be finite and >= 0 (empty = absent)")
            if r is None or np.isnan(r) or r < 0:
                raise ValueError(f"{owner}: r = {r} must be >= 0")
            if m == "rlc_series":
                if not np.isfinite(r):
                    raise ValueError(f"{owner}: rlc_series needs a finite r (use z_mode 'open' for an open)")
                self.R = r
                self.L = l or 0.0                          # absent -> 0 (no series L)
                self.C = None if (c is None or c == 0.0) else c   # absent -> ∞ (no series C); C = 0 is an open
                if c == 0.0:
                    raise ValueError(f"{owner}: series c = 0 is an open circuit; leave c empty for no capacitor "
                                     f"or use z_mode 'open'")
            else:
                if r == 0:
                    raise ValueError(f"{owner}: parallel r = 0 is a short circuit; use z_mode 'short'")
                if l == 0.0:
                    raise ValueError(f"{owner}: parallel l = 0 is a short circuit; leave l empty for no inductor "
                                     f"or use z_mode 'short'")
                self.G = 0.0 if not np.isfinite(r) else 1.0 / r   # r = inf -> no resistor
                self.L = l                                  # None -> absent (∞)
                self.C = c or 0.0                           # absent -> 0
                if self.G == 0.0 and self.L is None and self.C == 0.0:
                    raise ValueError(f"{owner}: rlc_parallel without R, L and C is an open; use z_mode 'open'")
        self._pr = {}

    # ------------------------------------------------------------------ properties
    @property
    def is_rational(self):
        return self.mode in ("rlc_series", "rlc_parallel")

    @property
    def is_lossless_reflector(self):
        return self.mode in ("open", "short")

    # ------------------------------------------------------------------ Γ(f)
    def _poly(self, z0):
        """Γ(s) = N(s)/D(s), coefficient arrays (highest power first, leading zeros trimmed)."""
        N, D = self._poly_raw(z0)
        D = np.trim_zeros(D, "f")
        N = np.trim_zeros(N, "f")
        if N.size == 0:
            N = np.zeros(1)
        return N, D

    def _poly_raw(self, z0):
        if self.mode == "rlc_series":
            R, L, C = self.R, self.L, self.C
            if C is None:                                   # Z = R + sL
                return np.array([L, R - z0]), np.array([L, R + z0])
            return np.array([L * C, (R - z0) * C, 1.0]), np.array([L * C, (R + z0) * C, 1.0])
        G, L, C = self.G, self.L, self.C                    # Γ = (1 - z0 Y)/(1 + z0 Y)
        if L is None:                                       # Y = G + sC
            return np.array([-z0 * C, 1 - z0 * G]), np.array([z0 * C, 1 + z0 * G])
        return np.array([-z0 * L * C, L * (1 - z0 * G), -z0]), np.array([z0 * L * C, L * (1 + z0 * G), z0])

    def gamma(self, f, z0=Z0_DEFAULT):
        """Γ at physical frequencies f [Hz] (vectorised, complex).  'gamma' and 'z' are constant."""
        f = np.asarray(f, float)
        m = self.mode
        if m == "gamma":
            return np.full(f.shape, self.g0, complex)
        if m == "z":
            Z = self.R + 1j * self.X
            return np.full(f.shape, (Z - z0) / (Z + z0), complex)
        if m == "open":
            return np.ones(f.shape, complex)
        if m == "short":
            return -np.ones(f.shape, complex)
        N, D = self._poly(z0)
        s = 2j * np.pi * f
        return np.polyval(N, s) / np.polyval(D, s)

    def gamma_dc(self, z0=Z0_DEFAULT):
        """Real Γ at DC (zone 0, baseband frames, harmonic balance at k = 0)."""
        m = self.mode
        if m == "gamma":
            g = self.g0.real                                # legacy: Re Γ
        elif m == "z":
            g = (self.R - z0) / (self.R + z0)               # jX is not defined at DC: dropped
        elif m == "open":
            g = 1.0
        elif m == "short":
            g = -1.0
        else:
            N, D = self._poly(z0)
            g = N[-1] / D[-1]
        g = complex(g)
        assert g.imag == 0.0, f"{self.owner}: zone-0 reflection must be real"
        return g.real

    def z(self, f, z0=Z0_DEFAULT):
        """Impedance Z(f) [Ω] (complex; inf for an open).  'gamma' mode: Z0 (1+Γ)/(1-Γ)."""
        f = np.asarray(f, float)
        m = self.mode
        if m == "z":
            return np.full(f.shape, self.R + 1j * self.X, complex)
        if m == "open":
            return np.full(f.shape, np.inf + 0j)
        if m == "short":
            return np.zeros(f.shape, complex)
        if m == "rlc_series":
            s = 2j * np.pi * f
            with np.errstate(divide="ignore", invalid="ignore"):
                Z = self.R + s * self.L + (0.0 if self.C is None else 1.0 / (s * self.C))
            return np.where(f == 0, np.inf if self.C is not None else self.R, Z).astype(complex)
        if m == "rlc_parallel":
            s = 2j * np.pi * f
            with np.errstate(divide="ignore", invalid="ignore"):
                Y = self.G + s * self.C + (0.0 if self.L is None else 1.0 / (s * self.L))
                Z = 1.0 / Y
            if self.L is not None:
                Z = np.where(f == 0, 0.0, Z)
            return np.asarray(Z, complex)
        g = self.gamma(f, z0)
        with np.errstate(divide="ignore", invalid="ignore"):
            return z0 * (1 + g) / (1 - g)

    # ------------------------------------------------------------------ envelope model
    def pole_residue(self, z0=Z0_DEFAULT):
        """Γ(s) of an RLC mode as a 1×1 PoleResidue (poles in rad/s, physical frequency)."""
        from .linear import PoleResidue
        if z0 in self._pr:
            return self._pr[z0]
        N, D = self._poly(z0)
        k = N[0] / D[0] if N.size == D.size else 0.0      # (leading zeros already trimmed)
        Nr = np.polysub(N, k * D)                           # strictly proper remainder
        lead = D[0]
        poles = np.roots(D).astype(complex)
        if poles.size == 2 and abs(poles[0] - poles[1]) <= POLE_SPLIT * max(abs(poles).max(), 1e-300):
            pm = poles.mean().real
            warnings.warn(f"{self.owner}: critically damped RLC (double pole at {pm / (2 * np.pi):.6g} Hz) split "
                          f"by ±{POLE_SPLIT:g} (relative) for the pole-residue model; model error ~{POLE_SPLIT ** 2:g}")
            poles = np.array([pm * (1 + POLE_SPLIT), pm * (1 - POLE_SPLIT)], complex)
        res = np.empty(poles.size, complex)
        for i, p in enumerate(poles):
            den = lead * np.prod([p - q for j, q in enumerate(poles) if j != i])
            res[i] = np.polyval(Nr, p) / den
        pr = PoleResidue(poles, res.reshape(-1, 1, 1), np.array([[k]], complex))
        self._pr[z0] = pr
        return pr

    # ------------------------------------------------------------------ text
    def summary(self):
        m = self.mode
        if m == "gamma":
            if self.g0 == 0:
                return "50 Ω"
            return f"Γ {abs(self.g0):.3g}∠{np.rad2deg(np.angle(self.g0)):.3g}°"
        if m == "z":
            if self.X == 0:
                return _eng(self.R, "Ω")
            return f"{self.R:.4g}{'+' if self.X >= 0 else '-'}j{abs(self.X):.4g} Ω"
        if m in ("open", "short"):
            return m
        if m == "rlc_series":
            parts = [_eng(self.R, "Ω")] if self.R else []
            parts += [_eng(self.L, "H")] if self.L else []
            parts += [_eng(self.C, "F")] if self.C is not None else []
            return "+".join(parts) or "short"
        parts = [_eng(1 / self.G, "Ω")] if self.G else []
        parts += [_eng(self.L, "H")] if self.L is not None else []
        parts += [_eng(self.C, "F")] if self.C else []
        return "‖".join(parts)
