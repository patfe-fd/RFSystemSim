"""Block base class, parameter schema and simulation context.

Every block is a multiport in *power waves*.  For each time step n the solver asks
for

    b_local = D_eff[n] @ a_local + h[n] + f(a_local)          (concept eq. 6.1)

Local vectors are *port-major*: index = port * Z + zone,  Z = K + 1 zones (0..K).

UI integration: every block class carries a declarative ``PARAMS`` list
(name, type, default, unit, help, choices) and ``PORTS`` (port names).  The
registry exposes these as JSON so a front end can generate forms and draw
symbols without knowing any Python.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import numpy as np

K_BOLTZMANN = 1.380649e-23
T0 = 290.0


class ACNotSupportedError(NotImplementedError):
    """Raised when a block (or a netlist feature) has no AC small-signal model."""


def bosma_correlation(S, T):
    """Bosma noise-wave correlation of a passive multiport in AC convention:
    C = k T (I - S S^H)  [W/Hz, single-sided, RMS power waves].  S: (..., P, P)."""
    S = np.asarray(S, complex)
    P = S.shape[-1]
    C = K_BOLTZMANN * float(T) * (np.eye(P) - S @ np.swapaxes(S.conj(), -1, -2))
    return 0.5 * (C + np.swapaxes(C.conj(), -1, -2))


# ---------------------------------------------------------------- param schema
@dataclass
class Param:
    name: str
    type: str = "float"            # float | int | bool | str | choice | list | json
    default: Any = None
    unit: str = ""
    help: str = ""
    choices: list | None = None
    min: float | None = None
    max: float | None = None

    def to_dict(self):
        d = {k: v for k, v in self.__dict__.items() if v is not None}
        if isinstance(d.get("default"), float) and not np.isfinite(d["default"]):
            d["default"] = None
        return d


def coerce(param: Param, value):
    if value is None:
        return param.default
    t = param.type
    if t == "float":
        return float(value)
    if t == "int":
        return int(value)
    if t == "bool":
        if isinstance(value, str):
            return value.lower() in ("1", "true", "yes", "on")
        return bool(value)
    if t == "choice":
        if param.choices and value not in param.choices:
            raise ValueError(f"{param.name}: '{value}' not in {param.choices}")
        return value
    return value


# ---------------------------------------------------------------- context
@dataclass
class SimContext:
    h: float
    n_steps: int
    K: int
    frames: dict
    noise: bool = False
    temperature: float = T0
    rng: np.random.Generator = field(default_factory=np.random.default_rng)

    @property
    def Z(self):
        return self.K + 1

    @property
    def t(self):
        return np.arange(self.n_steps) * self.h

    def frame(self, name):
        try:
            return self.frames[name]
        except KeyError:
            raise KeyError(f"unknown frame '{name}' (defined: {list(self.frames)})") from None

    def dphi(self, frame_name):
        """phi(t_n) - phi(t_{n-1}) for all n (n=0 uses t_{-1} = -h)."""
        fr = self.frame(frame_name)
        t = np.arange(-1, self.n_steps) * self.h
        return np.diff(fr.phase(t))

    # -- noise helpers (verified convention: peak phasors, E|n|^2 = 2kT/h) --
    def noise_var(self, T):
        return 2.0 * K_BOLTZMANN * T / self.h

    def cgauss(self, shape, var=1.0):
        return np.sqrt(var / 2.0) * (self.rng.standard_normal(shape) + 1j * self.rng.standard_normal(shape))

    def correlated_noise(self, C, n):
        """n samples of complex Gaussian vectors with covariance C (PSD, possibly singular)."""
        w, V = np.linalg.eigh(C)
        w = np.clip(w, 0.0, None)
        L = V * np.sqrt(w)
        z = self.cgauss((n, C.shape[0]))
        return z @ L.T


# ---------------------------------------------------------------- block base
class Block:
    TYPE = "block"
    CATEGORY = "misc"
    DESCRIPTION = ""
    PORTS: list[str] = []
    PARAMS: list[Param] = []
    # Optional schematic symbol for the UI (None -> built-in RF symbol or a generic box).
    # {"body": [svg path, ...], "ports": {name: [[ox, oy], [ix, iy]]}, "text": {"s": "Γ", "x": 0, "y": 0}}
    # Coordinates in a ~60 x 52 cell centred on (0, 0); outer port points at x = ±30 (left/right)
    # or y = ±30 (top/bottom), inner points where the lead meets the body.
    SYMBOL: dict | None = None

    has_nonlinear = False          # contributes f(a)
    feedthrough_constant = True    # D_eff independent of n

    def __init__(self, name: str, **params):
        self.name = name
        known = {p.name: p for p in self.all_params()}
        unknown = set(params) - set(known)
        if unknown:
            raise ValueError(f"{self.TYPE} '{name}': unknown parameter(s) {sorted(unknown)}")
        try:
            self.p = {k: coerce(par, params.get(k)) for k, par in known.items()}
        except (TypeError, ValueError) as e:
            raise ValueError(f"{self.TYPE} '{name}': {e}") from None
        self.ctx: SimContext | None = None
        self.connected: set | None = None   # connected port names, set by the simulator before setup()

    # ---- schema
    @classmethod
    def all_params(cls):
        return [Param("frame", "str", "main", help="carrier frame of the block ports")] + list(cls.PARAMS)

    @classmethod
    def schema(cls):
        return {
            "type": cls.TYPE,
            "category": cls.CATEGORY,
            "description": cls.DESCRIPTION,
            "ports": cls.ports_static(),
            "params": [p.to_dict() for p in cls.all_params()],
            "symbol": cls.SYMBOL,
        }

    @classmethod
    def ports_static(cls):
        return list(cls.PORTS)

    @property
    def ports(self):
        return list(self.PORTS)

    def port_frame(self, port: str) -> str:
        return self.p["frame"]

    @property
    def n_ports(self):
        return len(self.ports)

    def to_dict(self):
        return {"id": self.name, "type": self.TYPE, "params": self.p}

    # ---- simulation interface
    def setup(self, ctx: SimContext):
        self.ctx = ctx

    def size(self):
        return self.n_ports * self.ctx.Z

    def idx(self, port: int, zone: int):
        return port * self.ctx.Z + zone

    def feedthrough(self, n: int) -> np.ndarray:
        return np.zeros((self.size(), self.size()), complex)

    def history(self, n: int) -> np.ndarray:
        return np.zeros(self.size(), complex)

    def nonlinear(self, n: int, a: np.ndarray) -> np.ndarray:
        """a: (B, size) batch -> (B, size).  Only called if has_nonlinear."""
        return np.zeros_like(a)

    def jacobian(self, n: int, a: np.ndarray) -> np.ndarray:
        """Real Jacobian of f w.r.t. [Re a; Im a]  (2L x 2L), finite differences.
        f is not holomorphic (depends on |a|), so a 2x2 real block per complex
        variable is required (verified)."""
        L = a.size
        eps = 1e-7 * (1.0 + np.max(np.abs(a)))
        batch = np.empty((2 * L + 1, L), complex)
        batch[:] = a
        for i in range(L):
            batch[1 + i, i] += eps
            batch[1 + L + i, i] += 1j * eps
        F = self.nonlinear(n, batch)
        dF = (F[1:] - F[0]) / eps                     # (2L, L)
        J = np.empty((2 * L, 2 * L))
        J[:L, :] = dF.real.T
        J[L:, :] = dF.imag.T
        return J

    def update(self, n: int, a: np.ndarray, b: np.ndarray):
        pass

    # ---- AC (small-signal) interface -- see envsim/ac.py and docs/ac_mode.md
    # Convention: RMS power waves, noise correlation single-sided in W/Hz.
    def ac_setup(self, ctx):
        """Called once per AC run before port indexing (load files, resolve frames ...)."""
        self.actx = ctx

    def s_matrix(self, f, ctx) -> np.ndarray:
        """S(f), shape (F, P, P), at physical frequencies f [Hz], same port order as the
        time-domain model, normalised to the common Z0.  Blocks without an AC model raise."""
        raise ACNotSupportedError(
            f"block type '{self.TYPE}' (id '{self.name}') does not support AC analysis (no s_matrix); "
            f"AC mode is not supported for netlists containing it")

    def ac_temperature(self, ctx) -> float:
        """Block noise temperature: own 'temperature' parameter if set (0 K honoured), else global."""
        T = self.p.get("temperature")
        return float(ctx.temperature) if T is None else float(T)

    def noise_correlation(self, f, ctx) -> np.ndarray:
        """Noise-wave correlation C(f) = E[n n^H] (F, P, P) in W/Hz.  Default: Bosma for passive
        blocks, k T (I - S S^H).  Active blocks must override (no silent fallback).
        Blocks flagged ``noise_passive = False`` (noiseless in the envelope mode) are noiseless here too."""
        if getattr(self, "noise_passive", True) is False:
            return np.zeros((np.size(f), self.n_ports, self.n_ports), complex)
        S = self.s_matrix(f, ctx)
        if S.size and np.linalg.svd(S, compute_uv=False).max() > 1 + 1e-9:
            raise ACNotSupportedError(
                f"block type '{self.TYPE}' (id '{self.name}') is active (|S| > 1) and defines no "
                f"noise_correlation(); Bosma noise is only valid for passive blocks")
        return bosma_correlation(S, self.ac_temperature(ctx))
