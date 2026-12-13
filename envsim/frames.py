"""Carrier frames (Section 3 of the concept).

A frame defines the carrier phase phi(t) around which the complex envelopes of
all ports in that frame are written:  a(t) = Re{ sum_k a_k(t) exp(j k phi(t)) }.

Kinds
-----
fixed     : f_c(t) = f0
chirp     : sawtooth FMCW,  f_c(t) = f0 + S * t_mod  during the ramp, f0 during idle
baseband  : f_c = 0, signals live in zone 0 only (IF / ADC side)
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import numpy as np

TWO_PI = 2.0 * np.pi


@dataclass
class Frame:
    name: str = "main"
    kind: str = "fixed"          # fixed | chirp | baseband
    f0: float = 77e9             # start / carrier frequency [Hz]
    slope: float = 0.0           # chirp slope S [Hz/s]
    t_ramp: float = np.inf       # ramp duration [s]
    t_rep: float = np.inf        # chirp repetition period [s] (>= t_ramp)

    # ------------------------------------------------------------------ API
    @property
    def is_baseband(self) -> bool:
        return self.kind == "baseband"

    def fc(self, t):
        """Instantaneous carrier frequency f_c(t) [Hz]."""
        t = np.asarray(t, dtype=float)
        if self.kind == "baseband":
            return np.zeros_like(t)
        if self.kind == "fixed" or self.slope == 0.0:
            return np.full_like(t, self.f0)
        tm = self._tmod(t)
        return np.where(tm < self.t_ramp, self.f0 + self.slope * tm, self.f0)

    def phase(self, t):
        """Carrier phase phi(t) = 2 pi int_0^t f_c dt' [rad] (exact, piecewise analytic)."""
        t = np.asarray(t, dtype=float)
        if self.kind == "baseband":
            return np.zeros_like(t)
        base = self.f0 * t
        if self.kind == "fixed" or self.slope == 0.0:
            return TWO_PI * base
        S, Tr = self.slope, self.t_ramp
        if np.isinf(self.t_rep):
            tm = np.clip(t, 0.0, None)
            ramp = 0.5 * S * np.minimum(tm, Tr) ** 2
            return TWO_PI * (base + ramp)
        n_c = np.floor(np.clip(t, 0.0, None) / self.t_rep)
        tm = self._tmod(t)
        ramp = n_c * 0.5 * S * Tr ** 2 + 0.5 * S * np.minimum(tm, Tr) ** 2
        return TWO_PI * (base + ramp)

    def _tmod(self, t):
        t = np.clip(t, 0.0, None)
        if np.isinf(self.t_rep):
            return t
        return np.mod(t, self.t_rep)

    def to_dict(self):
        d = asdict(self)
        for key in ("t_ramp", "t_rep"):
            if np.isinf(d[key]):
                d[key] = None
        return d

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        for key in ("t_ramp", "t_rep"):
            if d.get(key) is None:
                d[key] = np.inf
        if np.isfinite(d.get("t_rep", np.inf)) and np.isinf(d.get("t_ramp", np.inf)):
            d["t_ramp"] = d["t_rep"]
        return cls(**d)


BASEBAND = Frame(name="bb", kind="baseband", f0=0.0)


FRAME_SCHEMA = [
    {"name": "name", "type": "str", "default": "main"},
    {"name": "kind", "type": "choice", "choices": ["fixed", "chirp", "baseband"], "default": "fixed"},
    {"name": "f0", "type": "float", "default": 77e9, "unit": "Hz"},
    {"name": "slope", "type": "float", "default": 0.0, "unit": "Hz/s"},
    {"name": "t_ramp", "type": "float", "default": None, "unit": "s"},
    {"name": "t_rep", "type": "float", "default": None, "unit": "s"},
]
