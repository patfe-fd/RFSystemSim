"""Mixer (Section 5.3) mapping envelopes between carrier frames.

Switching-mixer model (conversion gain independent of LO level above lo_min):

    high-side IF (f_RF > f_LO):  y = g * a_RF * conj(a_LO)/max(|a_LO|, a_min) * e^{j(phi_RF - phi_LO - phi_IF)}
    low-side / baseband IF    :  y = g * conj(a_RF) * a_LO/max(|a_LO|, a_min) * e^{j(phi_LO - phi_RF - phi_IF)}

The conjugate form is used for baseband (homodyne) so that the complex beat of
a target appears at +S*tau (verified: the naive form puts it at -S*tau, i.e.
the IQ output is defined as I - jQ of the naive product).  A real mixer outputs
Re{y}.  g = 10^(conv_gain_db/20) is the voltage conversion gain per channel.
"""
from __future__ import annotations

import numpy as np

from .base import Block, Param, ACNotSupportedError


class Mixer(Block):
    TYPE = "mixer"
    CATEGORY = "nonlinear"
    DESCRIPTION = "Switching mixer between frames (RF, LO → IF), IQ or real output, LO→RF leakage, RF compression."
    PORTS = ["rf", "lo", "if"]
    PARAMS = [Param("rf_frame", "str", "main"), Param("lo_frame", "str", "main"), Param("if_frame", "str", "bb"),
              Param("conv_gain_db", "float", 0.0, "dB"),
              Param("iq", "bool", True, help="complex IQ output (else real)"),
              Param("lo_min_dbm", "float", -10.0, "dBm", "LO starvation level"),
              Param("rf_p1db_in_dbm", "float", 100.0, "dBm", "RF input compression (tanh)"),
              Param("lo_rf_leak_db", "float", -200.0, "dB", "LO leakage out of the RF port"),
              Param("gamma_rf", "float", 0.0), Param("gamma_lo", "float", 0.0), Param("gamma_if", "float", 0.0)]
    has_nonlinear = True
    AC_SUPPORTED = False           # v1: frequency-conversion AC not implemented (s_matrix raises)

    @classmethod
    def all_params(cls):
        return list(cls.PARAMS)

    def port_frame(self, port):
        return {"rf": self.p["rf_frame"], "lo": self.p["lo_frame"], "if": self.p["if_frame"]}[port]

    def setup(self, ctx):
        super().setup(ctx)
        frf, flo, fif = (ctx.frame(self.p[k]) for k in ("rf_frame", "lo_frame", "if_frame"))
        t = ctx.t
        self.high_side = (not fif.is_baseband) and frf.f0 > flo.f0
        if self.high_side:
            self.rot = np.exp(1j * (frf.phase(t) - flo.phase(t) - fif.phase(t)))
        else:
            self.rot = np.exp(1j * (flo.phase(t) - frf.phase(t) - fif.phase(t)))
        self.rot_leak = np.exp(1j * (flo.phase(t) - frf.phase(t)))
        self.zif = 0 if fif.is_baseband else 1
        self.g = 10 ** (self.p["conv_gain_db"] / 20)
        self.amin = np.sqrt(2 * 10 ** ((self.p["lo_min_dbm"] - 30) / 10))
        from scipy.optimize import brentq
        from .nonlinear import describing_gain
        xp = brentq(lambda x: describing_gain(np.tanh, x) - 10 ** (-1 / 20), 1e-3, 20)
        self.r1 = np.sqrt(2 * 10 ** ((self.p["rf_p1db_in_dbm"] - 30) / 10)) / xp
        self.leak = 10 ** (self.p["lo_rf_leak_db"] / 20)
        Z = ctx.Z
        D = np.zeros((3 * Z, 3 * Z), complex)
        for i, gm in enumerate((self.p["gamma_rf"], self.p["gamma_lo"], self.p["gamma_if"])):
            for k in range(Z):
                D[i * Z + k, i * Z + k] = gm
        self.D = D

    def _comp(self, r):
        """Describing-function compression factor of a tanh limiter, 1 dB at rf_p1db_in."""
        x = r / self.r1
        with np.errstate(invalid="ignore", divide="ignore"):
            th = np.linspace(0, 2 * np.pi, 64, endpoint=False)
            dfun = 2 * np.mean(np.tanh(np.multiply.outer(x, np.cos(th))) * np.cos(th), axis=-1)
            return np.where(x > 1e-9, dfun / np.where(x > 1e-9, x, 1), 1.0)

    def feedthrough(self, n):
        return self.D

    def s_matrix(self, f, ctx):
        raise ACNotSupportedError(
            f"mixer '{self.name}': frequency-conversion AC is not yet supported in AC mode (v1); "
            f"analyse the RF and IF sections as separate netlists or use the envelope mode")

    def nonlinear(self, n, a):
        Z = self.ctx.Z
        arf = a[:, 1]
        alo = a[:, Z + 1]
        if self.p["rf_p1db_in_dbm"] < 99:
            arf = arf * self._comp(np.abs(arf))
        lo_unit = alo / np.maximum(np.abs(alo), self.amin)
        if self.high_side:
            y = self.g * arf * np.conj(lo_unit) * self.rot[n]
        else:
            y = self.g * np.conj(arf) * lo_unit * self.rot[n]
        if not self.p["iq"] and self.zif == 0:
            y = y.real.astype(complex)
        out = np.zeros_like(a)
        out[:, 2 * Z + self.zif] = y
        out[:, 1] += self.leak * alo * self.rot_leak[n]
        return out
