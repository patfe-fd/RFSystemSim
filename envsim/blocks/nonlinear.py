"""Nonlinear wave amplifier (Section 5.1/5.2).

    b1 = S11 a1 + S12 a2
    b2 = S22 a2 + F_HB( a1 + c_n )          (+ optional AM-PM on zone 1)

F_HB is the per-step mini harmonic balance of a *real, memoryless* passband
nonlinearity F (zones 0..K).  Verified: such an F yields compression, harmonics,
DC and IMD exactly, but **zero AM-PM**; AM-PM is therefore applied as a complex
describing-function rotation of the zone-1 output (concept correction).
c_n: input-referred noise wave, E|c|^2 = 2 k T0 (F-1) / h.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from .base import Block, Param, K_BOLTZMANN, T0


# ---------------------------------------------------------------- shapes (unit small-signal slope)
def _shape(name, p=2.0, coeffs=None):
    if name == "linear":
        return lambda x: x
    if name == "tanh":
        return np.tanh
    if name == "rapp":
        return lambda x: x / (1 + np.abs(x) ** (2 * p)) ** (1 / (2 * p))
    if name == "cubic":                       # x - x^3/3, clipped at its maximum (x=1)
        return lambda x: np.where(np.abs(x) < 1, x - x ** 3 / 3, np.sign(x) * 2 / 3)
    if name == "poly":
        c = np.asarray(coeffs or [1.0], float)  # F(x) = sum c_i x^(i+1)
        return lambda x: sum(ci * x ** (i + 1) for i, ci in enumerate(c))
    raise ValueError(name)


class MiniHB:
    """Zone envelopes (B, Z) -> zone envelopes of F(u) (B, Z) on an N-point fast-time grid."""

    def __init__(self, F, Z, N):
        self.F, self.Z, self.N = F, Z, N
        th = 2 * np.pi * np.arange(N) / N
        k = np.arange(Z)
        self.E = np.exp(1j * np.outer(k, th))                  # (Z, N)
        w = np.full(Z, 2.0 / N); w[0] = 1.0 / N
        self.Einv = (np.conj(self.E) * w[:, None]).T           # (N, Z)

    def __call__(self, U):
        u = (U @ self.E).real                                  # (B, N)
        return self.F(u) @ self.Einv                           # (B, Z)


def describing_gain(F, x):
    """Zone-1 gain of F at input amplitude x (memoryless, real F)."""
    th = 2 * np.pi * np.arange(256) / 256
    return 2 * np.mean(F(x * np.cos(th)) * np.cos(th)) / x


class Amplifier(Block):
    TYPE = "amplifier"
    CATEGORY = "nonlinear"
    DESCRIPTION = ("Unilateral wave amplifier: linear port matches + memoryless passband nonlinearity "
                   "(mini harmonic balance per step) calibrated to gain and output P1dB, optional AM-PM and NF.")
    PORTS = ["in", "out"]
    PARAMS = [Param("gain_db", "float", 20.0, "dB"),
              Param("model", "choice", "rapp", choices=["linear", "tanh", "rapp", "cubic", "poly"]),
              Param("p1db_out_dbm", "float", 10.0, "dBm", "output 1-dB compression point"),
              Param("rapp_p", "float", 2.0, "", "Rapp smoothness"),
              Param("poly_coeffs", "json", [1.0, 0.0, -0.1], help="model 'poly': F(u)=g·Σ c_i u^(i+1), u in √W"),
              Param("am_pm_deg", "float", 0.0, "deg", "AM-PM phase shift at input P1dB"),
              Param("nf_db", "float", 0.0, "dB", "noise figure (0 = noiseless)"),
              Param("s11_db", "float", -20.0, "dB"), Param("s11_deg", "float", 0.0, "deg"),
              Param("s22_db", "float", -20.0, "dB"), Param("s22_deg", "float", 0.0, "deg"),
              Param("s12_db", "float", -60.0, "dB", "reverse isolation"),
              Param("dc_block", "bool", True, help="ignore/zero zone 0 at the core"),
              Param("hb_points", "int", 32, "", "fast-time grid N (>= K(N_NL+1)+1)")]
    has_nonlinear = True

    def setup(self, ctx):
        super().setup(ctx)
        P = self.p
        self.g = 10 ** (P["gain_db"] / 20)
        shape = _shape(P["model"], P["rapp_p"], P["poly_coeffs"] if not isinstance(P["poly_coeffs"], str)
                       else __import__("json").loads(P["poly_coeffs"]))
        if P["model"] in ("linear", "poly"):
            self.A = 1.0
            self.x1 = np.inf
        else:
            target = 10 ** (-1 / 20)
            x1 = brentq(lambda x: describing_gain(shape, x) - target, 1e-3, 20.0)
            p1 = 10 ** ((P["p1db_out_dbm"] - 30) / 10)
            self.A = np.sqrt(2 * p1) / (self.g * x1 * describing_gain(shape, x1))
            self.x1 = x1
        A, g = self.A, self.g
        F = (lambda u: g * shape(u)) if P["model"] == "poly" else (lambda u: g * A * shape(u / A))
        N = max(P["hb_points"], 4 * ctx.Z + 1)
        self.hb = MiniHB(F, ctx.Z, N)
        self.r1 = A * self.x1                         # input amplitude at P1dB
        self.ampm = np.deg2rad(P["am_pm_deg"])
        Z = ctx.Z
        s11 = 10 ** (P["s11_db"] / 20) * np.exp(1j * np.deg2rad(P["s11_deg"]))
        s22 = 10 ** (P["s22_db"] / 20) * np.exp(1j * np.deg2rad(P["s22_deg"]))
        s12 = 10 ** (P["s12_db"] / 20)
        D = np.zeros((2 * Z, 2 * Z), complex)
        for k in range(1, Z):
            D[k, k] = s11; D[k, Z + k] = s12; D[Z + k, Z + k] = s22
        self.D = D
        self.cn = None
        if ctx.noise and P["nf_db"] > 0:
            Fn = 10 ** (P["nf_db"] / 10)
            self.cn = ctx.cgauss(ctx.n_steps, 2 * K_BOLTZMANN * T0 * (Fn - 1) / ctx.h)

    def feedthrough(self, n):
        return self.D

    # ---- AC: small-signal S-matrix; S21 = g F'(0) of the calibrated envelope model
    def small_signal_gain(self):
        """Zone-1 small-signal gain g F'(0): g for linear/tanh/Rapp/cubic (unit-slope shapes),
        g c_1 for 'poly'.  AM-PM vanishes at zero amplitude, compression is ignored."""
        g = 10 ** (self.p["gain_db"] / 20)
        if self.p["model"] == "poly":
            c = self.p["poly_coeffs"]
            c = __import__("json").loads(c) if isinstance(c, str) else c
            c = np.asarray(c or [1.0], float).ravel()        # same fallback as the envelope model
            return g * float(c[0])
        return g

    def s_matrix(self, f, ctx):
        f = np.atleast_1d(np.asarray(f, float))
        S = np.zeros((f.size, 2, 2), complex)
        if ctx.frame(self.p["frame"]).is_baseband:     # envelope model acts on zones >= 1 only
            ctx.warnings.append(f"amplifier '{self.name}' is in a baseband frame: no zone-0 model, S = 0")
            return S
        P = self.p
        S[:, 0, 0] = 10 ** (P["s11_db"] / 20) * np.exp(1j * np.deg2rad(P["s11_deg"]))
        S[:, 0, 1] = 10 ** (P["s12_db"] / 20)
        S[:, 1, 0] = self.small_signal_gain()
        S[:, 1, 1] = 10 ** (P["s22_db"] / 20) * np.exp(1j * np.deg2rad(P["s22_deg"]))
        return S

    def noise_correlation(self, f, ctx):
        """Same model as the envelope mode: input-referred noise wave c (PSD k T0 (F-1)) added to the
        incident wave at the core, so only b2 carries noise: C22 = k T0 (F-1) |S21|^2."""
        C = np.zeros((np.size(f), 2, 2), complex)
        if self.p["nf_db"] > 0:
            S21 = self.s_matrix(f, ctx)[:, 1, 0]
            C[:, 1, 1] = K_BOLTZMANN * T0 * (10 ** (self.p["nf_db"] / 10) - 1) * np.abs(S21) ** 2
        return C

    def nonlinear(self, n, a):
        Z = self.ctx.Z
        U = a[:, :Z].copy()
        if self.p["dc_block"]:
            U[:, 0] = 0
        if self.cn is not None:
            U[:, 1] += self.cn[n]
        W = self.hb(U)
        if self.p["dc_block"]:
            W[:, 0] = 0
        if self.ampm and np.isfinite(self.r1):
            r2 = (np.abs(U[:, 1]) / self.r1) ** 2
            W[:, 1] *= np.exp(1j * 2 * self.ampm * r2 / (1 + r2))
        out = np.zeros_like(a)
        out[:, Z:] = W
        return out

    # analytic helper for the UI / tests: static AM-AM curve
    def amam(self, pin_dbm):
        r = np.sqrt(2 * 10 ** ((np.asarray(pin_dbm) - 30) / 10))
        U = np.zeros((r.size, self.ctx.Z), complex); U[:, 1] = r
        W = self.hb(U)[:, 1]
        return 10 * np.log10(np.abs(W) ** 2 / 2) + 30
