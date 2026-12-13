"""Signal sources (one-port generators with internal reflection Γs).

Waves are peak phasors in sqrt(W):  available power = |a|^2 / 2.
"""
from __future__ import annotations

import json
import numpy as np

from dataclasses import replace

from .base import Block, Param
from .impedance import Impedance, impedance_params, IMPEDANCE_KEYS, Z0_DEFAULT


def phase_noise(spec, n, h, rng):
    """Phase-noise samples phi_n[n] from an SSB spec [[f_offset_Hz, dBc/Hz], ...].

    S_phi(f) (one-sided) = 2 * 10^(L/10)   (verified convention).  FFT shaping;
    log-log interpolation, first-segment slope below, flat above the table.
    """
    spec = np.asarray(spec, float)
    if spec.size == 0:
        return np.zeros(n)
    f = np.fft.fftfreq(n, h)
    af = np.abs(f)
    lf, lL = np.log10(spec[:, 0]), spec[:, 1]
    with np.errstate(divide="ignore"):
        x = np.log10(np.where(af > 0, af, 1.0))
    L = np.interp(x, lf, lL)
    if len(lf) > 1:
        slope = (lL[1] - lL[0]) / (lf[1] - lf[0])
        L = np.where(x < lf[0], lL[0] + slope * (x - lf[0]), L)
    S2 = 10 ** (L / 10)                      # two-sided PSD of phi = L(f)
    S2[af == 0] = 0.0
    Zc = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)
    X = Zc * np.sqrt(S2 * n / h)
    x = np.fft.ifft(X)
    return np.sqrt(2) * x.real


def rrc_pulse(beta, sps, span=8):
    t = np.arange(-span * sps, span * sps + 1) / sps
    out = np.empty_like(t)
    for i, ti in enumerate(t):
        if abs(ti) < 1e-12:
            out[i] = 1 - beta + 4 * beta / np.pi
        elif beta > 0 and abs(abs(4 * beta * ti) - 1) < 1e-9:
            out[i] = beta / np.sqrt(2) * ((1 + 2 / np.pi) * np.sin(np.pi / (4 * beta)) +
                                          (1 - 2 / np.pi) * np.cos(np.pi / (4 * beta)))
        else:
            out[i] = (np.sin(np.pi * ti * (1 - beta)) + 4 * beta * ti * np.cos(np.pi * ti * (1 + beta))) / \
                     (np.pi * ti * (1 - (4 * beta * ti) ** 2))
    return out / np.sqrt(np.sum(out ** 2))


class SignalSource(Block):
    """Generator with an internal impedance (same model as the termination block).

    Power convention (as ADS): ``power_dbm`` is the *available* power, i.e. the power delivered
    into a conjugate match of the source impedance.  With source reflection Γs the emitted wave
    b_s therefore has |b_s|²/2 = P_avail (1 - |Γs|²)  (peak phasors), evaluated at the carrier
    plus offset (zone 1; baseband frames: DC value).  The default (matched, Γs = 0) is unchanged.
    An ideal open/short source (|Γs| = 1) has no defined available power -> error unless
    waveform = off.

    Thermal noise: k T (1 - |Γs|²) at the zone centre (white over the envelope band).
    AC: the source is its impedance only (signal ignored); ``port`` marks a numbered AC port."""
    TYPE = "source"
    CATEGORY = "source"
    DESCRIPTION = ("Generator with internal impedance (Γ, R + jX, RLC, ...); power_dbm is the available power. "
                   "Waveforms relative to the frame carrier: CW (offset), "
                   "two-tone, linear FM sweep, 16-QAM (RRC); optional phase noise from an SSB table.")
    PORTS = ["out"]
    PARAMS = [Param("waveform", "choice", "cw", choices=["cw", "two_tone", "sweep", "qam16", "off"]),
              Param("power_dbm", "float", 0.0, "dBm", "CW / per-tone / average power"),
              Param("offset_hz", "float", 0.0, "Hz", "offset from the frame carrier (sweep: start)"),
              Param("phase_deg", "float", 0.0, "deg"),
              Param("spacing_hz", "float", 1e6, "Hz", "two-tone spacing"),
              Param("sweep_stop_hz", "float", 0.0, "Hz", "sweep stop offset"),
              Param("symbol_rate", "float", 10e6, "Bd", "QAM symbol rate"),
              Param("rolloff", "float", 0.35, "", "RRC roll-off"),
              Param("ramp_up", "float", 0.0, "s", "raised-cosine turn-on time (reduces start transients)"),
              Param("phase_noise", "json", [], help="[[f_offset_Hz, dBc/Hz], ...]  e.g. [[1e4,-80],[1e6,-100],[1e7,-130]]"),
              ] + impedance_params() + [
              Param("port", "int", None, "", "AC port number (>= 1; empty = not a numbered port)", min=1),
              Param("temperature", "float", None, "K", "noise temperature of source impedance (empty = global)")]

    def __init__(self, name, **params):
        super().__init__(name, **params)
        self.imp = Impedance(self.p, f"source '{name}'")
        from .linear import check_port_number
        check_port_number(self)
        self._inner = None

    def _gamma_at(self, f, baseband):
        return self.imp.gamma_dc() if baseband else complex(self.imp.gamma(f))

    def setup(self, ctx):
        super().setup(ctx)
        N, h = ctx.n_steps, ctx.h
        t = ctx.t
        A = np.sqrt(2 * 10 ** ((self.p["power_dbm"] - 30) / 10))
        wf = self.p["waveform"]
        fr = ctx.frame(self.p["frame"])
        is_bb = fr.is_baseband
        zone = 0 if is_bb else 1
        g_ref = self._gamma_at(fr.f0 + self.p["offset_hz"], is_bb)       # Γs at carrier + offset
        if wf != "off" and abs(g_ref) >= 1.0:
            raise ValueError(f"source '{self.name}': |Γs| = 1 ({self.imp.mode}) has no defined available power; "
                             f"use waveform 'off' or a lossy source impedance")
        scale = np.sqrt(1.0 - abs(g_ref) ** 2)                         # available power -> emitted wave
        if scale != 1.0:
            A = A * scale
        th = np.deg2rad(self.p["phase_deg"])
        df = self.p["offset_hz"]
        if wf == "cw":
            s = A * np.exp(1j * (2 * np.pi * df * t + th))
        elif wf == "two_tone":
            sp = self.p["spacing_hz"] / 2
            s = A * (np.exp(1j * 2 * np.pi * (df - sp) * t) + np.exp(1j * 2 * np.pi * (df + sp) * t)) * np.exp(1j * th)
        elif wf == "sweep":
            T = N * h
            k = (self.p["sweep_stop_hz"] - df) / T
            s = A * np.exp(1j * (2 * np.pi * (df * t + 0.5 * k * t ** 2) + th))
        elif wf == "qam16":
            sps = max(int(round(1 / (self.p["symbol_rate"] * h))), 2)
            nsym = N // sps + 20
            lv = np.array([-3, -1, 1, 3])
            self.symbols = (lv[ctx.rng.integers(0, 4, nsym)] + 1j * lv[ctx.rng.integers(0, 4, nsym)]) / np.sqrt(10)
            up = np.zeros(nsym * sps, complex)
            up[::sps] = self.symbols
            p = rrc_pulse(self.p["rolloff"], sps)
            bb = np.convolve(up, p)[len(p) // 2: len(p) // 2 + N]
            bb /= np.sqrt(np.mean(np.abs(bb[len(p):]) ** 2) + 1e-300)
            s = A * bb * np.exp(1j * (2 * np.pi * df * t + th))
            self.sps, self.rrc = sps, p
        else:
            s = np.zeros(N, complex)
        pn = self.p["phase_noise"]
        if isinstance(pn, str):
            pn = json.loads(pn) if pn.strip() else []
        if pn:
            self.phi_n = phase_noise(pn, N, h, ctx.rng)
            s = s * np.exp(1j * self.phi_n)
        if self.p["ramp_up"] > 0:
            r = np.clip(t / self.p["ramp_up"], 0, 1)
            s = s * (0.5 - 0.5 * np.cos(np.pi * r))
        self.wave = np.zeros((N, ctx.Z), complex)
        self.wave[:, zone] = s
        if ctx.noise:
            if self.imp.mode == "gamma":
                g = self.p["gamma_mag"]                               # legacy expression (bit-identical)
            else:
                g = abs(self._gamma_at(zone * fr.f0, is_bb))             # zone centre, as LinearBlock
            self.wave[:, zone] += np.sqrt(1 - g ** 2) * ctx.cgauss(N, ctx.noise_var(ctx.temperature if self.p["temperature"] is None else self.p["temperature"]))
        # internal impedance: constant modes -> diagonal Γ (zone 0 real DC value); RLC -> the
        # termination's pole-residue model (noiseless copy, the source noise is added above)
        self._inner = None
        self.feedthrough_constant = True
        if self.imp.is_rational:
            from .linear import Termination
            self._inner = Termination(self.name, frame=self.p["frame"],
                                      **{k: self.p[k] for k in IMPEDANCE_KEYS})
            self._inner.connected = self.connected
            self._inner.setup(replace(ctx, noise=False))
            self.feedthrough_constant = self._inner.feedthrough_constant
        else:
            d = np.full(ctx.Z, complex(self.imp.gamma(0.0)))
            d[0] = self.imp.gamma_dc() if (self.imp.mode != "gamma" or self.p["gamma_phase_deg"]) else d[0]
            self._D = np.diag(d)

    def feedthrough(self, n):
        if self._inner is not None:
            return self._inner.feedthrough(n)
        return self._D

    def update(self, n, a, b):
        if self._inner is not None:
            self._inner.update(n, a, b)

    def s_matrix(self, f, ctx):
        """AC: the source is its internal impedance only (power, waveform, modulation and phase
        noise ignored).  Noise: Bosma k T (1 - |Γs|^2) at the source temperature (Block default)."""
        f = np.atleast_1d(np.asarray(f, float))
        z0 = getattr(ctx, "z0", Z0_DEFAULT)
        if ctx.frame(self.p["frame"]).is_baseband:
            return np.full((f.size, 1, 1), self.imp.gamma_dc(z0), complex)
        return self.imp.gamma(f, z0).reshape(-1, 1, 1)

    def history(self, n):
        if self._inner is not None:
            return self.wave[n] + self._inner.history(n)
        return self.wave[n]
