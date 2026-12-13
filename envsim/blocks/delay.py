"""Explicit delays (Section 4.5): lines, cables, radar channel / point targets.

    y_k(t) = x_k(t - tau) * exp(j k [phi(t - tau) - phi(t)])

with cubic Lagrange interpolation of the (smooth) envelope.  A delay >= h
breaks algebraic loops: the block has no feedthrough (except when tau < 2h,
then the interpolation weight of the current sample is a feedthrough term).
"""
from __future__ import annotations

import json
import numpy as np

from .base import Block, Param

C0 = 299_792_458.0


def lagrange_nodes(s, n):
    """Nodes (4,) and weights (4,) for reading position s (in samples) at step n (causal)."""
    j_hi = min(int(np.floor(s)) + 2, n)
    nodes = np.arange(j_hi - 3, j_hi + 1)
    w = np.ones(4)
    for i in range(4):
        for m in range(4):
            if m != i:
                w[i] *= (s - nodes[m]) / (nodes[i] - nodes[m])
    return nodes, w


class _DelayPaths(Block):
    """Common machinery: a set of paths (src_port, dst_port, gain, tau(t))."""
    feedthrough_constant = False

    def paths(self):
        """list of dicts: src, dst, gain (complex), tau0, vel (tau(t) = tau0 + vel_tau * t)."""
        raise NotImplementedError

    def reflections(self):
        return np.zeros(self.n_ports, complex)

    def setup(self, ctx):
        super().setup(ctx)
        self.fr = ctx.frame(self.p["frame"])
        self._paths = self.paths()
        N, Z, h = ctx.n_steps, ctx.Z, ctx.h
        self.hist = np.zeros((N + 4, self.n_ports, Z), complex)   # rows < 0 map to zero padding at the end
        n = np.arange(N)
        t = n * h
        zones = np.arange(Z)
        self.pre = []
        any_ft = False
        varying_ft = False
        for path in self._paths:
            tau = path["tau0"] + path.get("dtau", 0.0) * t
            if np.any(tau < 0):
                raise ValueError(f"{self.name}: negative delay")
            s = n - tau / h
            j_hi = np.minimum(np.floor(s).astype(int) + 2, n)
            nodes = j_hi[:, None] + np.arange(-3, 1)[None, :]          # (N, 4)
            w = np.ones((N, 4))
            for i in range(4):
                for m in range(4):
                    if m != i:
                        w[:, i] *= (s - nodes[:, m]) / (nodes[:, i] - nodes[:, m])
            if self.fr.is_baseband:
                rot = np.ones((N, Z), complex)
            else:
                dph = self.fr.phase(t - tau) - self.fr.phase(t)
                rot = np.exp(1j * np.outer(dph, zones))
            g = rot * path["gain"]                                        # (N, Z)
            ft = nodes[:, -1] == n
            wf = np.where(ft, w[:, -1], 0.0)
            w_hist = np.where(ft[:, None] & (np.arange(4) == 3)[None, :], 0.0, w)
            nodes_h = np.where(nodes < 0, N, nodes)                       # index N.. = zero rows
            if ft.any():
                any_ft = True
                gf = wf[:, None] * g
                if not np.allclose(gf, gf[0]):
                    varying_ft = True
            else:
                gf = None
            self.pre.append((path["src"], path["dst"], nodes_h, w_hist, g, gf))
        self.feedthrough_constant = not varying_ft
        self._D0 = None
        # thermal noise of the lossy medium: each output emits (2kT/h)(1 - sum|g|^2 - |Γ|^2)
        self.noise = None
        if ctx.noise and not self.fr.is_baseband:
            gsum = np.zeros(self.n_ports)
            for path in self._paths:
                gsum[path["dst"]] += abs(path["gain"]) ** 2
            var = ctx.noise_var(ctx.temperature) * np.clip(1 - gsum - np.abs(self.reflections()) ** 2, 0, None)
            self.noise = ctx.cgauss((N, self.n_ports)) * np.sqrt(var)

    # ---- AC: S(f) = diag(Γ) + sum over paths gain * exp(-j 2 pi f tau0)  (Doppler / dtau ignored)
    def ac_setup(self, ctx):
        super().ac_setup(ctx)
        self.fr = ctx.frame(self.p["frame"])

    def s_matrix(self, f, ctx):
        f = np.atleast_1d(np.asarray(f, float))
        S = np.zeros((f.size, self.n_ports, self.n_ports), complex)
        idx = np.arange(self.n_ports)
        S[:, idx, idx] = self.reflections()
        for path in self.paths():
            S[:, path["dst"], path["src"]] += path["gain"] * np.exp(-2j * np.pi * f * path["tau0"])
        return S          # noise: Bosma at the global temperature (passive medium), Block default

    def feedthrough(self, n):
        if self.feedthrough_constant and self._D0 is not None:
            return self._D0
        Z = self.ctx.Z
        D = np.zeros((self.size(), self.size()), complex)
        r = self.reflections()
        for i in range(self.n_ports):
            D[i * Z:(i + 1) * Z, i * Z:(i + 1) * Z] = np.eye(Z) * r[i]
        for src, dst, _, _, _, gf in self.pre:
            if gf is not None:
                for k in range(Z):
                    D[dst * Z + k, src * Z + k] += gf[n, k]
        if self.feedthrough_constant:
            self._D0 = D
        return D

    def history(self, n):
        Z = self.ctx.Z
        out = np.zeros((self.n_ports, Z), complex)
        for src, dst, nodes, w, g, _ in self.pre:
            out[dst] += g[n] * (w[n] @ self.hist[nodes[n], src])
        if self.noise is not None:
            out[:, 1] += self.noise[n]
        return out.reshape(-1)

    def update(self, n, a, b):
        self.hist[n] = a.reshape(self.n_ports, self.ctx.Z)


class DelayLine(_DelayPaths):
    TYPE = "delay_line"
    CATEGORY = "linear"
    DESCRIPTION = "Matched transmission line / cable: explicit delay with loss (both directions)."
    PORTS = ["in", "out"]
    PARAMS = [Param("tau", "float", 1e-9, "s", "propagation delay"),
              Param("loss_db", "float", 0.0, "dB")]

    def paths(self):
        g = 10 ** (-self.p["loss_db"] / 20)
        return [dict(src=0, dst=1, gain=g, tau0=self.p["tau"]),
                dict(src=1, dst=0, gain=g, tau0=self.p["tau"])]


class RadarChannel(_DelayPaths):
    TYPE = "radar_channel"
    CATEGORY = "channel"
    DESCRIPTION = ("TX antenna port → point targets (radar equation, range/velocity) + direct TX→RX "
                   "coupling → RX antenna port.  Antenna port reflections as constant Γ.")
    PORTS = ["tx", "rx"]
    PARAMS = [Param("targets", "json", [{"range_m": 20.0, "velocity_mps": 0.0, "rcs_dbsm": 10.0}],
                    help="list of {range_m, velocity_mps, rcs_dbsm}"),
              Param("gain_tx_dbi", "float", 15.0, "dBi"),
              Param("gain_rx_dbi", "float", 15.0, "dBi"),
              Param("coupling_db", "float", -40.0, "dB", "direct TX→RX antenna coupling (≤ -200 = off)"),
              Param("coupling_delay", "float", 50e-12, "s"),
              Param("gamma_tx", "float", 0.0, "", "|Γ| of TX antenna"),
              Param("gamma_rx", "float", 0.0, "", "|Γ| of RX antenna")]

    def reflections(self):
        return np.array([self.p["gamma_tx"], self.p["gamma_rx"]], complex)

    def paths(self):
        tg = self.p["targets"]
        if isinstance(tg, str):
            tg = json.loads(tg)
        lam = C0 / self.fr.f0 if self.fr.f0 > 0 else 1.0
        gt = 10 ** (self.p["gain_tx_dbi"] / 10)
        gr = 10 ** (self.p["gain_rx_dbi"] / 10)
        out = []
        for t in tg:
            R = float(t["range_m"])
            sigma = 10 ** (float(t.get("rcs_dbsm", 0.0)) / 10)
            amp = np.sqrt(gt * gr * lam ** 2 * sigma / ((4 * np.pi) ** 3 * R ** 4))
            out.append(dict(src=0, dst=1, gain=amp, tau0=2 * R / C0,
                            dtau=2 * float(t.get("velocity_mps", 0.0)) / C0))
        c = self.p["coupling_db"]
        if c is not None and np.isfinite(c) and c > -200:
            out.append(dict(src=0, dst=1, gain=10 ** (c / 20), tau0=self.p["coupling_delay"]))
        return out
