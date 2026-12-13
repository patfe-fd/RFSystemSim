"""AC (small-signal) analysis: linear frequency sweep of the same netlist, with noise.

Spectral convention (AC mode)
-----------------------------
* Waves are **RMS power waves** in sqrt(W): power = |a|^2.
* Noise waves are described by their **single-sided** correlation matrix
  C(f) = E[n n^H] per Hz, in **W/Hz**.  A matched load at temperature T emits kT;
  passive blocks follow Bosma, C = k T (I - S S^H).
* Envelope (transient) mode uses peak phasors and per-sample variance E|n|^2 = 2kT/h.
  A wave with flat AC PSD N over the envelope band (bandwidth 1/h) therefore has
  envelope-mode variance E|b|^2 = 2 N / h  (average power E|b|^2/2 = N / h).

Solver (per frequency, vectorised over the sweep):
    b = S a + n,   a = Gamma b + s   =>   (I - Gamma S) a = s + Gamma n

See docs/ac_mode.md for the port designation, the S-parameter / NF definitions and the JSON schema.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import time
import numpy as np

from .blocks.base import ACNotSupportedError, K_BOLTZMANN, T0, bosma_correlation
from .circuit import Circuit

__all__ = ["AC_SIM_SCHEMA", "ACConfig", "ACContext", "ACAnalysis", "ACResult", "ACNotSupportedError", "run_ac", "analyze_ac"]


# ---------------------------------------------------------------- config / context
AC_SIM_SCHEMA = [
    {"name": "mode", "type": "choice", "choices": ["transient", "ac"], "default": "transient",
     "help": "analysis; missing = transient (envelope)"},
    {"name": "f_start", "type": "float", "unit": "Hz", "help": "sweep start"},
    {"name": "f_stop", "type": "float", "unit": "Hz", "help": "sweep stop"},
    {"name": "n_points", "type": "int", "default": 201},
    {"name": "sweep", "type": "choice", "choices": ["lin", "log"], "default": "lin"},
    {"name": "freqs", "type": "list", "unit": "Hz", "help": "explicit frequencies (replaces f_start/f_stop/n_points)"},
    {"name": "noise", "type": "bool", "default": False, "help": "AC noise analysis (PSD, NF)"},
    {"name": "ports", "type": "list",
     "help": "external ports: ids of one-port source/termination blocks or unconnected 'blk.port' "
             "(empty: source/termination blocks with a 'port' number, in port order; else all of them)"},
    {"name": "nf_ports", "type": "list", "help": "[input, output] for nf_db (default: first, last port)"},
    {"name": "temperature", "type": "float", "default": T0, "unit": "K"},
    {"name": "z0", "type": "float", "default": 50.0, "unit": "Ω", "help": "reference impedance of the S-parameters"},
]


@dataclass
class ACConfig:
    f_start: float | None = None
    f_stop: float | None = None
    n_points: int = 201
    sweep: str = "lin"                       # lin | log
    freqs: list | None = None                # explicit frequency list [Hz]
    noise: bool = False
    ports: list | None = None                # port designators (block id of a one-port, or unconnected 'blk.port')
    nf_ports: list | None = None             # [input, output] for nf_db (default: first and last port)
    temperature: float = T0
    z0: float = 50.0

    @classmethod
    def from_dict(cls, d):
        d = dict(d or {})
        # null values (e.g. a cleared UI field) mean "default"
        cfg = cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__ and v is not None
                     and not (k in ("freqs", "ports", "nf_ports") and v == [])})
        try:
            cfg.temperature = float(cfg.temperature)
            cfg.z0 = float(cfg.z0)
            cfg.n_points = int(cfg.n_points)
        except (TypeError, ValueError) as e:
            raise ValueError(f"AC sim section: {e}") from None
        if cfg.temperature < 0 or cfg.z0 <= 0:
            raise ValueError("AC sim section: temperature must be >= 0 K and z0 > 0")
        if cfg.nf_ports is not None and (not isinstance(cfg.nf_ports, (list, tuple)) or len(cfg.nf_ports) != 2):
            raise ValueError("AC sim section: nf_ports must be a list [input, output]")
        return cfg

    def frequencies(self):
        if self.freqs is not None:
            f = np.atleast_1d(np.asarray(self.freqs, float))
        else:
            if self.f_start is None or self.f_stop is None:
                raise ValueError("AC sweep needs 'freqs' or 'f_start' and 'f_stop'")
            n = int(self.n_points)
            if n < 1:
                raise ValueError("n_points must be >= 1")
            if self.sweep == "lin":
                f = np.linspace(float(self.f_start), float(self.f_stop), n)
            elif self.sweep == "log":
                if self.f_start <= 0 or self.f_stop <= 0:
                    raise ValueError("log sweep needs f_start > 0 and f_stop > 0")
                f = np.geomspace(float(self.f_start), float(self.f_stop), n)
            else:
                raise ValueError(f"sweep must be 'lin' or 'log', not '{self.sweep}'")
        if f.ndim != 1 or f.size == 0 or not np.all(np.isfinite(f)) or np.any(f < 0):
            raise ValueError("AC frequencies must be a non-empty list of finite values >= 0")
        return np.unique(f)            # ascending, without duplicates (skrf export needs monotonic f)


@dataclass
class ACContext:
    frames: dict
    temperature: float = T0
    z0: float = 50.0
    f: np.ndarray = field(default_factory=lambda: np.zeros(0))
    warnings: list = field(default_factory=list)      # blocks report degenerate AC models here

    def frame(self, name):
        try:
            return self.frames[name]
        except KeyError:
            raise KeyError(f"unknown frame '{name}' (defined: {list(self.frames)})") from None


def _solve(A, B):
    """Batched solve A X = B for (F, M, M) A and (F, M, R) or (M, R) B."""
    if B.ndim == 2:
        B = np.broadcast_to(B, (A.shape[0],) + B.shape)
    return np.linalg.solve(A, B)


PORT_BLOCK_TYPES = ("source", "termination")


def renormalize_power_waves(S, z_old, z_new):
    """Renormalise S (F, P, P) from real reference impedances z_old (F, P) to complex
    reference impedances z_new (F, P) with the power-wave definition (Kurokawa):

        a = (V + Z I) / (2 sqrt(Re Z)),   b = (V - Z* I) / (2 sqrt(Re Z))

    With b = S a in the old reference:  a' = F P a,  b' = F Q a, where
        P = diag(z_old + z_new) + diag(z_old - z_new) S
        Q = diag(z_old - z_new*) + diag(z_old + z_new*) S
    (z_old real), so S' = F Q P^-1 F^-1 with F = diag(1 / sqrt(Re z_new)) (common factors cancel).
    Needs Re z_new > 0 and finite z_new."""
    S = np.asarray(S, complex)
    zo = np.asarray(z_old, complex)
    zn = np.asarray(z_new, complex)
    Pm = np.eye(S.shape[-1]) * (zo + zn)[..., None, :] + (zo - zn)[..., :, None] * S
    Qm = np.eye(S.shape[-1]) * (zo - zn.conj())[..., None, :] + (zo + zn.conj())[..., :, None] * S
    X = np.swapaxes(np.linalg.solve(np.swapaxes(Pm, -1, -2), np.swapaxes(Qm, -1, -2)), -1, -2)   # Q P^-1
    sq = np.sqrt(zn.real / zo.real)
    return X * (1.0 / sq)[..., :, None] * sq[..., None, :]


# ---------------------------------------------------------------- analysis
class ACAnalysis:
    def __init__(self, circuit: Circuit, config: ACConfig):
        self.c = circuit
        self.cfg = config
        for b in circuit.blocks.values():          # blocks known to lack an AC model: fail early, clearly
            if getattr(b, "AC_SUPPORTED", True) is False:
                b.s_matrix(np.zeros(1), None)
        self.warnings = circuit.validate()

    # -------------------------------------------------------------- setup
    def _setup(self):
        cfg = self.cfg
        self.f = cfg.frequencies()
        self.ctx = ACContext(frames=self.c.frames, temperature=float(cfg.temperature), z0=float(cfg.z0), f=self.f)
        self.blocks = list(self.c.blocks.values())
        used = {p for c in self.c.connections for p in c}
        for b in self.blocks:
            b.connected = {port for port in b.ports if f"{b.name}.{port}" in used}
            b.ac_setup(self.ctx)
        self.ctx.warnings = self.warnings
        off = 0
        self.slices = {}
        self.port_index = {}
        for b in self.blocks:
            self.slices[b.name] = slice(off, off + b.n_ports)
            for i, port in enumerate(b.ports):
                self.port_index[f"{b.name}.{port}"] = off + i
            off += b.n_ports
        M = self.M = off
        partner = -np.ones(M, int)
        for p1, p2 in self.c.connections:
            i1, i2 = self.port_index[p1], self.port_index[p2]
            partner[i1], partner[i2] = i2, i1
        self.partner = partner
        self.G = np.zeros((M, M))
        con = partner >= 0
        self.G[np.flatnonzero(con), partner[con]] = 1.0
        # block S-matrices, stacked block-diagonally
        F = self.f.size
        S = np.zeros((F, M, M), complex)
        for b in self.blocks:
            s = self.slices[b.name]
            Sb = np.asarray(b.s_matrix(self.f, self.ctx), complex)
            if Sb.shape != (F, b.n_ports, b.n_ports):
                raise ValueError(f"{b.TYPE} '{b.name}': s_matrix returned shape {Sb.shape}, "
                                 f"expected {(F, b.n_ports, b.n_ports)}")
            S[:, s, s] = Sb
        self.S = S
        self._resolve_ports()

    def _resolve_ports(self):
        """Port order: explicit sim.ports > numbered source/termination blocks (port order) >
        all one-port source/termination blocks (legacy default)."""
        names = self.cfg.ports
        numbered = [b for b in self.blocks if b.TYPE in PORT_BLOCK_TYPES and b.p.get("port") is not None]
        if names:
            if numbered:
                self.warnings.append("sim.ports given: the 'port' numbers of " +
                                     ", ".join(f"'{b.name}'" for b in numbered) + " are ignored")
        elif numbered:
            by_num = {}
            for b in numbered:
                by_num.setdefault(int(b.p["port"]), []).append(b.name)
            dup = {n: v for n, v in by_num.items() if len(v) > 1}
            if dup:
                raise ValueError("duplicate AC port number(s): " +
                                 "; ".join(f"port {n} on blocks {', '.join(repr(x) for x in v)}" for n, v in sorted(dup.items())))
            names = [by_num[n][0] for n in sorted(by_num)]
        else:
            names = [b.name for b in self.blocks if b.TYPE in PORT_BLOCK_TYPES and b.n_ports == 1]
        if not names:
            raise ValueError("AC analysis needs ports: set 'port' numbers on source/termination blocks, "
                             "or list one-port source/termination block ids or unconnected 'blk.port' in sim.ports")
        self.ports = []
        for nm in names:
            if "." in nm:
                if nm not in self.port_index:
                    raise ValueError(f"AC port '{nm}': no such block port")
                q = self.port_index[nm]
                if self.partner[q] >= 0:
                    raise ValueError(f"AC port '{nm}' is connected; use the id of a one-port source/termination "
                                     f"block or an unconnected port")
                self.ports.append({"name": nm, "block": None, "x": None, "q": q})
            else:
                if nm not in self.c.blocks:
                    raise ValueError(f"AC port '{nm}': unknown block id")
                b = self.c.blocks[nm]
                if b.n_ports != 1:
                    hint = (" (a record block is a pure thru: connect a 'termination' block to record.out and "
                            "use that as the port)" if b.TYPE == "record" else "")
                    raise ValueError(f"AC port '{nm}': block type '{b.TYPE}' is not a one-port "
                                     f"(use a source/termination block or an unconnected 'blk.port'){hint}")
                x = self.slices[nm].start
                if self.partner[x] < 0:
                    raise ValueError(f"AC port block '{nm}' is not connected to the network")
                self.ports.append({"name": nm, "block": nm, "x": x, "q": int(self.partner[x])})
        if len({p["name"] for p in self.ports}) != len(self.ports):
            raise ValueError("duplicate AC port")
        self._port_impedances()

    def _port_impedances(self):
        """Reference impedance Z_p(f) of every port: the port block's own impedance; legacy
        'gamma'-mode blocks and dangling 'blk.port' ports are referred to the common Z0."""
        z0, F = self.ctx.z0, self.f.size
        Zp = np.full((F, len(self.ports)), z0, complex)
        self.port_labels = []
        for i, p in enumerate(self.ports):
            b = self.c.blocks[p["block"]] if p["block"] else None
            imp = getattr(b, "imp", None)
            if imp is None or imp.mode == "gamma":
                g = 0 if imp is None else imp.g0
                self.port_labels.append(f"Z0 = {z0:g} Ω" + (" (Γ port)" if g != 0 else ""))
                continue
            if imp.mode in ("open", "short"):
                raise ValueError(f"AC port '{p['name']}': an {imp.mode} ({'Z = ∞' if imp.mode == 'open' else 'Z = 0'}) "
                                 f"cannot be an S-parameter reference impedance")
            bb = self.ctx.frame(b.p["frame"]).is_baseband
            z = imp.z(np.zeros(F) if bb else self.f, z0)
            bad = ~np.isfinite(z) | (z.real <= 0)
            if bad.any():
                fb = self.f[bad]
                raise ValueError(f"AC port '{p['name']}' ({b.TYPE} '{b.name}', {imp.summary()}): reference impedance "
                                 f"needs finite Z with Re Z > 0 (power waves); violated at {fb.size} frequencies, "
                                 f"e.g. {fb[0]:.6g} Hz (Z = {z[bad][0]:.4g} Ω)")
            Zp[:, i] = z
            self.port_labels.append(imp.summary())
        self.z_ports = Zp

    # -------------------------------------------------------------- network S-parameters
    def _network_s(self):
        """Network S-parameters at the designated ports, referred to each port's own impedance:
        first computed in the common Z0 with the port blocks in place with S = 0 (matched Z0
        reference ports, their own Γ does not enter), then renormalised (power waves, Kurokawa)
        to Z_p(f) (``z_ports``; Z0 for 'gamma'-mode blocks and dangling ports).  Port j is
        driven by a unit wave emitted by its port block (or injected into a dangling port);
        S_ij is the wave delivered to port i (incident on its port block / leaving the dangling port)."""
        M, P = self.M, len(self.ports)
        S0 = self.S.copy()
        for p in self.ports:
            if p["x"] is not None:
                S0[:, p["x"], :] = S0[:, :, p["x"]] = 0.0
        rhs = np.zeros((M, P))
        for j, p in enumerate(self.ports):
            if p["x"] is not None:
                rhs[:, j] = self.G[:, p["x"]]          # emitted wave n_x enters the network via Γ
            else:
                rhs[p["q"], j] = 1.0                   # incident wave injected at the dangling port
        A = _solve(np.eye(M) - self.G @ S0, rhs)       # (F, M, P)
        out = np.empty((self.f.size, P, P), complex)
        for i, p in enumerate(self.ports):
            if p["x"] is not None:
                out[:, i, :] = A[:, p["x"], :]
            else:
                out[:, i, :] = np.einsum("fm,fmp->fp", S0[:, p["q"], :], A)
        self.s_z0 = out
        if np.any(self.z_ports != self.ctx.z0):          # per-port references: power-wave renormalisation
            out = renormalize_power_waves(out, np.full(self.z_ports.shape, self.ctx.z0), self.z_ports)
        return out

    # -------------------------------------------------------------- actual circuit
    def _circuit_solve(self):
        M = self.M
        self.Tinv = _solve(np.eye(M) - self.G @ self.S, np.eye(M))     # (F, M, M): a = Tinv (s + G n)
        self.TG = self.Tinv @ self.G                                   # a per unit noise wave n
        # output rows w.r.t. n for each designated port (wave delivered to the port)
        rows = []
        for p in self.ports:
            if p["x"] is not None:
                rows.append(self.TG[:, p["x"], :])                     # a incident on the port block
            else:
                r = np.einsum("fm,fmn->fn", self.S[:, p["q"], :], self.TG)   # b leaving the dangling port
                r[:, p["q"]] += 1.0
                rows.append(r)
        self.R = np.stack(rows, 1)                                     # (F, P, M)

    def _noise(self):
        F, P = self.f.size, len(self.ports)
        self.C = {}
        contrib = {}
        for b in self.blocks:
            s = self.slices[b.name]
            C = np.asarray(b.noise_correlation(self.f, self.ctx), complex)
            if C.shape != (F, b.n_ports, b.n_ports):
                raise ValueError(f"{b.TYPE} '{b.name}': noise_correlation returned shape {C.shape}")
            self.C[b.name] = C
            r = self.R[:, :, s]                                        # (F, P, n)
            contrib[b.name] = np.einsum("fpi,fij,fpj->fp", r, C, r.conj()).real
        self.contrib = contrib
        return sum(contrib.values()) if contrib else np.zeros((F, P))

    def nf_db(self, inp, out):
        """IEEE noise figure between port designators inp -> out (input termination at T0,
        output port block's own noise excluded, actual source mismatch)."""
        names = [p["name"] for p in self.ports]
        if inp not in names or out not in names:
            raise ValueError(f"NF ports must be among the AC ports {names}")
        if inp == out:
            raise ValueError("NF input and output port must differ")
        pi, po = self.ports[names.index(inp)], self.ports[names.index(out)]
        k = names.index(out)
        if pi["x"] is not None:
            blk = self.c.blocks[pi["block"]]
            Sb = self.S[:, pi["x"]:pi["x"] + 1, pi["x"]:pi["x"] + 1]
            if np.abs(Sb).max() > 1 + 1e-9:
                raise ValueError(f"NF input port block '{blk.name}' is active")
            r = self.R[:, k, pi["x"]:pi["x"] + 1]
            N_in = np.einsum("fi,fij,fj->f", r, bosma_correlation(Sb, T0), r.conj()).real
        else:                                                          # dangling input: Z0 source at T0 injected at q
            if po["x"] is not None:
                g = self.Tinv[:, po["x"], pi["q"]]
            else:
                g = np.einsum("fm,fm->f", self.S[:, po["q"], :], self.Tinv[:, :, pi["q"]])
            N_in = K_BOLTZMANN * T0 * np.abs(g) ** 2
        N_other = sum(v[:, k] for name, v in self.contrib.items() if name not in (pi["block"], po["block"]))
        with np.errstate(divide="ignore", invalid="ignore"):
            Fn = (N_other + N_in) / N_in
        return 10 * np.log10(np.where(N_in > 0, Fn, np.inf))

    def transfer(self, ref, source, kind="a"):
        """Wave `kind` at port `ref` ('blk.port') of the actual circuit per unit wave emitted by
        `source` (one-port block id or 'blk.port')."""
        if ref not in self.port_index:
            raise ValueError(f"unknown port '{ref}'")
        if "." in source:
            if source not in self.port_index:
                raise ValueError(f"unknown port '{source}'")
            j = self.port_index[source]
        else:
            if source not in self.c.blocks or self.c.blocks[source].n_ports != 1:
                raise ValueError(f"source '{source}' must be a one-port block id or 'blk.port'")
            j = self.slices[source].start
        i = self.port_index[ref]
        # emitted wave of a connected port enters via Γ; at an unconnected port the unit wave is
        # injected as the incident wave a_j (otherwise it would leave into Z0 and excite nothing)
        a = self.TG[:, :, j] if self.partner[j] >= 0 else self.Tinv[:, :, j]
        if kind == "a":
            return a[:, i].copy()
        if kind == "b":
            return np.einsum("fm,fm->f", self.S[:, i, :], a) + (1.0 if (i == j and self.partner[j] >= 0) else 0.0)
        raise ValueError("kind must be 'a' or 'b'")

    # -------------------------------------------------------------- run
    def run(self):
        t0 = time.time()
        self._setup()
        s = self._network_s()
        self._circuit_solve()
        noise_psd = nf = None
        nf_ports = None
        if self.cfg.noise:
            noise_psd = self._noise()
            if self.cfg.nf_ports is not None and len(self.ports) < 2:
                raise ValueError("nf_ports given but fewer than 2 AC ports are defined")
            if len(self.ports) >= 2:
                nf_ports = list(self.cfg.nf_ports or [self.ports[0]["name"], self.ports[-1]["name"]])
                nf = self.nf_db(*nf_ports)
        return ACResult(self, s, noise_psd, nf, nf_ports, time.time() - t0)


# ---------------------------------------------------------------- result
class ACResult:
    mode = "ac"

    def __init__(self, analysis, s, noise_psd, nf_db, nf_ports, runtime):
        self.analysis = analysis
        self.frequency = analysis.f
        self.ports = [p["name"] for p in analysis.ports]
        self.s = s
        self.noise_psd = noise_psd
        self.nf_db = nf_db
        self.nf_ports = nf_ports
        self.z0 = analysis.cfg.z0
        self.z_ports = analysis.z_ports                 # (F, P) reference impedance of each port [Ω]
        self.s_z0 = analysis.s_z0                       # (F, P, P) the same network referred to Z0 everywhere
        self.port_labels = list(analysis.port_labels)
        self.runtime = runtime
        self.warnings = analysis.warnings

    def port(self, name):
        return self.ports.index(name)

    def sij(self, i, j):
        i = self.port(i) if isinstance(i, str) else i
        j = self.port(j) if isinstance(j, str) else j
        return self.s[:, i, j]

    def transfer(self, ref, source, kind="a"):
        return self.analysis.transfer(ref, source, kind)

    def nf_db_between(self, inp, out):
        if self.noise_psd is None:
            raise ValueError("noise analysis was not enabled (sim.noise = false)")
        return self.analysis.nf_db(inp, out)

    def to_network(self, name=None):
        import skrf as rf
        net = rf.Network(frequency=rf.Frequency.from_f(self.frequency, unit="hz"), s=self.s, z0=self.z_ports,
                         s_def="power", name=name or self.analysis.c.name)
        net.port_names = list(self.ports)
        return net

    def summary(self):
        return {"mode": "ac", "runtime_s": round(self.runtime, 4), "points": int(self.frequency.size),
                "ports": self.ports,
                "port_refs": [{"name": n, "label": l} for n, l in zip(self.ports, self.port_labels)],
                "blocks": len(self.analysis.blocks),
                "noise": self.noise_psd is not None, "nf_ports": self.nf_ports, "warnings": self.warnings}

    def to_dict(self):
        return analyze_ac(self)


def _db20(x):
    return 20 * np.log10(np.maximum(np.abs(x), 1e-300))


def analyze_ac(res: ACResult, max_points=2001):
    """JSON-friendly plots for the UI / examples (same plot structure as analysis.analyze)."""
    f = res.frequency
    step = max(1, f.size // max_points)
    fx = (f[::step] / 1e9).tolist()
    P = len(res.ports)
    mag, ph, smith = [], [], []
    for i in range(P):
        for j in range(P):
            sij = res.s[::step, i, j]
            lab = f"S{i + 1}{j + 1}"
            mag.append({"name": lab, "x": fx, "y": _db20(sij).tolist()})
            ph.append({"name": lab, "x": fx, "y": np.rad2deg(np.angle(sij)).tolist()})
        smith.append({"name": f"S{i + 1}{i + 1} ({res.ports[i]})", "x": res.s[::step, i, i].real.tolist(),
                      "y": res.s[::step, i, i].imag.tolist(), "f_ghz": fx})
    ports_txt = ", ".join(f"{k + 1}={n} [{l}]" for k, (n, l) in enumerate(zip(res.ports, res.port_labels)))
    plots = [{"title": f"|S_ij| (ports {ports_txt})", "xlabel": "f [GHz]", "ylabel": "dB", "traces": mag},
             {"title": "Phase of S_ij", "xlabel": "f [GHz]", "ylabel": "deg", "traces": ph}]
    metrics = {}
    if res.noise_psd is not None:
        if res.nf_db is not None:
            nf = res.nf_db[::step]
            plots.append({"title": f"Noise figure {res.nf_ports[0]} → {res.nf_ports[1]} (IEEE, T0 = 290 K)",
                          "xlabel": "f [GHz]", "ylabel": "NF [dB]",
                          "traces": [{"name": "NF", "x": fx, "y": nf.tolist()}]})
            fin = res.nf_db[np.isfinite(res.nf_db)]
            if fin.size:
                metrics["NF"] = {"min_db": float(fin.min()), "max_db": float(fin.max())}
        plots.append({"title": "Output noise PSD at the ports", "xlabel": "f [GHz]", "ylabel": "dBm/Hz",
                      "traces": [{"name": n, "x": fx,
                                  "y": (10 * np.log10(np.maximum(res.noise_psd[::step, k], 1e-300)) + 30).tolist()}
                                 for k, n in enumerate(res.ports)]})
    plots.append({"title": "Smith chart (S_ii, each referred to its port's own Z)", "kind": "smith", "xlabel": "Re", "ylabel": "Im", "traces": smith})
    if P >= 2:
        s21 = _db20(res.s[:, -1, 0])
        metrics[f"S{P}1"] = {"max_db": float(s21.max()), "min_db": float(s21.min())}
    return {"summary": res.summary(), "plots": plots, "metrics": metrics}


# ---------------------------------------------------------------- entry point
def run_ac(netlist: dict):
    """Run the AC small-signal analysis of a JSON-style netlist dict (sim.mode = 'ac' optional)."""
    circ = Circuit.from_dict(netlist)
    cfg = ACConfig.from_dict(netlist.get("sim", {}))
    return ACAnalysis(circ, cfg).run()
