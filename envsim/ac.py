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
     "help": "external ports: ids of one-port source/termination blocks or unconnected 'blk.port'"},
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


def _is_end_record(b):
    """Chain-end record block: acts as a one-port at its 'in' port (index 0 of its slice)."""
    return b.TYPE == "record" and getattr(b, "is_end", False)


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
        names = self.cfg.ports
        if not names:
            names = [b.name for b in self.blocks if (b.TYPE in ("source", "termination") and b.n_ports == 1)
                     or _is_end_record(b)]
        if not names:
            raise ValueError("AC analysis needs 'ports' (one-port source/termination block ids, chain-end record "
                             "blocks or unconnected 'blk.port')")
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
                if b.TYPE == "record" and not _is_end_record(b):
                    raise ValueError(f"AC port '{nm}': record block is a thru here ('out' connected); only a "
                                     f"chain-end record (open 'out') can be an AC port")
                if b.n_ports != 1 and not _is_end_record(b):
                    raise ValueError(f"AC port '{nm}': block type '{b.TYPE}' is not a one-port "
                                     f"(use a source/termination block, a chain-end record or an unconnected 'blk.port')")
                x = self.slices[nm].start
                if self.partner[x] < 0:
                    raise ValueError(f"AC port block '{nm}' is not connected to the network")
                self.ports.append({"name": nm, "block": nm, "x": x, "q": int(self.partner[x])})
        if len({p["name"] for p in self.ports}) != len(self.ports):
            raise ValueError("duplicate AC port")

    # -------------------------------------------------------------- network S-parameters
    def _network_s(self):
        """Network S-parameters referred to Z0 at the designated ports: the port blocks stay in
        place with S = 0 (matched Z0 reference ports, their own Γ does not enter).  Port j is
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
        net = rf.Network(frequency=rf.Frequency.from_f(self.frequency, unit="hz"), s=self.s, z0=self.z0,
                         name=name or self.analysis.c.name)
        net.port_names = list(self.ports)
        return net

    def summary(self):
        return {"mode": "ac", "runtime_s": round(self.runtime, 4), "points": int(self.frequency.size),
                "ports": self.ports, "blocks": len(self.analysis.blocks),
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
    ports_txt = ", ".join(f"{k + 1}={n}" for k, n in enumerate(res.ports))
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
    plots.append({"title": "Smith chart (S_ii)", "kind": "smith", "xlabel": "Re", "ylabel": "Im", "traces": smith})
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
