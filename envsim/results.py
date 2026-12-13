"""Simulation results + analysis helpers (JSON-friendly for the UI)."""
from __future__ import annotations

import numpy as np

C0 = 299_792_458.0


def dbm(p_w):
    return 10 * np.log10(np.maximum(p_w, 1e-30)) + 30


def window(name, n):
    if name in (None, "rect", "none"):
        return np.ones(n)
    return {"hann": np.hanning, "hamming": np.hamming, "blackman": np.blackman}[name](n)


def spectrum(x, h, win="blackman", nfft=None):
    """Tone-calibrated spectrum of a complex envelope (peak phasors):
    a tone A·e^{j2πft} shows 10log10(|A|^2/2) dBm.  Returns (f_offset, dBm)."""
    x = np.asarray(x)
    n = x.size
    w = window(win, n)
    nfft = nfft or int(2 ** np.ceil(np.log2(n)))
    X = np.fft.fftshift(np.fft.fft(x * w, nfft)) / np.sum(w)
    f = np.fft.fftshift(np.fft.fftfreq(nfft, h))
    return f, dbm(np.abs(X) ** 2 / 2)


def psd(x, h, win="hann"):
    """Noise power spectral density in dBm/Hz (peak-phasor convention)."""
    n = x.size
    w = window(win, n)
    X = np.fft.fftshift(np.fft.fft(x * w))
    f = np.fft.fftshift(np.fft.fftfreq(n, h))
    return f, dbm(np.abs(X) ** 2 / 2 * h / np.sum(w ** 2))


def range_fft(beat, h, slope, win="hann", nfft=None, complex_iq=True):
    """Range profile of a beat signal (one chirp). Returns (range_m, dBm per bin)."""
    n = beat.size
    nfft = nfft or 4 * int(2 ** np.ceil(np.log2(n)))
    w = window(win, n)
    X = np.fft.fft(beat * w, nfft) / np.sum(w)
    f = np.fft.fftfreq(nfft, h)
    sel = f >= 0
    r = f[sel] * C0 / (2 * slope)
    return r, dbm(np.abs(X[sel]) ** 2 / 2)


class Result:
    def __init__(self, sim, A, B, newton_its, runtime):
        self.sim = sim
        self.h = sim.cfg.h
        self.Z = sim.ctx.Z
        self.t = sim.ctx.t
        self.A, self.B = A, B
        self.newton_its = newton_its
        self.runtime = runtime
        self.ports = list(sim.port_index)
        self.warnings = sim.warnings

    def wave(self, ref, kind="b", zone=1):
        i = self.sim.port_index[ref] + zone
        return (self.B if kind == "b" else self.A)[:, i]

    def power_dbm(self, ref, kind="b", zone=1):
        return dbm(np.abs(self.wave(ref, kind, zone)) ** 2 / 2)

    def steady(self, ref, kind="b", zone=1, frac=0.5):
        x = self.wave(ref, kind, zone)
        return np.mean(x[int(len(x) * (1 - frac)):])

    def spectrum(self, ref, kind="b", zone=1, start_frac=0.0, win="blackman"):
        x = self.wave(ref, kind, zone)
        return spectrum(x[int(len(x) * start_frac):], self.h, win)

    # ---- record blocks
    @property
    def records(self):
        """Names of the record blocks in netlist order."""
        return [n for n, b in self.sim.c.blocks.items() if b.TYPE == "record"]

    def record(self, name, direction="forward", zone=1):
        """Wave stored by record block ``name`` at its 'in' port: 'forward' (a_in, towards the
        record point) or 'reverse' (b_in, back towards the source)."""
        blk = self.sim.c.blocks.get(name)
        if blk is None or blk.TYPE != "record":
            raise KeyError(f"no record block '{name}' (records: {self.records})")
        if direction not in ("forward", "reverse"):
            raise ValueError("direction must be 'forward' or 'reverse'")
        return self.wave(f"{name}.in", "a" if direction == "forward" else "b", zone)

    def record_voltage(self, name, zone=1):
        """Node voltage at record block ``name`` (peak phasor, volts): √Z0 · (a_in + b_in)."""
        blk = self.sim.c.blocks[name]
        return np.sqrt(blk.p["z0"]) * (self.record(name, "forward", zone) + self.record(name, "reverse", zone))

    def summary(self):
        return {"runtime_s": round(self.runtime, 3), "steps": int(len(self.t)), "h": self.h,
                "zones": self.Z, "ports": len(self.ports), "records": self.records,
                "newton_mean_its": float(np.mean(self.newton_its)) if self.newton_its.any() else 0.0,
                "newton_max_its": int(self.newton_its.max()), "warnings": self.warnings}

    def to_dict(self, probes=None, max_points=1500, spectra=True, start_frac=0.1):
        """Compact JSON for the UI: per probe and zone, power vs time, I/Q, spectrum."""
        probes = probes or self.ports
        N = len(self.t)
        step = max(1, N // max_points)
        out = {"summary": self.summary(), "t": self.t[::step].tolist(), "probes": {}}
        for ref in probes:
            zones = {}
            for kind in ("b", "a"):
                for z in range(self.Z):
                    x = self.wave(ref, kind, z)
                    if not np.any(np.abs(x) > 1e-15):
                        continue
                    d = {"re": x[::step].real.tolist(), "im": x[::step].imag.tolist(),
                         "p_dbm": dbm(np.abs(x[::step]) ** 2 / 2).tolist(),
                         "p_avg_dbm": float(dbm(np.mean(np.abs(x[int(N * start_frac):]) ** 2) / 2))}
                    if spectra:
                        f, P = spectrum(x[int(N * start_frac):], self.h)
                        sel = slice(None, None, max(1, len(f) // 2048))
                        d["spec_f"] = f[sel].tolist(); d["spec_dbm"] = P[sel].tolist()
                    zones[f"{kind}{z}"] = d
            out["probes"][ref] = zones
        return out
