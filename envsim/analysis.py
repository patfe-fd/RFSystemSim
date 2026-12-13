"""Post-processing used by the example scripts and the UI (all outputs JSON-friendly)."""
from __future__ import annotations

import numpy as np

from .results import spectrum, range_fft, dbm


def _ds(x, n=2048):
    x = np.asarray(x)
    s = max(1, len(x) // n)
    return x[::s]


def channel_power(f, P_dbm_bins, f1, f2):
    sel = (f >= f1) & (f < f2)
    return dbm(np.sum(10 ** ((P_dbm_bins[sel] - 30) / 10)) * 1.0)


def aclr(x, h, bw, spacing=None):
    """Adjacent-channel leakage ratio (dB) of a complex envelope; Welch-free periodogram."""
    spacing = spacing or bw
    n = x.size
    w = np.hanning(n)
    X = np.fft.fftshift(np.fft.fft(x * w))
    f = np.fft.fftshift(np.fft.fftfreq(n, h))
    p = np.abs(X) ** 2
    main = p[(f >= -bw / 2) & (f < bw / 2)].sum()
    up = p[(f >= spacing - bw / 2) & (f < spacing + bw / 2)].sum()
    lo = p[(f >= -spacing - bw / 2) & (f < -spacing + bw / 2)].sum()
    return {"aclr_upper_db": float(10 * np.log10(up / main)), "aclr_lower_db": float(10 * np.log10(lo / main))}


def amplifier_curves(block, pin_dbm=None):
    pin = np.linspace(-40, 10, 101) if pin_dbm is None else np.asarray(pin_dbm)
    r = np.sqrt(2 * 10 ** ((pin - 30) / 10))
    U = np.zeros((r.size, block.ctx.Z), complex); U[:, 1] = r
    a = np.zeros((r.size, block.size()), complex); a[:, :block.ctx.Z] = U
    b = block.nonlinear(0, a)[:, block.ctx.Z + 1] if block.cn is None else None
    if b is None:
        saved, block.cn = block.cn, None
        b = block.nonlinear(0, a)[:, block.ctx.Z + 1]
        block.cn = saved
    pout = dbm(np.abs(b) ** 2 / 2)
    ph = np.rad2deg(np.unwrap(np.angle(b)))
    ph = np.round(ph - ph[0], 6)
    return {"pin_dbm": pin.tolist(), "pout_dbm": pout.tolist(), "phase_deg": ph.tolist(),
            "gain_db": (pout - pin).tolist()}


INPUT_PORTS = {"in", "rf", "lo", "p", "sum", "tx", "p1"}


def probe_wave(result, ref, zone):
    """'blk.port' or 'blk.port:a' / ':b'.  Default: incident wave a for input-like ports, else b."""
    if ":" in ref:
        ref, kind = ref.split(":")
    else:
        kind = "a" if ref.split(".")[1] in INPUT_PORTS else "b"
    return result.wave(ref, kind, zone), f"{ref}:{kind}"


def analyze(result, netlist: dict):
    """Standard analysis driven by netlist['meta'] (analysis: range_fft | aclr | default)."""
    meta = netlist.get("meta", {})
    out = {"summary": result.summary(), "plots": [], "metrics": {}}
    h = result.h
    N = len(result.t)
    skip = int(N * meta.get("skip_frac", 0.1))
    probes = meta.get("probes") or ([meta["output"]] if "output" in meta else result.ports[:2])
    # time envelopes
    tr = []
    for ref in probes:
        for z in range(result.Z):
            x, lab = probe_wave(result, ref, z)
            if np.max(np.abs(x)) < 1e-15:
                continue
            tr.append({"name": f"{lab} zone {z}", "x": (_ds(result.t) * 1e6).tolist(),
                       "y": _ds(dbm(np.abs(x) ** 2 / 2)).tolist()})
    out["plots"].append({"title": "Envelope power vs time", "xlabel": "t [µs]", "ylabel": "dBm", "traces": tr})
    # spectra
    tr = []
    for ref in probes:
        for z in range(result.Z):
            x, lab = probe_wave(result, ref, z)
            x = x[skip:]
            if np.max(np.abs(x)) < 1e-15:
                continue
            f, P = spectrum(x, h)
            tr.append({"name": f"{lab} zone {z}", "x": (_ds(f) / 1e6).tolist(), "y": _ds(P).tolist()})
    out["plots"].append({"title": "Envelope spectra (offset from k·f_c)", "xlabel": "Δf [MHz]",
                         "ylabel": "dBm/bin (tone-calibrated)", "traces": tr})
    an = meta.get("analysis")
    if an == "range_fft":
        ref = meta.get("output", probes[0])
        fr = [f for f in netlist.get("frames", []) if f.get("kind") == "chirp"][0]
        x = probe_wave(result, ref if ":" in ref else ref + ":b", 0)[0][skip:]
        ref = ref.split(":")[0]
        r, P = range_fft(x, h, fr["slope"])
        sel = r <= meta.get("max_range", 150)
        out["plots"].insert(0, {"title": "Range profile (FFT of complex beat)", "xlabel": "range [m]",
                                "ylabel": "dBm/bin", "traces": [{"name": ref, "x": r[sel].tolist(), "y": P[sel].tolist()}]})
        from scipy.signal import find_peaks
        floor = np.median(P[sel])
        pk, _ = find_peaks(P[sel], height=floor + meta.get("peak_threshold_db", 15), prominence=10, distance=8)
        pk = pk[np.argsort(P[sel][pk])[::-1][:6]]
        out["metrics"]["peaks"] = [{"range_m": round(float(r[sel][i]), 3), "dBm": round(float(P[sel][i]), 1)}
                                   for i in sorted(pk)]
    if an == "aclr":
        bw = meta.get("channel_bw", 10e6)
        for ref in probes:
            x = probe_wave(result, ref, 1)[0][skip:]
            out["metrics"][ref] = aclr(x, h, bw)
    for name, blk in result.sim.c.blocks.items():
        if blk.TYPE == "amplifier":
            out.setdefault("amplifiers", {})[name] = amplifier_curves(blk)
    return out
