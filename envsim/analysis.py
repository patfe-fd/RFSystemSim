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


PROBES_ID = "__probes__"
SHORT = {"forward": "fwd", "reverse": "rev"}
UNIT_OFFSET = {"dBm": 0.0, "dBV": -30.0}      # dBV rms of a peak phasor = 10log10(|v|^2/2)
INPUT_PORTS = {"in", "rf", "lo", "p", "sum", "tx", "p1"}


def probe_wave(result, ref, zone):
    """'blk.port' or 'blk.port:a' / ':b'.  Default: incident wave a for input-like ports, else b."""
    if ":" in ref:
        ref, kind = ref.split(":")
    else:
        kind = "a" if ref.split(".")[1] in INPUT_PORTS else "b"
    return result.wave(ref, kind, zone), f"{ref}:{kind}"


def _time_and_spectra(result, waves, skip, unit="dBm"):
    """waves: list of (label, x_of_zone(z) -> array).  Envelope power vs time and spectra per nonzero zone.
    unit 'dBm' for power waves (√W peak), 'dBV' for voltages (V peak -> dBV rms)."""
    off = UNIT_OFFSET[unit]
    h = result.h
    t_tr, f_tr = [], []
    for lab, get in waves:
        for z in range(result.Z):
            x = get(z)
            if np.max(np.abs(x)) < 1e-15:
                continue
            t_tr.append({"name": f"{lab} zone {z}", "x": (_ds(result.t) * 1e6).tolist(),
                         "y": _ds(dbm(np.abs(x) ** 2 / 2) + off).tolist()})
            f, P = spectrum(x[skip:], h)
            f_tr.append({"name": f"{lab} zone {z}", "x": (_ds(f) / 1e6).tolist(), "y": _ds(P + off).tolist()})
    what = "voltage" if unit == "dBV" else "power"
    return [{"title": f"Envelope {what} vs time", "xlabel": "t [µs]", "ylabel": unit, "traces": t_tr},
            {"title": "Envelope spectra (offset from k·f_c)", "xlabel": "Δf [MHz]",
             "ylabel": f"{unit}/bin (tone-calibrated)", "traces": f_tr}]


def _range_profile(x, h, netlist, meta, name, unit="dBm"):
    chirps = [f for f in netlist.get("frames", []) if f.get("kind") == "chirp"]
    if not chirps:
        return None, {}
    r, P = range_fft(x, h, chirps[0]["slope"])
    P = P + UNIT_OFFSET[unit]
    sel = r <= meta.get("max_range", 150)
    plot = {"title": "Range profile (FFT of complex beat)", "xlabel": "range [m]",
            "ylabel": f"{unit}/bin", "traces": [{"name": name, "x": r[sel].tolist(), "y": P[sel].tolist()}]}
    from scipy.signal import find_peaks
    floor = np.median(P[sel])
    pk, _ = find_peaks(P[sel], height=floor + meta.get("peak_threshold_db", 15), prominence=10, distance=8)
    pk = pk[np.argsort(P[sel][pk])[::-1][:6]]
    peaks = [{"range_m": round(float(r[sel][i]), 3), unit: round(float(P[sel][i]), 1)} for i in sorted(pk)]
    return plot, {"peaks": peaks}


def _probe_dataset(result, netlist, meta, skip):
    """Default data set: ports listed in meta.probes / meta.output, else the open chain ends."""
    h = result.h
    explicit = meta.get("probes") or ([meta["output"]] if "output" in meta else None)
    if explicit:
        probes, label = explicit, "Netlist probes"
    else:
        used = {p for c in result.sim.c.connections for p in c}
        probes = [p for p in result.ports if p not in used
                  and result.sim.c.blocks[p.split(".")[0]].TYPE != "record"] or result.ports[:2]
        label = "Open chain ends"
    waves = []
    for ref in probes:
        lab = probe_wave(result, ref, 0)[1]
        waves.append((lab, lambda z, ref=ref: probe_wave(result, ref, z)[0]))
    ds = {"id": PROBES_ID, "label": label, "kind": "probes", "ports": list(probes),
          "plots": _time_and_spectra(result, waves, skip), "metrics": {}}
    an = meta.get("analysis")
    if an == "range_fft":
        ref = meta.get("output", probes[0])
        x = probe_wave(result, ref if ":" in ref else ref + ":b", 0)[0][skip:]
        plot, met = _range_profile(x, h, netlist, meta, ref.split(":")[0])
        if plot:
            ds["plots"].insert(0, plot)
            ds["metrics"].update(met)
    if an == "aclr":
        bw = meta.get("channel_bw", 10e6)
        for ref in probes:
            x = probe_wave(result, ref, 1)[0][skip:]
            ds["metrics"][ref] = aclr(x, h, bw)
    return ds


def _record_dataset(result, netlist, meta, name, skip):
    blk = result.sim.c.blocks[name]
    h = result.h
    frame = result.sim.ctx.frame(blk.p["frame"])
    bb = frame.is_baseband
    volt = blk.p["quantity"] == "voltage"
    unit = "dBV" if volt else "dBm"
    if volt:
        waves = [("V", lambda z: result.record_voltage(name, z))]
    else:
        dirs = {"forward": ["forward"], "reverse": ["reverse"], "both": ["forward", "reverse"]}[blk.p["waves"]]
        waves = [(SHORT[d], lambda z, d=d: result.record(name, d, z)) for d in dirs]
    end = blk.is_end
    ds = {"id": name, "label": blk.display_name, "kind": "record",
          "info": {"frame": blk.p["frame"], "quantity": blk.p["quantity"], "waves": blk.p["waves"],
                   "termination": blk.p["termination"] if end else None, "z0": blk.p["z0"],
                   "ports": {"in": _peer(result, f"{name}.in"), "out": _peer(result, f"{name}.out")}},
          "plots": _time_and_spectra(result, waves, skip, unit), "metrics": {}}
    if end:
        g = blk.gamma
        ds["info"]["gamma"] = [float(abs(g)), float(np.rad2deg(np.angle(g)))]
    # average levels per nonzero zone: forward/reverse power always, voltage when requested
    rows = [("V_rms", lambda z: result.record_voltage(name, z), "dBV")] if volt else []
    rows += [(f"P_avg {SHORT[d]}", lambda z, d=d: result.record(name, d, z), "dBm") for d in ("forward", "reverse")]
    for key, get, u in rows:
        pz = {}
        for z in range(result.Z):
            p = np.mean(np.abs(get(z)[skip:]) ** 2) / 2
            if p > 1e-30:
                pz[f"zone {z} [{u}]"] = float(dbm(p) + UNIT_OFFSET[u])
        if pz:
            ds["metrics"][key] = pz
    an = blk.p["analysis"]
    if an == "inherit":
        m = meta.get("analysis")
        an = m if (m == "range_fft" and bb) or (m == "aclr" and not bb) else "none"
    zone = 0 if bb else min(1, result.Z - 1)
    x = (result.record_voltage(name, zone) if volt else result.record(name, "forward", zone))[skip:]
    if an == "range_fft":
        plot, met = _range_profile(x, h, netlist, meta, blk.display_name, unit)
        if plot:
            ds["plots"].insert(0, plot)
            ds["metrics"].update(met)
    elif an == "aclr":
        ds["metrics"]["ACLR V" if volt else "ACLR fwd"] = aclr(x, h, meta.get("channel_bw", 10e6))
    ds["info"]["analysis"] = an
    return ds


def _peer(result, ref):
    for p, q in result.sim.c.connections:
        if p == ref:
            return q
        if q == ref:
            return p
    return None


def analyze(result, netlist: dict):
    """Standard analysis driven by netlist['meta'] (analysis: range_fft | aclr | default).

    Returns one data set per record block plus the probe data set ('datasets'); the top-level
    'plots' / 'metrics' mirror the probe data set for backward compatibility."""
    meta = netlist.get("meta", {})
    N = len(result.t)
    skip = int(N * meta.get("skip_frac", 0.1))
    datasets = [_probe_dataset(result, netlist, meta, skip)]
    datasets += [_record_dataset(result, netlist, meta, name, skip) for name in result.records]
    ids = [d["id"] for d in datasets]
    default = meta.get("default_dataset", PROBES_ID)
    out = {"summary": result.summary(), "plots": datasets[0]["plots"], "metrics": datasets[0]["metrics"],
           "datasets": datasets, "default_dataset": default if default in ids else PROBES_ID}
    for name, blk in result.sim.c.blocks.items():
        if blk.TYPE == "amplifier":
            out.setdefault("amplifiers", {})[name] = amplifier_curves(blk)
    return out
