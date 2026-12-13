import numpy as np
from helpers import run


def test_chirp_frame_vs_fixed_frame_bandpass():
    f0, B, T, fc = 10e9, 1e9, 1e-6, 10.5e9
    S = B / T
    h = 5e-11
    N = int(round(T / h))
    bpf = ("bpf", "bandpass", {"f_center": fc, "bandwidth": 0.4e9, "order": 3})
    ld = ("ld", "termination", {"gamma_mag": 0.0})
    conns = [["src.out", "bpf.in"], ["bpf.out", "ld.p"]]
    rc = run([("src", "source", {"power_dbm": 0}), bpf, ld], conns,
             frames=[{"name": "main", "kind": "chirp", "f0": f0, "slope": S, "t_ramp": T}], h=h, n_steps=N, K=1)
    rf = run([("src", "source", {"waveform": "sweep", "power_dbm": 0, "offset_hz": f0 - fc,
                                 "sweep_stop_hz": f0 + B - fc}), bpf, ld], conns,
             frames=[{"name": "main", "kind": "fixed", "f0": fc}], h=h, n_steps=N, K=1)
    t = rc.t
    xc = rc.wave("ld.p", "a")
    xf = rf.wave("ld.p", "a") * np.exp(1j * 2 * np.pi * ((fc - f0) * t - 0.5 * S * t ** 2))
    k = (t > 0.1 * T) & (t < 0.9 * T)
    err = np.max(np.abs(xc[k] - xf[k])) / np.max(np.abs(xf[k]))
    assert np.max(np.abs(xf[k])) > 0.5 * np.max(np.abs(rc.wave("src.out", "b")))   # signal passes the filter
    print("chirp-vs-fixed err", err)
    assert err < 1e-2, err
