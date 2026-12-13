import numpy as np, pytest
from helpers import run, amp_of

C0 = 299_792_458.0


def het(f_rf, f_lo, f_if, df, ph):
    frames = [{"name": "rf", "kind": "fixed", "f0": f_rf}, {"name": "lo", "kind": "fixed", "f0": f_lo},
              {"name": "if", "kind": "fixed", "f0": f_if}]
    r = run([("rfs", "source", {"frame": "rf", "power_dbm": -10, "offset_hz": df, "phase_deg": ph}),
             ("los", "source", {"frame": "lo", "power_dbm": 10}),
             ("mix", "mixer", {"rf_frame": "rf", "lo_frame": "lo", "if_frame": "if", "conv_gain_db": -6})],
            [["rfs.out", "mix.rf"], ["los.out", "mix.lo"]], frames=frames, h=1e-9, n_steps=400, K=1)
    return r, r.wave("mix.if", "b", 1)


def passband_if(f_rf, f_lo, f_if, df, ph, t):
    """Reference from the real product cos(w_rf t + ph) cos(w_lo t): difference term, as envelope in the IF frame."""
    w = 2 * np.pi * (f_rf + df - f_lo)            # signed difference frequency
    phase = np.deg2rad(ph)
    if w < 0:                                     # IF at |w|: cos(-w t - ph)
        w, phase = -w, -phase
    g = 10 ** (-6 / 20)
    return g * amp_of(-10) * np.exp(1j * ((w - 2 * np.pi * f_if) * t + phase))


@pytest.mark.parametrize("f_rf,f_lo", [(10e9, 9e9), (8e9, 9e9)])
def test_heterodyne_if(f_rf, f_lo):
    r, y = het(f_rf, f_lo, 1e9, 5e6, 20.0)
    ref = passband_if(f_rf, f_lo, 1e9, 5e6, 20.0, r.t)
    assert np.max(np.abs(y - ref)) < 1e-9 * abs(ref[0]) + 1e-15


def test_homodyne_chirp_beat():
    f0, S, tau, h = 76.5e9, 1e14, 200e-9, 5e-9
    frames = [{"name": "main", "kind": "chirp", "f0": f0, "slope": S, "t_ramp": 1e-3}]
    r = run([("src", "source", {"power_dbm": 0}), ("sp", "splitter", {}),
             ("dl", "delay_line", {"tau": tau}),
             ("mix", "mixer", {"if_frame": "bb", "conv_gain_db": 0, "iq": True})],
            [["src.out", "sp.sum"], ["sp.a", "dl.in"], ["dl.out", "mix.rf"], ["sp.b", "mix.lo"]],
            frames=frames, h=h, n_steps=1000, K=1)
    y = r.wave("mix.if", "b", 0)
    t = r.t
    ref = amp_of(0) / np.sqrt(2) * np.exp(1j * (2 * np.pi * S * tau * t + 2 * np.pi * f0 * tau - np.pi * S * tau ** 2))
    k = t > tau + 4 * h
    assert np.max(np.abs(y[k] - ref[k])) < 1e-6 * abs(ref[0])
    # positive beat frequency
    f = np.fft.fftfreq(k.sum(), h)
    assert abs(f[np.argmax(abs(np.fft.fft(y[k])))] - S * tau) < 1 / (k.sum() * h)


def test_fmcw_point_target_range_and_amplitude():
    import envsim as es
    f0, S, h, N = 76.5e9, 1e14, 5e-9, 4000
    R, rcs, G = 30.0, 10.0, 12.0
    frames = [{"name": "main", "kind": "chirp", "f0": f0, "slope": S, "t_ramp": N * h}]
    r = run([("src", "source", {"power_dbm": 10}), ("sp", "splitter", {}),
             ("ch", "radar_channel", {"targets": [{"range_m": R, "rcs_dbsm": rcs}], "gain_tx_dbi": G,
                                      "gain_rx_dbi": G, "coupling_db": -300}),
             ("mix", "mixer", {"if_frame": "bb", "conv_gain_db": 0})],
            [["src.out", "sp.sum"], ["sp.a", "ch.tx"], ["ch.rx", "mix.rf"], ["sp.b", "mix.lo"]],
            frames=frames, h=h, n_steps=N, K=1)
    y = r.wave("mix.if", "b", 0)[100:]
    rr, P = es.range_fft(y, h, S)
    i = np.argmax(P)
    bin_m = C0 / (2 * S * y.size * h)
    assert abs(rr[i] - R) < bin_m
    lam = C0 / f0
    a = np.sqrt(10 ** (2 * G / 10) * lam ** 2 * 10 ** (rcs / 10) / ((4 * np.pi) ** 3 * R ** 4))
    Y = amp_of(10) / np.sqrt(2) * a
    assert abs(P[i] - (10 * np.log10(Y ** 2 / 2) + 30)) < 0.5
