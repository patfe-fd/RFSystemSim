import numpy as np
from scipy.signal import welch
from helpers import run, K_B
from envsim.blocks.sources import phase_noise

N = 20000
h = 1e-9


def test_matched_source_noise_variance():
    r = run([("src", "source", {"waveform": "off"})], [], h=h, n_steps=N, K=1, noise=True, seed=3)
    v = np.mean(np.abs(r.wave("src.out")) ** 2)
    assert abs(v / (2 * K_B * 290 / h) - 1) < 0.03


def test_attenuator_thermal_equilibrium():
    for Ts, expect in ((290.0, 1.0), (0.0, 1 - 10 ** (-6 / 10))):
        r = run([("src", "source", {"waveform": "off", "temperature": Ts}), ("att", "attenuator", {"loss_db": 6})],
                [["src.out", "att.in"]], h=h, n_steps=N, K=1, noise=True, seed=4)
        v = np.mean(np.abs(r.wave("att.out")) ** 2) / (2 * K_B * 290 / h)
        assert abs(v / expect - 1) < 0.03, (Ts, v)


def test_amplifier_noise_figure():
    G, NF = 20.0, 6.0
    r = run([("src", "source", {"waveform": "off"}), ("a", "amplifier", {"gain_db": G, "model": "linear", "nf_db": NF})],
            [["src.out", "a.in"]], h=h, n_steps=N, K=1, noise=True, seed=5)
    v = np.mean(np.abs(r.wave("a.out")) ** 2)
    ref = 10 ** (G / 10) * 10 ** (NF / 10) * 2 * K_B * 290 / h
    assert abs(10 * np.log10(v / ref)) < 0.3


def test_phase_noise_psd():
    spec = [[1e5, -90], [1e6, -110], [1e7, -130], [1e8, -140]]
    phi = phase_noise(spec, 2 ** 18, h, np.random.default_rng(2))
    f, Sphi = welch(phi, fs=1 / h, nperseg=16384)
    for fo, L in ((1e6, -110), (1e7, -130), (3e6, -110 - 20 * np.log10(3))):
        sel = (f > fo * 0.9) & (f < fo * 1.1)
        Lm = 10 * np.log10(np.mean(Sphi[sel]) / 2)
        assert abs(Lm - L) < 1.5, (fo, Lm, L)
