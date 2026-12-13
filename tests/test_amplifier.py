import numpy as np, pytest
from helpers import run, amp_of


def amp_run(pin, n=60, K=1, src=None, load=None, **ap):
    blocks = [("src", "source", src or {"power_dbm": pin}), ("pa", "amplifier", ap),
              ("ld", "termination", load or {"gamma_mag": 0.0})]
    return run(blocks, [["src.out", "pa.in"], ["pa.out", "ld.p"]], h=1e-9, n_steps=n, K=K)


@pytest.mark.parametrize("model", ["tanh", "rapp", "cubic"])
def test_p1db_and_small_signal_gain(model):
    G, p1 = 20.0, 10.0
    r = amp_run(-60, gain_db=G, model=model, p1db_out_dbm=p1)
    assert abs(r.power_dbm("pa.out")[-1] - (-60 + G)) < 0.01
    r = amp_run(p1 - G + 1, gain_db=G, model=model, p1db_out_dbm=p1)
    assert abs(r.power_dbm("pa.out")[-1] - p1) < 0.05


def test_two_tone_im3_poly():
    a3, P = -1.0, 10.0
    A = amp_of(P)
    r = amp_run(P, n=2000, src={"waveform": "two_tone", "power_dbm": P, "spacing_hz": 2e6},
                gain_db=0, model="poly", poly_coeffs=[1.0, 0.0, a3])
    y = r.wave("pa.out")
    X = np.fft.fft(y) / y.size
    f = np.fft.fftfreq(y.size, r.h)
    at = lambda fr: X[np.argmin(abs(f - fr))]
    assert abs(abs(at(3e6)) - 0.75 * abs(a3) * A ** 3) < 1e-9
    assert abs(abs(at(-3e6)) - 0.75 * abs(a3) * A ** 3) < 1e-9
    assert abs(abs(at(1e6)) - abs(A * (1 + 9 / 4 * a3 * A ** 2))) < 1e-9
    assert abs(at(5e6)) < 1e-12                       # no IM5 from a cubic


def test_harmonic_zone3_poly():
    a3, P = -0.5, 13.0
    A = amp_of(P)
    r = amp_run(P, K=3, gain_db=6, model="poly", poly_coeffs=[1.0, 0.0, a3])
    g = 10 ** (6 / 20)
    assert abs(r.wave("pa.out", "b", 3)[-1] - g * a3 * A ** 3 / 4) < 1e-10
    assert abs(r.wave("pa.out", "b", 1)[-1] - g * (A + 0.75 * a3 * A ** 3)) < 1e-10
    assert abs(r.wave("pa.out", "b", 2)[-1]) < 1e-12


def test_am_pm_at_p1db():
    G, p1 = 15.0, 5.0
    kw = dict(gain_db=G, model="rapp", p1db_out_dbm=p1, am_pm_deg=10.0, s11_db=-300)
    ss = amp_run(-60, **kw); lg = amp_run(p1 - G + 1, **kw)
    ph = lambda r: np.angle(r.wave("pa.out")[-1] / r.wave("pa.in", "a")[-1], deg=True)
    assert abs(ph(lg) - 10.0) < 1e-6 and abs(ph(ss)) < 1e-3


def test_mismatch_reflection_small_signal_newton():
    G = 12.0
    s22 = 10 ** (-6 / 20) * np.exp(1j * np.deg2rad(30))
    GL = 0.5 * np.exp(1j * np.deg2rad(-50))
    r = amp_run(-40, gain_db=G, model="rapp", p1db_out_dbm=20, s11_db=-10, s22_db=-6, s22_deg=30,
                load={"gamma_mag": 0.5, "gamma_phase_deg": -50})
    a1 = r.wave("pa.in", "a")[-1]
    b2_ref = 10 ** (G / 20) * a1 / (1 - s22 * GL)
    assert abs(r.wave("ld.p", "a")[-1] - b2_ref) / abs(b2_ref) < 1e-4
    assert r.newton_its.max() <= 6
