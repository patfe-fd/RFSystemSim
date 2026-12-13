import numpy as np, pytest
from helpers import run, amp_of
from envsim.blocks.linear import lc_bandpass_S


def cascade_ref(f):
    S = lc_bandpass_S(np.array([f]), 77.5e9, 2e9, 3)[0]
    t = 10 ** (-3 / 20)
    GL = 0.5 * np.exp(1j * np.deg2rad(40))
    G2 = t * t * GL
    b2 = S[1, 0] / (1 - S[1, 1] * G2)
    a1_bpf_refl = S[0, 0] + S[0, 1] * G2 * b2      # wave reflected back to the source
    return b2 * t, a1_bpf_refl


def sim_cascade(df, h, n=2500):
    r = run([("src", "source", {"power_dbm": 0, "offset_hz": df}),
             ("bpf", "bandpass", {"f_center": 77.5e9, "bandwidth": 2e9, "order": 3}),
             ("att", "attenuator", {"loss_db": 3}),
             ("ld", "termination", {"gamma_mag": 0.5, "gamma_phase_deg": 40})],
            [["src.out", "bpf.in"], ["bpf.out", "att.in"], ["att.out", "ld.p"]], h=h, n_steps=n, K=1)
    s = amp_of(0) * np.exp(1j * 2 * np.pi * df * r.t)
    k = slice(-300, None)
    return r.wave("ld.p", "a")[k] / s[k], r.wave("src.out", "a")[k] / s[k]


@pytest.mark.parametrize("df", [0.0, 0.2e9, -0.4e9, 0.9e9])
def test_linear_cascade_cw(df):
    h = 2e-11
    load, refl = sim_cascade(df, h)
    ref_load, ref_refl = cascade_ref(77e9 + df)
    tol = 3 * (2 * np.pi * df * h) ** 2 / 12 + 1e-5
    assert np.max(np.abs(load - ref_load)) / abs(ref_load) < tol
    assert np.max(np.abs(refl - ref_refl)) < tol + 1e-5


def test_skrf_crosscheck():
    skrf = pytest.importorskip("skrf")
    f = np.array([77.3e9])
    fr = skrf.Frequency.from_f(f, unit="hz")
    bpf = skrf.Network(frequency=fr, s=lc_bandpass_S(f, 77.5e9, 2e9, 3))
    t = 10 ** (-3 / 20)
    att = skrf.Network(frequency=fr, s=np.array([[[0, t], [t, 0]]]))
    GL = 0.5 * np.exp(1j * np.deg2rad(40))
    ld = skrf.Network(frequency=fr, s=np.array([[[GL]]]))
    tot = bpf ** att ** ld                     # input reflection of the whole chain
    _, refl = sim_cascade(0.3e9, 2e-11)
    assert abs(refl.mean() - tot.s[0, 0, 0]) < 1e-3


def test_step_size_convergence_second_order():
    df = 0.5e9
    ref, _ = cascade_ref(77e9 + df)
    e1 = np.max(np.abs(sim_cascade(df, 1e-10, 1500)[0] - ref))
    e2 = np.max(np.abs(sim_cascade(df, 5e-11, 3000)[0] - ref))
    assert 3.3 < e1 / e2 < 4.7


def test_lossless_network_conserves_power():
    r = run([("src", "source", {"power_dbm": 0}),
             ("mm", "mismatch", {"gamma_mag": 0.4, "gamma_phase_deg": 30}),
             ("dl", "delay_line", {"tau": 3.3e-9, "loss_db": 0}),
             ("circ", "circulator", {"loss_db": 0, "isolation_db": 300}),
             ("l2", "termination", {"gamma_mag": 0.6, "gamma_phase_deg": -70}),
             ("l3", "termination", {"gamma_mag": 0.3})],
            [["src.out", "mm.p1"], ["mm.p2", "dl.in"], ["dl.out", "circ.p1"],
             ["circ.p2", "l2.p"], ["circ.p3", "l3.p"]], h=1e-9, n_steps=400, K=1)
    P = lambda ref, k: np.abs(r.wave(ref, k)[-1]) ** 2 / 2
    for blk, ports in [("mm", ["p1", "p2"]), ("dl", ["in", "out"]), ("circ", ["p1", "p2", "p3"])]:
        net = sum(P(f"{blk}.{p}", "a") - P(f"{blk}.{p}", "b") for p in ports)
        assert abs(net) < 1e-9 * P("src.out", "b")
    delivered = P("src.out", "b") - P("src.out", "a")
    absorbed = sum(P(f"{l}.p", "a") - P(f"{l}.p", "b") for l in ("l2", "l3"))
    assert abs(delivered - absorbed) < 1e-9 * P("src.out", "b")
