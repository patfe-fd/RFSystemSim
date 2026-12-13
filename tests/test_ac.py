"""Validation of the AC (small-signal) analysis mode (docs/ac_mode.md).

Every reference is computed independently of envsim.ac: closed form, scikit-rf, Friis,
or the existing envelope (transient) simulator run on the same netlist without sim.mode.
Run with ``pytest -s`` to see the achieved errors.
"""
import copy
import json

import numpy as np
import pytest
import skrf

import envsim as es
from envsim import Block, Param, register
from envsim.ac import ACNotSupportedError
from envsim.blocks.linear import lc_bandpass_S
from helpers import run, run_ac, netlist, amp_of, K_B

T0 = 290.0
F0 = 77e9


# ----------------------------------------------------------------------------- references
def polar(mag, deg):
    return mag * np.exp(1j * np.deg2rad(deg))


def db2mag(db):
    return 10 ** (db / 20)


def nw(f, S):
    """scikit-rf network (z0 = 50) from (F, n, n) S data."""
    S = np.asarray(S, complex)
    if S.ndim == 2:
        S = np.broadcast_to(S, (len(f),) + S.shape).copy()
    return skrf.Network(frequency=skrf.Frequency.from_f(np.asarray(f, float), unit="hz"), s=S, z0=50)


def mismatch_S(g):
    t = np.sqrt(1 - abs(g) ** 2)
    return np.array([[g, t], [t, -np.conj(g)]])


def attenuator_S(loss_db, phase_deg=0.0):
    t = polar(db2mag(-loss_db), phase_deg)
    return np.array([[0, t], [t, 0]])


def idx(res, port):
    return list(res.ports).index(port)


def rel(x, ref):
    return np.max(np.abs(np.asarray(x) - ref) / np.abs(ref))


def maxabs(x):
    return float(np.max(np.abs(x)))


def write_s2p(path, f, z0=75.0, seed=0, sigma=0.9):
    """Random passive 2-port (σ_max = sigma at every point) written as Touchstone."""
    rng = np.random.default_rng(seed)
    S = rng.standard_normal((len(f), 2, 2)) + 1j * rng.standard_normal((len(f), 2, 2))
    S *= sigma / np.linalg.svd(S, compute_uv=False)[:, :1, None]
    net = skrf.Network(frequency=skrf.Frequency.from_f(f, unit="hz"), s=S, z0=z0)
    net.write_touchstone(str(path))
    return str(path) + ".s2p"


# ============================================================================ 1. linear cascade
CASCADE = [("src", "source", {"gamma_mag": 0.25}),
           ("bpf", "bandpass", {"f_center": 77.5e9, "bandwidth": 2e9, "order": 3, "ripple_db": 0.1}),
           ("att", "attenuator", {"loss_db": 3.0, "phase_deg": 25.0}),
           ("mm", "mismatch", {"gamma_mag": 0.3, "gamma_phase_deg": 60.0}),
           ("ld", "termination", {"gamma_mag": 0.5, "gamma_phase_deg": 40.0})]
CASCADE_CONN = [["src.out", "bpf.in"], ["bpf.out", "att.in"], ["att.out", "mm.p1"], ["mm.p2", "ld.p"]]


def test_linear_cascade_with_mismatch():
    """Network S (src→ld, ports replaced by Z0) vs scikit-rf cascade bpf**att**mm of the
    analytic block matrices (lc_bandpass_S for the filter), and node waves of the actual
    circuit (source Γs = 0.25, load ΓL = 0.5∠40°) vs the closed-form Γ-loop solution built
    on scikit-rf sub-networks.  Tolerance 1e-10 (absolute)."""
    f = np.linspace(75e9, 80e9, 41)
    res = run_ac(CASCADE, CASCADE_CONN, f_start=75e9, f_stop=80e9, n_points=41, ports=["src", "ld"])
    assert list(res.ports) == ["src", "ld"]
    assert np.allclose(res.frequency, f, rtol=1e-14, atol=0)

    bpf = nw(f, lc_bandpass_S(f, 77.5e9, 2e9, 3, 0.1))
    att = nw(f, attenuator_S(3.0, 25.0))
    mm = nw(f, mismatch_S(polar(0.3, 60.0)))
    N = bpf ** att ** mm
    err_s = maxabs(res.s - N.s)

    net = res.to_network()
    assert isinstance(net, skrf.Network)
    err_net = maxabs(net.s - N.s) + maxabs(net.f - f) / F0
    assert np.allclose(net.z0, 50.0)

    # actual circuit: source emits a unit wave; Γs and ΓL both enter
    Gs, GL = 0.25, polar(0.5, 40.0)
    n11, n12, n21, n22 = N.s[:, 0, 0], N.s[:, 0, 1], N.s[:, 1, 0], N.s[:, 1, 1]
    Gin = n11 + n12 * n21 * GL / (1 - n22 * GL)
    a1 = 1 / (1 - Gs * Gin)                   # wave leaving the source (into bpf.in)
    b2 = n21 * a1 / (1 - n22 * GL)            # wave incident on the load
    # internal node: wave leaving att.out (towards mm) in the same circuit
    N1 = bpf ** att
    G_rest = (mm ** nw(f, [[GL]])).s[:, 0, 0]
    b_att = N1.s[:, 1, 0] * a1 / (1 - N1.s[:, 1, 1] * G_rest)
    checks = {
        ("ld.p", "a"): b2, ("ld.p", "b"): GL * b2,
        ("src.out", "b"): a1, ("src.out", "a"): Gin * a1,
        ("att.out", "b"): b_att, ("mm.p1", "a"): b_att,
    }
    err_tr = max(maxabs(res.transfer(ref, "src", kind=k) - v) for (ref, k), v in checks.items())
    print(f"\n[1] |S-S_skrf| = {err_s:.2e}, to_network {err_net:.2e}, transfer {err_tr:.2e}")
    tol = 1e-10
    assert err_s < tol, err_s
    assert err_net < tol, err_net
    assert err_tr < tol, err_tr


# ============================================================================ 2. touchstone
@pytest.mark.parametrize("port_style", ["terminations", "block_ports"])
def test_touchstone_at_data_points(tmp_path, port_style):
    """Touchstone block (file at 75 Ω, renormalised to 50 Ω) evaluated exactly at the file
    frequencies equals the raw scikit-rf data renormalised to 50 Ω.  Tolerance 1e-12."""
    fz = np.array([76e9, 76.4e9, 77.1e9, 77.5e9, 78e9])
    path = write_s2p(tmp_path / "dut", fz)
    ref = skrf.Network(path)
    ref.renormalize(50.0)
    blocks = [("ts", "touchstone", {"path": path, "z0": 50.0})]
    conns = []
    if port_style == "terminations":
        blocks += [("t1", "termination", {}), ("t2", "termination", {})]
        conns = [["t1.p", "ts.p1"], ["ts.p2", "t2.p"]]
        ports = ["t1", "t2"]
    else:
        ports = ["ts.p1", "ts.p2"]
    res = run_ac(blocks, conns, freqs=[float(x) for x in ref.f], ports=ports)
    err = maxabs(res.s - ref.s)
    print(f"\n[2:{port_style}] |S - skrf| = {err:.2e}")
    assert err < 1e-12, err


# ============================================================================ 3. lossless
LOSSLESS = {
    "circulator": ([("c", "circulator", {"loss_db": 0.0, "isolation_db": 300.0})], [],
                   ["c.p1", "c.p2", "c.p3"]),
    "coupler": ([("cp", "coupler", {"coupling_db": 10.0, "directivity_db": 300.0})], [],
                ["cp.in", "cp.thru", "cp.cpl", "cp.iso"]),
    "network": ([("mm", "mismatch", {"gamma_mag": 0.4, "gamma_phase_deg": 30.0}),
                 ("dl", "delay_line", {"tau": 0.83e-9, "loss_db": 0.0}),
                 ("c", "circulator", {"loss_db": 0.0, "isolation_db": 300.0}),
                 ("cp", "coupler", {"coupling_db": 6.0, "directivity_db": 300.0})],
                [["mm.p2", "dl.in"], ["dl.out", "c.p1"], ["c.p3", "cp.in"]],
                ["mm.p1", "c.p2", "cp.thru", "cp.cpl", "cp.iso"]),
}


@pytest.mark.parametrize("case", list(LOSSLESS))
def test_lossless_unitary(case):
    """Lossless blocks / network (circulator loss 0, isolation 300 dB; coupler directivity
    300 dB; mismatch + lossless delay line + both): network S is unitary, ‖SᴴS − I‖_max ≤ 1e-12."""
    blocks, conns, ports = LOSSLESS[case]
    res = run_ac(blocks, conns, f_start=76e9, f_stop=78e9, n_points=21, ports=ports)
    S = res.s
    err = maxabs(np.conj(np.swapaxes(S, 1, 2)) @ S - np.eye(len(ports)))
    print(f"\n[3:{case}] |SᴴS - I| = {err:.2e}")
    assert err < 1e-12, err


def test_splitter_and_single_block_matrices():
    """Single blocks seen through unconnected block ports equal their analytic envelope
    zone-1 matrices (≤ 1e-12).  The ideal Wilkinson splitter is *not* lossless (odd mode is
    absorbed): checked as |S21|²+|S31|² = 1 (even mode lossless) and eig(I − SSᴴ) = {0, 0, 1}."""
    f = np.array([76e9, 77e9, 78e9])
    t = -1j / np.sqrt(2)
    cases = [
        ([("sp", "splitter", {})], ["sp.sum", "sp.a", "sp.b"],
         np.array([[0, t, t], [t, 0, 0], [t, 0, 0]])),
        ([("c", "circulator", {"loss_db": 0.7, "isolation_db": 22.0})], ["c.p1", "c.p2", "c.p3"],
         # isolation path carries 180° (keeps |S21|, |S12| as specified and S passive, σ_max = sqrt(t²+ti+i²))
         (lambda tt, i: np.array([[0, -i, tt], [tt, 0, -i], [-i, tt, 0]], complex))(db2mag(-0.7), db2mag(-22.0))),
        ([("a", "attenuator", {"loss_db": 4.0, "phase_deg": -33.0})], ["a.in", "a.out"], attenuator_S(4.0, -33.0)),
        ([("m", "mismatch", {"gamma_mag": 0.35, "gamma_phase_deg": 110.0})], ["m.p1", "m.p2"],
         mismatch_S(polar(0.35, 110.0))),
    ]
    errs = []
    for blocks, ports, Sref in cases:
        res = run_ac(blocks, [], freqs=list(f), ports=ports)
        errs.append(maxabs(res.s - Sref))
    S = run_ac(cases[0][0], [], freqs=list(f), ports=cases[0][1]).s
    even = np.abs(S[:, 1, 0]) ** 2 + np.abs(S[:, 2, 0]) ** 2 - 1
    ev = np.linalg.eigvalsh(np.eye(3) - S[0] @ S[0].conj().T)
    print(f"\n[3:blocks] max |S - analytic| = {max(errs):.2e}, even-mode {maxabs(even):.2e}, eig {ev}")
    assert max(errs) < 1e-12, errs
    assert maxabs(even) < 1e-12
    assert np.allclose(np.sort(ev), [0, 0, 1], atol=1e-12)      # one absorbed (odd) mode


# ============================================================================ 4. delay line
def test_delay_line_phase_and_loss():
    """delay_line τ = 1.234 ns, loss 2.5 dB over a log sweep 1–100 GHz:
    S21 = S12 = g·e^(−j2πfτ), S11 = S22 = 0, g = 10^(−loss/20).  Tolerance 1e-12 (absolute)."""
    tau, loss = 1.234e-9, 2.5
    res = run_ac([("t1", "termination", {}), ("dl", "delay_line", {"tau": tau, "loss_db": loss}),
                  ("t2", "termination", {})],
                 [["t1.p", "dl.in"], ["dl.out", "t2.p"]],
                 f_start=1e9, f_stop=100e9, n_points=31, sweep="log", ports=["t1", "t2"])
    f = np.geomspace(1e9, 100e9, 31)
    assert np.allclose(res.frequency, f, rtol=1e-12, atol=0)
    e = db2mag(-loss) * np.exp(-2j * np.pi * f * tau)
    ref = np.zeros((f.size, 2, 2), complex)
    ref[:, 0, 1] = ref[:, 1, 0] = e
    err = maxabs(res.s - ref)
    print(f"\n[4] |S - g e^(-j2πfτ)| = {err:.2e}")
    assert err < 1e-12, err


# ============================================================================ 5. amplifier gain
AMP_PORTS = dict(s11_db=-12.0, s11_deg=35.0, s22_db=-9.0, s22_deg=-20.0, s12_db=-40.0)


@pytest.mark.parametrize("model,extra,c1", [
    ("linear", {}, 1.0),
    ("tanh", {"p1db_out_dbm": 10.0}, 1.0),
    ("rapp", {"p1db_out_dbm": 10.0, "rapp_p": 2.0}, 1.0),
    ("cubic", {"p1db_out_dbm": 10.0}, 1.0),
    ("poly", {"poly_coeffs": [0.8, 0.0, -0.1]}, 0.8),
])
def test_amplifier_small_signal_gain(model, extra, c1):
    """AC S of the amplifier (matched source/load) = [[s11, s12], [g·c1, s22]] from the
    parameters, g = 10^(gain_db/20), c1 = 1 (or poly c1): tolerance 1e-12.
    AC S21 also equals the envelope-mode small-signal CW gain b2/a1 at −60 dBm (steady
    state, 60 steps of 1 ns): relative tolerance 1e-4 (residual compression ≲ 1e-5)."""
    G = 17.0
    ap = {"gain_db": G, "model": model, **extra, **AMP_PORTS}
    blocks = [("src", "source", {"power_dbm": -60.0}), ("pa", "amplifier", ap), ("ld", "termination", {})]
    conns = [["src.out", "pa.in"], ["pa.out", "ld.p"]]
    res = run_ac(blocks, conns, freqs=[F0, 77.3e9], ports=["src", "ld"])
    Sref = np.array([[polar(db2mag(-12.0), 35.0), db2mag(-40.0)],
                     [db2mag(G) * c1, polar(db2mag(-9.0), -20.0)]])
    err_s = maxabs(res.s - Sref)

    r = run(blocks, conns, h=1e-9, n_steps=60, K=1)
    g_env = r.wave("pa.out", "b")[-1] / r.wave("pa.in", "a")[-1]
    err_env = abs(res.s[0, 1, 0] - g_env) / abs(g_env)
    print(f"\n[5:{model}] |S - params| = {err_s:.2e}, AC vs envelope gain rel {err_env:.2e}")
    assert err_s < 1e-12, err_s
    assert err_env < 1e-4, err_env


# ============================================================================ 6. cross-mode CW
def env_cascade(df, h=2e-11, n=2500):
    blocks = [("src", "source", {"power_dbm": 0.0, "offset_hz": df, "gamma_mag": 0.3})] + CASCADE[1:]
    r = run(blocks, CASCADE_CONN, h=h, n_steps=n, K=1)
    # power_dbm is the available power (conjugate match): emitted wave scaled by sqrt(1 - |Γs|^2)
    s = amp_of(0.0) * np.sqrt(1 - 0.3 ** 2) * np.exp(1j * 2 * np.pi * df * r.t)
    k = slice(-300, None)
    return r.wave("ld.p", "a")[k] / s[k], r.wave("src.out", "a")[k] / s[k], blocks


@pytest.mark.parametrize("df", [0.0, 0.2e9, -0.4e9, 0.9e9])
def test_cross_mode_cw_vs_envelope(df):
    """Envelope fixed-frame CW at offset Δf through src(Γs=0.3) → bandpass → attenuator →
    mismatch → load(Γ=0.5∠40°), h = 20 ps: steady-state waves at ld.p (a) and src.out (a)
    per unit source wave equal AC transfer() at f0+Δf within the FOH error:
    rel. err ≤ 3·(2πΔf·h)²/12 + 1e-5 (load), abs. err ≤ same + 1e-5 (reflection)."""
    h = 2e-11
    load, refl, blocks = env_cascade(df, h)
    res = run_ac(blocks, CASCADE_CONN, freqs=[F0 + df], ports=["src", "ld"])
    t_load = res.transfer("ld.p", "src", kind="a")[0]
    t_refl = res.transfer("src.out", "src", kind="a")[0]
    tol = 3 * (2 * np.pi * df * h) ** 2 / 12 + 1e-5
    e1 = np.max(np.abs(load - t_load)) / abs(t_load)
    e2 = np.max(np.abs(refl - t_refl))
    print(f"\n[6:Δf={df:.2e}] load rel {e1:.2e}, refl abs {e2:.2e}, tol {tol:.2e}")
    assert e1 < tol, e1
    assert e2 < tol + 1e-5, e2


# ============================================================================ 7. attenuator NF
@pytest.mark.parametrize("src_T,att_T,expect_db", [(None, None, 6.0), (1000.0, None, 6.0), (None, 0.0, 0.0)])
def test_attenuator_noise_figure(src_T, att_T, expect_db):
    """6 dB attenuator between matched source and load: NF = loss = 6 dB at T0 (also when the
    source block is at 1000 K — the input port block is evaluated at T0); an attenuator at
    0 K adds no noise → NF = 0 dB.  Tolerance 0.01 dB."""
    blocks = [("src", "source", {"temperature": src_T}), ("att", "attenuator", {"loss_db": 6.0, "temperature": att_T}),
              ("ld", "termination", {})]
    res = run_ac(blocks, [["src.out", "att.in"], ["att.out", "ld.p"]], freqs=[76e9, F0, 78e9],
                 noise=True, ports=["src", "ld"], temperature=T0)
    err = maxabs(res.nf_db - expect_db)
    err_b = maxabs(np.asarray(res.nf_db_between("src", "ld")) - res.nf_db)
    print(f"\n[7:Ts={src_T},Ta={att_T}] NF = {res.nf_db}, err {err:.2e}")
    assert err < 0.01, err
    assert err_b < 1e-12, err_b


# ============================================================================ 8. Friis
def test_friis_amplifier_chain():
    """Three matched amplifiers (s11/s22/s12 = −300 dB), G = 15/10/20 dB, NF = 2/5/8 dB:
    NF = Friis F1 + (F2−1)/G1 + (F3−1)/(G1G2) (tolerance 0.01 dB); output PSD at the load
    = kT0·F·G_total (relative 1e-6)."""
    G = [15.0, 10.0, 20.0]
    NF = [2.0, 5.0, 8.0]
    quiet = dict(s11_db=-300.0, s22_db=-300.0, s12_db=-300.0, model="linear")
    blocks = [("src", "source", {})] + [(f"a{i}", "amplifier", {"gain_db": g, "nf_db": nf, **quiet})
                                        for i, (g, nf) in enumerate(zip(G, NF))] + [("ld", "termination", {})]
    conns = [["src.out", "a0.in"], ["a0.out", "a1.in"], ["a1.out", "a2.in"], ["a2.out", "ld.p"]]
    res = run_ac(blocks, conns, freqs=[76.5e9, F0], noise=True, ports=["src", "ld"], nf_ports=["src", "ld"],
                 temperature=T0)
    g = [10 ** (x / 10) for x in G]
    Fs = [10 ** (x / 10) for x in NF]
    F = Fs[0] + (Fs[1] - 1) / g[0] + (Fs[2] - 1) / (g[0] * g[1])
    err = maxabs(res.nf_db - 10 * np.log10(F))
    psd_ref = K_B * T0 * F * np.prod(g)
    err_psd = rel(res.noise_psd[:, idx(res, "ld")], psd_ref)
    print(f"\n[8] NF {res.nf_db} vs Friis {10 * np.log10(F):.6f} dB: err {err:.2e}; PSD rel {err_psd:.2e}")
    assert err < 0.01, err
    assert err_psd < 1e-6, err_psd


# ============================================================================ NF vs source mismatch
def test_nf_depends_on_source_mismatch():
    """Amplifier (F = 4 dB, s11 = −6 dB∠30°, s12 = −300 dB) fed by a source with Γs, matched
    load.  Model: b2 = S21(a1 + c), E|c|² = kT0(F−1); source noise kT0(1−|Γs|²) emitted
    into the Γs–s11 loop, a1 = n_s/(1 − Γs·s11).  Hence
        F_eff = 1 + (F − 1)·|1 − Γs·s11|² / (1 − |Γs|²)
    (= F for Γs = 0).  Tolerance 1e-6 dB; mismatched NF must differ from matched by > 0.1 dB."""
    Fdb, s11 = 4.0, polar(db2mag(-6.0), 30.0)
    ap = {"gain_db": 14.0, "model": "linear", "nf_db": Fdb, "s11_db": -6.0, "s11_deg": 30.0,
          "s22_db": -10.0, "s12_db": -300.0}
    conns = [["src.out", "amp.in"], ["amp.out", "ld.p"]]
    out = {}
    for Gs in (0.0, 0.5):
        blocks = [("src", "source", {"gamma_mag": Gs}), ("amp", "amplifier", ap), ("ld", "termination", {})]
        res = run_ac(blocks, conns, freqs=[F0], noise=True, ports=["src", "ld"], temperature=T0)
        Fl = 10 ** (Fdb / 10)
        ref = 10 * np.log10(1 + (Fl - 1) * abs(1 - Gs * s11) ** 2 / (1 - Gs ** 2))
        out[Gs] = (res.nf_db[0], ref)
    errs = [abs(a - b) for a, b in out.values()]
    print(f"\n[NF-mismatch] (AC, ref) = {out}, errs {errs}")
    assert max(errs) < 1e-6, errs
    assert abs(out[0.5][0] - out[0.0][0]) > 0.1


# ============================================================================ 9. thermal equilibrium
EQ_BLOCKS = [("src", "source", {"gamma_mag": 0.0}),
             ("att1", "attenuator", {"loss_db": 3.0, "phase_deg": 10.0}),
             ("mm", "mismatch", {"gamma_mag": 0.4, "gamma_phase_deg": 30.0}),
             ("sp", "splitter", {}),
             ("dl", "delay_line", {"tau": 0.7e-9, "loss_db": 2.0}),
             ("cp", "coupler", {"coupling_db": 10.0, "directivity_db": 25.0}),
             ("att2", "attenuator", {"loss_db": 6.0}),
             ("bpf", "bandpass", {"f_center": 77.3e9, "bandwidth": 1.5e9, "order": 3}),
             ("circ", "circulator", {"loss_db": 0.5, "isolation_db": 20.0}),
             ("l1", "termination", {}), ("l2", "termination", {}), ("l3", "termination", {}),
             ("l4", "termination", {}), ("l5", "termination", {})]
EQ_CONN = [["src.out", "att1.in"], ["att1.out", "mm.p1"], ["mm.p2", "sp.sum"],
           ["sp.a", "dl.in"], ["dl.out", "cp.in"], ["cp.thru", "l1.p"], ["cp.cpl", "l2.p"], ["cp.iso", "l3.p"],
           ["sp.b", "att2.in"], ["att2.out", "bpf.in"], ["bpf.out", "circ.p1"], ["circ.p2", "l4.p"],
           ["circ.p3", "l5.p"]]


@pytest.mark.parametrize("T", [290.0, 77.0])
def test_thermal_equilibrium(T):
    """Passive network (attenuators, internal mismatch, splitter, lossy delay line, coupler,
    bandpass, circulator) at uniform T = sim.temperature with matched port blocks: the
    noise wave delivered to every port has PSD kT (ports omitted → all one-port source and
    termination blocks in netlist order).  Relative tolerance 1e-10."""
    res = run_ac(EQ_BLOCKS, EQ_CONN, f_start=76e9, f_stop=78.5e9, n_points=11, noise=True, temperature=T)
    assert list(res.ports) == ["src", "l1", "l2", "l3", "l4", "l5"]
    err = maxabs(res.noise_psd / (K_B * T) - 1)
    print(f"\n[9:T={T}] max |PSD/kT - 1| = {err:.2e}")
    assert err < 1e-10, err


# ============================================================================ 10. noise convention
NOISE_CASES = {
    "attenuator_cold_source": ([("src", "source", {"waveform": "off", "temperature": 0.0}),
                                ("att", "attenuator", {"loss_db": 6.0}), ("ld", "termination", {})],
                               [["src.out", "att.in"], ["att.out", "ld.p"]], 11),
    "amplifier_nf": ([("src", "source", {"waveform": "off", "gamma_mag": 0.3}),
                      ("amp", "amplifier", {"gain_db": 20.0, "model": "linear", "nf_db": 6.0}),
                      ("ld", "termination", {})],
                     [["src.out", "amp.in"], ["amp.out", "ld.p"]], 12),
}


@pytest.mark.parametrize("case", list(NOISE_CASES))
def test_noise_convention_vs_envelope(case):
    """AC single-sided PSD N at the load vs envelope-mode noise (20000 steps, h = 1 ns):
    E|a_ld|²/2 = N/h.  Statistical tolerance 4 % (1σ ≈ 0.7 %).  Also the closed-form PSD:
    cold source → kT0(1−10^(−0.6)); amplifier → its own AC value is only cross-checked."""
    blocks, conns, seed = NOISE_CASES[case]
    h, N = 1e-9, 20000
    res = run_ac(blocks, conns, freqs=[F0], noise=True, ports=["src", "ld"], temperature=T0)
    psd = res.noise_psd[0, idx(res, "ld")]
    r = run(blocks, conns, h=h, n_steps=N, K=1, noise=True, seed=seed, temperature=T0)
    p_env = np.mean(np.abs(r.wave("ld.p", "a")) ** 2) / 2
    err = abs(p_env / (psd / h) - 1)
    print(f"\n[10:{case}] AC PSD {psd:.4e} W/Hz, envelope E|b|²/2·h = {p_env * h:.4e}, rel {err:.3f}")
    if case == "attenuator_cold_source":
        assert abs(psd / (K_B * T0 * (1 - 10 ** -0.6)) - 1) < 1e-10
    assert err < 0.04, err


# ============================================================================ 11. JSON round trip
def test_json_round_trip_ac_netlist():
    """Circuit.from_dict(d).to_dict() → json.dumps/loads keeps sim (mode, ports, nf_ports, …)
    verbatim, and run_ac on the round-tripped netlist gives identical frequency, s,
    noise_psd and nf_db (exact equality)."""
    blocks = [("src", "source", {"gamma_mag": 0.2}),
              ("bpf", "bandpass", {"f_center": 77e9, "bandwidth": 3e9, "order": 3}),
              ("lna", "amplifier", {"gain_db": 18.0, "nf_db": 3.0, "model": "rapp"}),
              ("att", "attenuator", {"loss_db": 2.0}),
              ("ld", "termination", {"gamma_mag": 0.1, "gamma_phase_deg": 45.0})]
    conns = [["src.out", "bpf.in"], ["bpf.out", "lna.in"], ["lna.out", "att.in"], ["att.out", "ld.p"]]
    d = netlist(blocks, conns, mode="ac", f_start=76e9, f_stop=78e9, n_points=21, sweep="lin", noise=True,
                ports=["src", "ld"], nf_ports=["src", "ld"], temperature=290.0, z0=50.0)
    d_orig = copy.deepcopy(d)
    d2 = json.loads(json.dumps(es.Circuit.from_dict(d).to_dict(),
                               default=lambda o: o.item() if hasattr(o, "item") else None))
    assert d2["sim"] == d_orig["sim"]
    r1, r2 = es.run_ac(d), es.run_ac(d2)
    assert list(r1.ports) == list(r2.ports) == ["src", "ld"]
    for name in ("frequency", "s", "noise_psd", "nf_db"):
        a, b = np.asarray(getattr(r1, name)), np.asarray(getattr(r2, name))
        print(f"\n[11] {name}: max diff {maxabs(a - b):.1e}")
        assert np.array_equal(a, b), name
    json.dumps(r1.to_dict())


# ============================================================================ 12. error paths
def test_error_block_without_s_matrix():
    """(a) A custom @register'ed block without s_matrix → ACNotSupportedError (a
    NotImplementedError) whose message names the block type and id."""
    @register
    class NoAcBlock(Block):
        TYPE = "noac_test_block"
        PORTS = ["in", "out"]
        PARAMS = [Param("k", "float", 1.0)]

    try:
        blocks = [("src", "source", {}), ("weird1", "noac_test_block", {}), ("ld", "termination", {})]
        conns = [["src.out", "weird1.in"], ["weird1.out", "ld.p"]]
        with pytest.raises(ACNotSupportedError) as ei:
            run_ac(blocks, conns, freqs=[F0])
        assert isinstance(ei.value, NotImplementedError)
        msg = str(ei.value)
        print(f"\n[12a] {msg}")
        assert "noac_test_block" in msg and "weird1" in msg
    finally:
        es.BLOCK_TYPES.pop("noac_test_block", None)


def test_error_touchstone_out_of_range(tmp_path):
    """(b) Touchstone data 76–78 GHz, sweep 76–78.5 GHz (partly outside) → ValueError."""
    path = write_s2p(tmp_path / "dut", np.linspace(76e9, 78e9, 5))
    with pytest.raises(ValueError) as ei:
        run_ac([("ts", "touchstone", {"path": path})], [], f_start=76e9, f_stop=78.5e9, n_points=11,
               ports=["ts.p1", "ts.p2"])
    print(f"\n[12b] {ei.value}")


def test_error_mixer_not_supported():
    """(c) Netlist with a mixer → ACNotSupportedError mentioning "not yet supported"."""
    frames = [{"name": "main", "kind": "fixed", "f0": 77e9}, {"name": "lo", "kind": "fixed", "f0": 76e9}]
    blocks = [("rf", "source", {}), ("lo", "source", {"frame": "lo", "power_dbm": 10.0}),
              ("mx", "mixer", {"rf_frame": "main", "lo_frame": "lo", "if_frame": "bb"}),
              ("ifl", "termination", {"frame": "bb"})]
    conns = [["rf.out", "mx.rf"], ["lo.out", "mx.lo"], ["mx.if", "ifl.p"]]
    with pytest.raises(ACNotSupportedError) as ei:
        run_ac(blocks, conns, frames=frames, freqs=[F0], ports=["rf", "ifl"])
    print(f"\n[12c] {ei.value}")
    assert "not yet supported" in str(ei.value)


def test_transient_still_default():
    """(d) A netlist without sim.mode (or mode "transient") still runs the envelope simulator
    and returns envsim.Result — AC-only keys in sim are ignored; with mode "ac",
    run_netlist dispatches to the AC analysis (same s as run_ac)."""
    blocks = [("src", "source", {}), ("att", "attenuator", {"loss_db": 3.0}), ("ld", "termination", {})]
    conns = [["src.out", "att.in"], ["att.out", "ld.p"]]
    sim = dict(h=1e-9, n_steps=50, f_start=76e9, f_stop=78e9, n_points=5, ports=["src", "ld"])
    for extra in ({}, {"mode": "transient"}):
        r = es.run_netlist(netlist(blocks, conns, **sim, **extra))
        assert isinstance(r, es.Result)
        assert abs(r.power_dbm("ld.p", "a")[-1] - (-3.0)) < 1e-9
    d_ac = netlist(blocks, conns, **sim, mode="ac")
    ra, rb = es.run_netlist(d_ac), es.run_ac(d_ac)
    assert not isinstance(ra, es.Result)
    assert np.array_equal(ra.s, rb.s)
    assert maxabs(ra.s[:, 1, 0] - db2mag(-3.0)) < 1e-12


def test_default_circulator_is_passive():
    """Regression (found by the AC thermal-equilibrium test): the circulant S with t + i > 1 was
    active (σ_max = 1.022 for the defaults) -> indefinite Bosma C.  Now σ_max ≤ 1."""
    from envsim.blocks.linear import Circulator
    for kw in ({}, {"loss_db": 0.5, "isolation_db": 20.0}):
        S = Circulator("c", **kw).S()
        assert np.linalg.svd(S, compute_uv=False).max() <= 1 + 1e-12
        assert abs(abs(S[1, 0]) - db2mag(-kw.get("loss_db", 0.3))) < 1e-12        # specified loss kept
        assert abs(abs(S[0, 1]) - db2mag(-kw.get("isolation_db", 25.0))) < 1e-12  # specified isolation kept
    with pytest.warns(UserWarning, match="not passive"):                          # loss 0 + finite isolation
        S = Circulator("c", loss_db=0.0, isolation_db=25.0).S()
    assert np.linalg.svd(S, compute_uv=False).max() <= 1 + 1e-12


# ============================================================================ review regressions
def test_direct_thru_between_port_blocks():
    """Two port blocks wired directly: network S is an ideal thru (was 0 before the review fix)."""
    res = run_ac([("src", "source", {"gamma_mag": 0.4}), ("load", "termination", {"gamma_mag": 0.3})],
                 [["src.out", "load.p"]], freqs=[77e9], ports=["src", "load"])
    assert maxabs(res.s[0] - np.array([[0, 1], [1, 0]])) < 1e-15


def test_transfer_from_dangling_port():
    """A unit wave injected at an unconnected port excites the network (S21 of a lone attenuator)."""
    res = run_ac([("a", "attenuator", {"loss_db": 3.0})], [], freqs=[77e9], ports=["a.in", "a.out"])
    assert abs(res.transfer("a.out", "a.in", "b")[0] - res.s[0, 1, 0]) < 1e-15
    assert abs(res.s[0, 1, 0] - db2mag(-3.0)) < 1e-15


def test_ac_config_validation(tmp_path):
    """Clear errors: nf_ports of wrong length, touchstone z0 != sim.z0; null fields mean default."""
    with pytest.raises(ValueError, match="nf_ports"):
        run_ac([("a", "attenuator", {})], [], freqs=[77e9], ports=["a.in", "a.out"], noise=True, nf_ports=["a.in"])
    res = run_ac([("a", "attenuator", {"loss_db": 6.0})], [], freqs=[77e9], ports=["a.in", "a.out"],
                 noise=True, temperature=None, n_points=None)
    assert abs(res.nf_db[0] - 6.0) < 1e-9
    f = np.array([76e9, 77e9, 78e9])
    net = skrf.Network(frequency=skrf.Frequency.from_f(f, unit="hz"), s=np.zeros((3, 2, 2)), z0=50)
    net.write_touchstone(str(tmp_path / "z"))
    with pytest.raises(ValueError, match="z0"):
        run_ac([("ts", "touchstone", {"path": str(tmp_path / "z.s2p"), "z0": 75.0})], [], freqs=[77e9],
               ports=["ts.p1", "ts.p2"])


def test_touchstone_slightly_nonpassive_noise(tmp_path):
    """Measured data with |S21| = 1 + 5e-5 still give noise (clipped, warning), > 1e-3 raises."""
    f = np.array([76e9, 77e9, 78e9])
    for eps, ok in ((5e-5, True), (1e-2, False)):
        S = np.zeros((3, 2, 2), complex); S[:, 1, 0] = S[:, 0, 1] = 1 + eps
        skrf.Network(frequency=skrf.Frequency.from_f(f, unit="hz"), s=S, z0=50).write_touchstone(str(tmp_path / "n"))
        args = ([("t1", "termination", {}), ("ts", "touchstone", {"path": str(tmp_path / "n.s2p")}),
                 ("t2", "termination", {})], [["t1.p", "ts.p1"], ["ts.p2", "t2.p"]])
        if ok:
            res = run_ac(*args, freqs=[77e9], noise=True)
            assert np.all(res.noise_psd >= 0) and any("non-passive" in w for w in res.warnings)
        else:
            with pytest.raises(ACNotSupportedError):
                run_ac(*args, freqs=[77e9], noise=True)
