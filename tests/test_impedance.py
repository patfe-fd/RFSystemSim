"""Impedance model of termination/source blocks, numbered AC ports and per-port renormalised
S-parameters (power waves, Kurokawa)."""
import warnings

import numpy as np
import pytest
import skrf

import envsim as es
from envsim.ac import renormalize_power_waves
from envsim.blocks.impedance import Impedance
from helpers import run, run_ac, K_B, amp_of

Z0 = 50.0
F0 = 10e9
FR = [{"name": "main", "kind": "fixed", "f0": F0}]


def imp(**p):
    return Impedance(dict({"z_mode": "gamma", "gamma_mag": 0.0, "gamma_phase_deg": 0.0, "r": 50.0, "x": 0.0,
                           "l": None, "c": None}, **p), "termination 't'")


def gam(Z):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.isinf(Z), 1.0 + 0j, (Z - Z0) / (Z + Z0))


# ============================================================================ Γ(f) of every mode
F = np.array([0.0, 1e6, 3.3e9, F0, 2 * F0, 3 * F0])
s = 2j * np.pi * F
with np.errstate(divide="ignore", invalid="ignore"):
    CASES = {
        "gamma": (dict(z_mode="gamma", gamma_mag=0.4, gamma_phase_deg=60.0), np.full(F.size, 0.4 * np.exp(1j * np.pi / 3))),
        "z": (dict(z_mode="z", r=30.0, x=40.0), gam(np.full(F.size, 30 + 40j))),
        "series_RLC": (dict(z_mode="rlc_series", r=10.0, l=2e-9, c=0.2e-12), gam(10 + s * 2e-9 + 1 / (s * 0.2e-12))),
        "series_RL": (dict(z_mode="rlc_series", r=20.0, l=1e-9), gam(20 + s * 1e-9)),
        "series_RC": (dict(z_mode="rlc_series", r=20.0, c=1e-12), gam(20 + 1 / (s * 1e-12))),
        "series_R": (dict(z_mode="rlc_series", r=75.0), gam(np.full(F.size, 75.0 + 0j))),
        "parallel_RLC": (dict(z_mode="rlc_parallel", r=200.0, l=1e-9, c=0.25e-12),
                         gam(1 / (1 / 200 + s * 0.25e-12 + 1 / (s * 1e-9)))),
        "parallel_RC": (dict(z_mode="rlc_parallel", r=1000.0, c=2e-12), gam(1 / (1e-3 + s * 2e-12))),
        "parallel_LC": (dict(z_mode="rlc_parallel", r=float("inf"), l=1e-9, c=1e-12),
                        gam(1 / (s * 1e-12 + 1 / (s * 1e-9)))),
        "parallel_RL": (dict(z_mode="rlc_parallel", r=100.0, l=1e-9), gam(1 / (1 / 100 + 1 / (s * 1e-9)))),
        "open": (dict(z_mode="open"), np.ones(F.size, complex)),
        "short": (dict(z_mode="short"), -np.ones(F.size, complex)),
    }
# physical DC values (series C -> open, parallel L -> short)
DC = {"gamma": 0.4 * np.cos(np.pi / 3), "z": (30 - 50) / 80, "series_RLC": 1.0, "series_RL": -30 / 70, "series_RC": 1.0,
      "series_R": 0.2, "parallel_RLC": -1.0, "parallel_RC": 950 / 1050, "parallel_LC": -1.0, "parallel_RL": -1.0,
      "open": 1.0, "short": -1.0}


@pytest.mark.parametrize("name", list(CASES))
def test_gamma_of_f_analytic(name):
    p, ref = CASES[name]
    m = imp(**p)
    g = m.gamma(F)
    sel = slice(None)
    if name in ("series_RLC", "series_RC", "parallel_RLC", "parallel_LC", "parallel_RL"):
        sel = F > 0                                  # the analytic reference is singular at f = 0
    np.testing.assert_allclose(g[sel], ref[sel], rtol=1e-12, atol=1e-13)
    dc = m.gamma_dc()
    assert isinstance(dc, float) and abs(dc - DC[name]) < 1e-12        # zone 0 / DC real, physical
    if m.is_rational:                                # the rational form is exact at DC too
        assert abs(m.gamma(0.0) - DC[name]) < 1e-12
        pr = m.pole_residue()
        np.testing.assert_allclose(pr(F)[:, 0, 0], g, rtol=1e-11, atol=1e-12)   # PoleResidue == Γ(f)
        assert np.all(pr.poles.real < 0)


def test_summary_strings():
    assert imp().summary() == "50 Ω"
    assert imp(z_mode="z", r=75.0).summary() == "75 Ω"
    assert imp(z_mode="rlc_parallel", r=1000.0, c=2e-12).summary() == "1 kΩ‖2 pF"
    assert imp(z_mode="rlc_series", r=10.0, l=1e-9, c=2e-12).summary() == "10 Ω+1 nH+2 pF"
    assert imp(z_mode="open").summary() == "open"


@pytest.mark.parametrize("p,msg", [(dict(z_mode="z", r=-1.0), "r >= 0"),
                                   (dict(z_mode="rlc_series", r=-5.0), "r = -5.0 must be >= 0"),
                                   (dict(z_mode="rlc_series", l=-1e-9), "l = -1e-09"),
                                   (dict(z_mode="rlc_parallel", c=-1e-12), "c = -1e-12"),
                                   (dict(z_mode="rlc_parallel", r=0.0), "short circuit"),
                                   (dict(z_mode="rlc_series", c=0.0), "open circuit"),
                                   (dict(z_mode="gamma", gamma_mag=1.2), "passive"),
                                   (dict(z_mode="foo"), "z_mode: 'foo' not in")])
def test_invalid_impedance_raises_naming_block(p, msg):
    with pytest.raises(ValueError, match=msg) as e:
        es.Circuit.from_dict({"blocks": [{"id": "myload", "type": "termination", "params": p}], "connections": []})
    assert "myload" in str(e.value)


def test_critically_damped_double_pole_split():
    # series RLC with (R + Z0)^2 C^2 = 4 L C  ->  double real pole
    L, C = 1e-9, 1e-12
    R = 2 * np.sqrt(L / C) - Z0
    m = imp(z_mode="rlc_series", r=R, l=L, c=C)
    with pytest.warns(UserWarning, match="critically damped"):
        pr = m.pole_residue()
    f = np.linspace(1e8, 3e10, 300)
    assert np.max(np.abs(pr(f)[:, 0, 0] - m.gamma(f))) < 1e-9


# ============================================================================ transient
SER = dict(z_mode="rlc_series", r=15.0, l=2e-9, c=1 / ((2 * np.pi * F0) ** 2 * 2e-9))   # resonant at f0


@pytest.mark.parametrize("df", [-0.6e9, -0.2e9, 0.0, 0.15e9, 0.5e9])
def test_transient_rlc_termination_cw(df):
    """Matched CW source at f0 + Δf → series-RLC termination: steady-state b/a at the load equals
    the analytic Γ(f0 + Δf) within the FOH error."""
    h = 1e-11
    r = run([("src", "source", {"power_dbm": 0.0, "offset_hz": df}), ("ld", "termination", SER)],
            [["src.out", "ld.p"]], frames=FR, h=h, n_steps=3000, K=1)
    a, b = r.wave("ld.p", "a")[-300:], r.wave("ld.p", "b")[-300:]
    g_ref = imp(**SER).gamma(F0 + df)
    tol = (2 * np.pi * max(abs(df), 1e8) * h) ** 2 + 1e-5
    assert np.max(np.abs(b / a - g_ref)) < tol


def test_transient_rlc_termination_chirp():
    """Chirp 9.4 → 10.6 GHz through a parallel-RLC load (time-varying poles in the chirp frame):
    |b/a| follows the analytic |Γ(f_c(t))| (slow chirp: quasi-static)."""
    PAR = dict(z_mode="rlc_parallel", r=200.0, l=1e-9, c=1 / ((2 * np.pi * F0) ** 2 * 1e-9))
    T, h = 2e-6, 1e-10
    frames = [{"name": "main", "kind": "chirp", "f0": 9.4e9, "slope": 1.2e9 / T, "t_ramp": T}]
    r = run([("src", "source", {"power_dbm": 0.0}), ("ld", "termination", PAR)], [["src.out", "ld.p"]],
            frames=frames, h=h, n_steps=int(T / h), K=1)
    fc = 9.4e9 + 1.2e9 / T * r.t
    g = np.abs(r.wave("ld.p", "b") / r.wave("ld.p", "a"))
    k = slice(200, None)
    assert np.max(np.abs(g[k] - np.abs(imp(**PAR).gamma(fc[k])))) < 2e-3


def test_constant_modes_identical_to_gamma():
    """z_mode 'z' (75 Ω -> Γ = 0.2 exactly) gives bit-identical envelope waves to the legacy Γ mode."""
    out = []
    for p in ({"gamma_mag": 0.2}, {"z_mode": "z", "r": 75.0}):
        r = run([("src", "source", {"power_dbm": -10, "waveform": "two_tone"}), ("ld", "termination", p)],
                [["src.out", "ld.p"]], frames=FR, h=1e-10, n_steps=500, K=2, noise=True, seed=7)
        out.append((r.A, r.B))
    np.testing.assert_array_equal(out[0][0], out[1][0])
    np.testing.assert_array_equal(out[0][1], out[1][1])


def test_matched_source_default_identical():
    """Default source (matched) and an explicit z_mode 'z' 50 Ω source give identical waves."""
    out = []
    for p in ({}, {"z_mode": "z", "r": 50.0}):
        r = run([("src", "source", dict({"waveform": "qam16", "power_dbm": -20, "symbol_rate": 100e6}, **p)), ("ld", "termination", {})],
                [["src.out", "ld.p"]], frames=FR, h=1e-9, n_steps=400, K=1, noise=True, seed=2)
        out.append(r.B)
    np.testing.assert_array_equal(out[0], out[1])


def test_baseband_frame_uses_dc_value():
    """Baseband-frame terminations use the real DC value (parallel L -> short)."""
    fr = [{"name": "bb", "kind": "baseband"}]
    r = run([("src", "source", {"frame": "bb", "power_dbm": 0.0}),
             ("ld", "termination", {"frame": "bb", "z_mode": "rlc_parallel", "r": 100.0, "l": 1e-6})],
            [["src.out", "ld.p"]], frames=fr, h=1e-9, n_steps=50, K=1)
    np.testing.assert_allclose(r.wave("ld.p", "b", 0), -r.wave("ld.p", "a", 0), atol=1e-15)


# ============================================================================ noise
@pytest.mark.parametrize("load", [dict(z_mode="z", r=150.0, x=-60.0), SER, dict(z_mode="open")])
def test_impedance_noise_transient_vs_ac(load):
    """Termination at T = 1000 K into a noiseless matched source: wave delivered to the source has
    AC PSD k T (1 - |Γ(f)|²) and envelope variance E|a|² = 2 N / h (Γ at the zone centre f0)."""
    T, h, N = 1000.0, 1e-9, 20000
    blocks = [("src", "source", {"waveform": "off", "temperature": 0.0}), ("ld", "termination", dict(load, temperature=T))]
    conns = [["src.out", "ld.p"]]
    g = imp(**load).gamma(np.array([F0 - 1e9, F0, F0 + 1e9]))
    res = run_ac(blocks, conns, frames=FR, freqs=[F0 - 1e9, F0, F0 + 1e9], noise=True, ports=["src"])
    psd = res.noise_psd[:, 0]
    np.testing.assert_allclose(psd, K_B * T * (1 - np.abs(g) ** 2), rtol=1e-10, atol=1e-35)
    r = run(blocks, conns, frames=FR, h=h, n_steps=N, K=1, noise=True, seed=11)
    v = np.mean(np.abs(r.wave("src.out", "a")) ** 2)
    if psd[1] == 0:
        assert v == 0.0                                                  # open: noiseless
    else:
        assert abs(v / (2 * psd[1] / h) - 1) < 0.04


# ============================================================================ source available power
@pytest.mark.parametrize("zs", [100.0, 30 + 40j, 20 - 70j])
def test_source_available_power_conjugate_match(zs):
    """power_dbm is the available power: a source Zs into a conjugate-matched load (Z_L = Zs*)
    delivers exactly P = (|a|² - |b|²)/2 = power_dbm at the load."""
    P = -7.0
    src = {"power_dbm": P, "z_mode": "z", "r": zs.real if isinstance(zs, complex) else zs,
           "x": zs.imag if isinstance(zs, complex) else 0.0}
    ld = {"z_mode": "z", "r": src["r"], "x": -src["x"]}
    r = run([("src", "source", src), ("ld", "termination", ld)], [["src.out", "ld.p"]], frames=FR,
            h=1e-9, n_steps=200, K=1)
    a, b = r.wave("ld.p", "a")[-50:], r.wave("ld.p", "b")[-50:]
    Pd = np.mean(np.abs(a) ** 2 - np.abs(b) ** 2) / 2
    assert abs(10 * np.log10(Pd) + 30 - P) < 1e-9
    # and into Z0 the source delivers less (mismatch), unless matched
    r0 = run([("src", "source", src), ("ld", "termination", {})], [["src.out", "ld.p"]], frames=FR,
             h=1e-9, n_steps=200, K=1)
    P0 = np.mean(np.abs(r0.wave("ld.p", "a")[-50:]) ** 2) / 2
    gs = (zs - Z0) / (zs + Z0)
    assert abs(P0 / (amp_of(P) ** 2 / 2) - (1 - abs(gs) ** 2)) < 1e-12


def test_source_open_short_with_signal_rejected():
    for mode in ("open", "short"):
        with pytest.raises(ValueError, match="available power"):
            run([("src", "source", {"z_mode": mode}), ("ld", "termination", {})], [["src.out", "ld.p"]],
                frames=FR, h=1e-9, n_steps=10, K=1)
        run([("src", "source", {"z_mode": mode, "waveform": "off"}), ("ld", "termination", {})],
            [["src.out", "ld.p"]], frames=FR, h=1e-9, n_steps=10, K=1)        # off: fine


def test_rlc_source_impedance_in_envelope():
    """An RLC source reflects incoming waves with Γs(f): load-pull style check with a reflective
    load at f0 (source wave off) -- standing wave b_L / a_L = Γs via the closed loop."""
    PAR = dict(z_mode="rlc_parallel", r=300.0, c=0.5e-12)
    GL = 0.5
    r = run([("src", "source", dict(PAR, power_dbm=0.0)), ("ld", "termination", {"gamma_mag": GL})],
            [["src.out", "ld.p"]], frames=FR, h=1e-11, n_steps=2000, K=1)
    gs = imp(**PAR).gamma(F0)
    bs = amp_of(0.0) * np.sqrt(1 - abs(gs) ** 2)
    a_ref = bs / (1 - gs * GL)                       # wave incident on the load
    assert abs(r.wave("ld.p", "a")[-1] / a_ref - 1) < 1e-4


# ============================================================================ AC ports / renormalisation
def thru_ac(z1, z2, f=(9e9, 10e9, 11e9), **sim):
    blocks = [("t1", "termination", dict(z1, port=1)), ("t2", "termination", dict(z2, port=2))]
    return run_ac(blocks, [["t1.p", "t2.p"]], frames=FR, freqs=list(f), **sim)


def test_renormalised_thru_50_75_analytic():
    res = thru_ac({"z_mode": "z", "r": 50.0}, {"z_mode": "z", "r": 75.0})
    assert res.ports == ["t1", "t2"]
    S = res.s[0]
    s21 = 2 * np.sqrt(50 * 75) / 125
    np.testing.assert_allclose(S, [[0.2, s21], [s21, -0.2]], atol=1e-14)
    np.testing.assert_allclose(res.z_ports, [[50, 75]] * 3)


MM = [("t1", "termination", {"z_mode": "z", "r": 50.0, "port": 1}),
      ("bpf", "bandpass", {"f_center": F0, "bandwidth": 1e9, "order": 3}),
      ("mm", "mismatch", {"gamma_mag": 0.3, "gamma_phase_deg": 50.0}),
      ("t2", "termination", {"z_mode": "z", "r": 75.0, "port": 2})]
MM_CONN = [["t1.p", "bpf.in"], ["bpf.out", "mm.p1"], ["mm.p2", "t2.p"]]


@pytest.mark.parametrize("z2", [{"z_mode": "z", "r": 75.0}, {"z_mode": "z", "r": 30.0, "x": 40.0},
                                {"z_mode": "rlc_series", "r": 40.0, "l": 0.5e-9}])
def test_renormalisation_vs_skrf(z2):
    """S referred to (50 Ω, Z2) equals skrf's power-wave renormalisation of the Z0-referred result;
    to_network() carries the per-port, frequency-dependent z0."""
    blocks = MM[:3] + [("t2", "termination", dict(z2, port=2))]
    f = np.linspace(9e9, 11e9, 21)
    res = run_ac(blocks, MM_CONN, frames=FR, freqs=list(f))
    ref = skrf.Network(frequency=skrf.Frequency.from_f(f, unit="hz"), s=res.s_z0, z0=Z0, s_def="power")
    ref.renormalize(res.z_ports, s_def="power")
    assert np.max(np.abs(res.s - ref.s)) < 1e-12
    np.testing.assert_allclose(res.z_ports[:, 1], imp(**z2).z(f), rtol=1e-14)
    net = res.to_network()
    np.testing.assert_allclose(net.z0, res.z_ports)
    np.testing.assert_allclose(net.s, res.s)
    back = net.copy()
    back.renormalize(Z0, s_def="power")
    assert np.max(np.abs(back.s - res.s_z0)) < 1e-12
    # our renormalisation is invertible as well (complex -> real reference)
    np.testing.assert_allclose(renormalize_power_waves(res.s_z0, np.full(res.z_ports.shape, Z0), res.z_ports), res.s)


def test_renormalised_lossless_unitary_and_reciprocal():
    """Lossless reciprocal network (mismatch + delay-free LC filter) at 50/75 Ω real references:
    renormalised S stays unitary and symmetric."""
    res = run_ac(MM, MM_CONN, frames=FR, f_start=9e9, f_stop=11e9, n_points=31)
    S = res.s
    I = np.eye(2)
    assert np.max(np.abs(S @ np.swapaxes(S.conj(), 1, 2) - I)) < 1e-12
    assert np.max(np.abs(S[:, 0, 1] - S[:, 1, 0])) < 1e-12
    # complex references: still unitary (power waves conserve power)
    blocks = MM[:3] + [("t2", "termination", {"z_mode": "z", "r": 30.0, "x": 40.0, "port": 2})]
    S = run_ac(blocks, MM_CONN, frames=FR, f_start=9e9, f_stop=11e9, n_points=31).s
    assert np.max(np.abs(S @ np.swapaxes(S.conj(), 1, 2) - I)) < 1e-12


def test_attenuator_passive_after_renormalisation():
    blocks = [("t1", "termination", {"z_mode": "z", "r": 75.0, "port": 1}), ("att", "attenuator", {"loss_db": 6.0}),
              ("t2", "termination", {"z_mode": "rlc_parallel", "r": 100.0, "c": 0.3e-12, "port": 2})]
    S = run_ac(blocks, [["t1.p", "att.in"], ["att.out", "t2.p"]], frames=FR, f_start=1e9, f_stop=20e9, n_points=50).s
    assert np.linalg.svd(S, compute_uv=False).max() < 1 + 1e-12


@pytest.mark.parametrize("z2,msg", [({"z_mode": "open"}, "open"), ({"z_mode": "short"}, "short"),
                                    ({"z_mode": "z", "r": 0.0, "x": 30.0}, "Re Z > 0"),
                                    ({"z_mode": "rlc_series", "r": 10.0, "c": 1e-12}, "Re Z > 0")])
def test_invalid_reference_impedance(z2, msg):
    f = (0.0, 10e9) if z2.get("c") else (10e9,)
    with pytest.raises(ValueError, match=msg):
        thru_ac({}, z2, f=f)


def test_duplicate_and_invalid_port_numbers():
    blocks = [("a", "termination", {"port": 1}), ("b", "termination", {"port": 1})]
    with pytest.raises(ValueError, match="duplicate AC port number.*'a', 'b'"):
        run_ac(blocks, [["a.p", "b.p"]], frames=FR, freqs=[F0])
    with pytest.raises(ValueError, match="port number must be >= 1"):
        run_ac([("a", "termination", {"port": 0}), ("b", "termination", {})], [["a.p", "b.p"]], frames=FR, freqs=[F0])


def test_port_resolution_order():
    att = ("att", "attenuator", {"loss_db": 3.0})
    conns = [["src.out", "att.in"], ["att.out", "ld.p"], ["spare.p", "att2.in"], ["att2.out", "spare2.p"]]
    extra = [("att2", "attenuator", {"loss_db": 1.0}), ("spare", "termination", {}), ("spare2", "termination", {})]
    # numbered ports (in number order, unnumbered blocks excluded); a source in AC is its impedance only
    blocks = [("src", "source", {"port": 2, "power_dbm": 10}), att, ("ld", "termination", {"port": 1})] + extra
    res = run_ac(blocks, conns, frames=FR, freqs=[F0])
    assert res.ports == ["ld", "src"]
    assert abs(abs(res.s[0, 0, 1]) - 10 ** (-3 / 20)) < 1e-12
    # explicit sim.ports wins (warning about the ignored numbers)
    res = run_ac(blocks, conns, frames=FR, freqs=[F0], ports=["src", "spare"])
    assert res.ports == ["src", "spare"] and any("ignored" in w for w in res.warnings)
    # legacy default: all one-port source/termination blocks
    blocks = [("src", "source", {}), att, ("ld", "termination", {})] + extra
    res = run_ac(blocks, conns, frames=FR, freqs=[F0])
    assert res.ports == ["src", "ld", "spare", "spare2"]


def test_gamma_ports_stay_referred_to_z0():
    """Legacy Γ-mode port blocks are references at Z0 (their Γ is a load reflection)."""
    res = thru_ac({"gamma_mag": 0.3}, {"gamma_mag": 0.5})
    np.testing.assert_allclose(res.s[0], [[0, 1], [1, 0]], atol=0)
    np.testing.assert_array_equal(res.z_ports, Z0)
    assert res.port_labels == ["Z0 = 50 Ω (Γ port)"] * 2


def test_nf_with_impedance_ports():
    """Attenuator between 75 Ω ports: NF referred to the actual (75 Ω) source = loss seen in a 75 Ω
    system only if the attenuator is matched to 75 Ω; here it is a 50 Ω attenuator, so NF = 10 log10(1/G_A)
    with the available gain G_A of the mismatched chain (passive network at T0)."""
    blocks = [("t1", "termination", {"z_mode": "z", "r": 75.0, "port": 1}), ("att", "attenuator", {"loss_db": 6.0}),
              ("t2", "termination", {"z_mode": "z", "r": 75.0, "port": 2})]
    res = run_ac(blocks, [["t1.p", "att.in"], ["att.out", "t2.p"]], frames=FR, freqs=[F0], noise=True)
    Sz = res.s_z0[0]                                 # att referred to Z0 = the attenuator itself
    gs = gl = 0.2
    s11, s21, s22 = Sz[0, 0], Sz[1, 0], Sz[1, 1]
    gout = s22 + Sz[0, 1] * s21 * gs / (1 - s11 * gs)
    GA = abs(s21) ** 2 * (1 - gs ** 2) / (abs(1 - s11 * gs) ** 2 * (1 - abs(gout) ** 2))
    assert abs(res.nf_db[0] - 10 * np.log10(1 / GA)) < 1e-9
