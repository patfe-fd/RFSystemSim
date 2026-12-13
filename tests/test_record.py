"""Record block: transparent to the circuit, waves stored, one analysis data set per record."""
import json
import numpy as np
import pytest
import envsim as es
from envsim.analysis import analyze, PROBES_ID

FR = [{"name": "main", "kind": "fixed", "f0": 10e9}]


def net(with_rec, noise=False, rec_params=None):
    blocks = [{"id": "src", "type": "source", "params": {"waveform": "cw", "power_dbm": -10}},
              {"id": "amp", "type": "amplifier", "params": {"gain_db": 20, "model": "rapp", "p1db_out_dbm": 5, "nf_db": 4}},
              {"id": "mm", "type": "mismatch", "params": {"gamma_mag": 0.3}},
              {"id": "load", "type": "termination", "params": {}}]
    conns = [["src.out", "amp.in"], ["amp.out", "mm.p1"], ["mm.p2", "load.p"]]
    if with_rec:
        blocks.insert(2, {"id": "r1", "type": "record", "params": rec_params or {"waves": "both"}})
        conns = [["src.out", "amp.in"], ["amp.out", "r1.in"], ["r1.out", "mm.p1"], ["mm.p2", "load.p"]]
    return {"sim": {"h": 1e-8, "n_steps": 800, "K": 2, "noise": noise, "seed": 3}, "frames": FR,
            "blocks": blocks, "connections": conns, "meta": {"probes": ["load.p"]}}


@pytest.mark.parametrize("noise", [False, True])
def test_record_is_transparent(noise):
    r0 = es.run_netlist(net(False, noise))
    r1 = es.run_netlist(net(True, noise))
    for ref in ("load.p", "amp.out", "amp.in"):
        for z in range(3):
            np.testing.assert_allclose(r1.wave(ref, "b", z), r0.wave(ref, "b", z), rtol=0, atol=1e-12)
            np.testing.assert_allclose(r1.wave(ref, "a", z), r0.wave(ref, "a", z), rtol=0, atol=1e-12)


def test_record_waves():
    r = es.run_netlist(net(True))
    assert r.records == ["r1"]
    fwd, rev = r.record("r1", "forward"), r.record("r1", "reverse")
    np.testing.assert_allclose(fwd, r.wave("amp.out", "b", 1), atol=1e-14)
    np.testing.assert_allclose(rev, r.wave("amp.out", "a", 1), atol=1e-14)
    # reflection from the mismatch: |rev/fwd| = 0.3 in steady state (load matched)
    s = slice(400, None)
    assert abs(np.mean(np.abs(rev[s])) / np.mean(np.abs(fwd[s])) - 0.3) < 0.02
    with pytest.raises(KeyError):
        r.record("amp")


def test_record_datasets():
    d = net(True, rec_params={"label": "PA out", "waves": "both"})
    r = es.run_netlist(d)
    an = analyze(r, d)
    ids = [x["id"] for x in an["datasets"]]
    assert ids == [PROBES_ID, "r1"]
    rec = an["datasets"][1]
    assert rec["label"] == "PA out" and rec["kind"] == "record"
    assert rec["info"]["ports"] == {"in": "amp.out", "out": "mm.p1"}
    names = [t["name"] for t in rec["plots"][0]["traces"]]
    assert any(n.startswith("fwd") for n in names) and any(n.startswith("rev") for n in names)
    assert "zone 1 [dBm]" in rec["metrics"]["P_avg fwd"]
    assert an["plots"] is an["datasets"][0]["plots"]          # backward compatible top level
    json.dumps(an)


def test_open_record_records_chain_end():
    d = net(False)
    d["blocks"].pop()                                       # drop the load ...
    d["connections"].pop()
    d["blocks"].append({"id": "end", "type": "record", "params": {}})
    d["connections"].append(["mm.p2", "end.in"])            # ... and record into Z0 instead
    c = es.Circuit.from_dict(d)
    assert not any("end.out" in w for w in c.validate())
    r = es.run_netlist(d)
    np.testing.assert_allclose(r.record("end"), r.wave("mm.p2", "b", 1), atol=1e-14)
    assert np.allclose(r.wave("mm.p2", "a", 1), 0)          # matched: nothing comes back


def test_record_range_fft_inherit():
    d = json.load(open(__import__("os").path.join(__import__("os").path.dirname(__file__), "..", "examples", "fmcw_radar.json")))
    r = es.run_netlist(d)
    an = analyze(r, d)
    ds = {x["id"]: x for x in an["datasets"]}
    assert ds["rec_beat"]["info"]["analysis"] == "range_fft"   # baseband record inherits the range FFT
    assert ds["rec_tx"]["info"]["analysis"] == "none"
    assert ds["rec_beat"]["metrics"]["peaks"] == ds[PROBES_ID]["metrics"]["peaks"]


# ------------------------------------------------------------ record (thru) -> termination block
def end_net(rec_params, load, noise=False):
    """src -> amp (S22 = -20 dB) -> record 'end' (thru) -> termination 'ld' (load)."""
    blocks = [{"id": "src", "type": "source", "params": {"waveform": "cw", "power_dbm": -30}},
              {"id": "amp", "type": "amplifier", "params": {"gain_db": 20, "model": "linear", "nf_db": 3}},
              {"id": "end", "type": "record", "params": rec_params},
              {"id": "ld", "type": "termination", "params": dict(load, temperature=0)}]
    conns = [["src.out", "amp.in"], ["amp.out", "end.in"], ["end.out", "ld.p"]]
    return {"sim": {"h": 1e-8, "n_steps": 600, "K": 1, "noise": noise, "seed": 5}, "frames": FR,
            "blocks": blocks, "connections": conns, "meta": {}}


@pytest.mark.parametrize("load", [{"z_mode": "open"}, {"gamma_mag": 0.4, "gamma_phase_deg": 60},
                                  {"z_mode": "z", "r": 75.0, "x": -20.0}, {}])
def test_record_before_termination_measures_load(load):
    """Record → termination: the record sees exactly the waves at the load (b = Γ a) and does not
    change the circuit (same waves as the termination alone)."""
    r = es.run_netlist(end_net({"waves": "both"}, load))
    d = end_net({}, load)
    d["blocks"].pop(2)
    d["connections"] = [["src.out", "amp.in"], ["amp.out", "ld.p"]]
    t = es.run_netlist(d)
    np.testing.assert_allclose(r.wave("amp.out", "b"), t.wave("amp.out", "b"), atol=1e-14)
    np.testing.assert_allclose(r.record("end", "reverse"), t.wave("ld.p", "b"), atol=1e-14)
    np.testing.assert_allclose(r.record("end", "forward"), t.wave("ld.p", "a"), atol=1e-14)


def test_high_z_voltage_and_reflection():
    """Record (voltage) → open termination: Γ = +1, V = 2 √Z0 a; standing wave with the amplifier's
    S22 = 0.1:  b_amp = F / (1 - 0.1)."""
    r = es.run_netlist(end_net({"quantity": "voltage"}, {"z_mode": "open"}))
    a, b = r.record("end", "forward"), r.record("end", "reverse")
    np.testing.assert_allclose(b, a, atol=1e-15)
    np.testing.assert_allclose(r.record_voltage("end"), 2 * np.sqrt(50) * a, atol=1e-14)
    m = es.run_netlist(end_net({}, {}))
    ratio = np.abs(r.wave("amp.out", "b")[-1] / m.wave("amp.out", "b")[-1])
    assert abs(ratio - 1 / 0.9) < 1e-9


def test_voltage_dataset_units():
    d = end_net({"quantity": "voltage"}, {})
    d["blocks"][1]["params"]["gain_db"] = 0
    an = analyze(es.run_netlist(d), d)
    rec = an["datasets"][-1]
    assert rec["plots"][0]["ylabel"] == "dBV" and "termination" not in rec["info"]
    assert rec["info"]["ports"] == {"in": "amp.out", "out": "ld.p"}
    # -30 dBm into 50 Ω (amp 0 dB, S11/S22 matched enough): V_rms^2 = P * Z0
    v = rec["metrics"]["V_rms"]["zone 1 [dBV]"]
    p = rec["metrics"]["P_avg fwd"]["zone 1 [dBm]"]
    assert abs(v - (p - 30 + 10 * np.log10(50))) < 0.05


@pytest.mark.parametrize("old", [{"termination": "high_z"}, {"gamma_mag": 0.3}, {"gamma_phase_deg": 10.0}])
def test_removed_record_termination_params_rejected(old):
    d = net(True, rec_params=old)
    with pytest.raises(ValueError, match="record \\(thru\\) → termination"):
        es.run_netlist(d)


# ------------------------------------------------------------ AC mode
def ac_net(rec_end=False, rec_mid=False, load=None):
    """src -> amp -> bpf -> [record 'rec' (thru) ->] termination 'load', optional mid-chain record."""
    blocks = [{"id": "src", "type": "source", "params": {"waveform": "cw", "power_dbm": -30}},
              {"id": "amp", "type": "amplifier", "params": {"gain_db": 15, "model": "linear", "nf_db": 3}},
              {"id": "bpf", "type": "bandpass", "params": {"f_center": 10e9, "bandwidth": 1e9, "order": 3}}]
    conns = [["src.out", "amp.in"], ["amp.out", "bpf.in"]]
    if rec_mid:
        blocks.insert(2, {"id": "mid", "type": "record", "params": {}})
        conns = [["src.out", "amp.in"], ["amp.out", "mid.in"], ["mid.out", "bpf.in"]]
    blocks.append({"id": "load", "type": "termination", "params": dict(load or {}, temperature=0)})
    if rec_end:
        blocks.append({"id": "rec", "type": "record", "params": {"quantity": "voltage"}})
        conns += [["bpf.out", "rec.in"], ["rec.out", "load.p"]]
    else:
        conns.append(["bpf.out", "load.p"])
    return {"sim": {"mode": "ac", "f_start": 9e9, "f_stop": 11e9, "n_points": 41, "noise": True},
            "frames": FR, "blocks": blocks, "connections": conns}


def test_ac_mid_record_transparent():
    r0, r1 = es.run_netlist(ac_net()), es.run_netlist(ac_net(rec_mid=True))
    assert r1.ports == r0.ports == ["src", "load"]          # a thru record is never a port
    np.testing.assert_allclose(r1.s, r0.s, atol=1e-13)
    np.testing.assert_allclose(r1.nf_db, r0.nf_db, atol=1e-10)


@pytest.mark.parametrize("load", [{}, {"gamma_mag": 0.6, "gamma_phase_deg": 20}, {"z_mode": "z", "r": 75.0}])
def test_ac_record_before_termination_port(load):
    """Record (thru) → termination port: identical S, noise and NF to the termination port alone."""
    t, r = es.run_netlist(ac_net(load=load)), es.run_netlist(ac_net(rec_end=True, load=load))
    assert r.ports == t.ports == ["src", "load"]
    np.testing.assert_allclose(r.s, t.s, atol=1e-13)
    np.testing.assert_allclose(r.noise_psd, t.noise_psd, rtol=1e-10, atol=1e-30)
    np.testing.assert_allclose(r.nf_db, t.nf_db, atol=1e-9)


def test_ac_record_rejected_as_port():
    d = ac_net(rec_mid=True)
    d["sim"]["ports"] = ["src", "mid"]
    with pytest.raises(ValueError, match="pure thru"):
        es.run_netlist(d)
