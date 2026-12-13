"""Regression tests for defects found in the independent review."""
import json
import numpy as np
import envsim as es
from envsim.frames import Frame
from envsim.blocks.base import K_BOLTZMANN


def test_frame_t_rep_without_t_ramp():
    f = Frame.from_dict({"name": "c", "kind": "chirp", "f0": 77e9, "slope": 1e14, "t_rep": 10e-6})
    assert np.isfinite(f.phase(np.array([25e-6]))).all()


def _noise_net(block, T_blk, T_glob=290.0):
    return {"sim": {"h": 1e-9, "n_steps": 40000, "K": 1, "noise": True, "temperature": T_glob, "seed": 2},
            "frames": [{"name": "main", "kind": "fixed", "f0": 10e9}],
            "blocks": [{"id": "src", "type": "source", "params": {"waveform": "off", "temperature": 0.0}},
                       {"id": "x", "type": block, "params": ({"loss_db": 10.0} | ({"temperature": T_blk} if T_blk is not None else {}))}],
            "connections": [["src.out", "x.in"]]}


def test_zero_kelvin_attenuator_is_cold():
    r = es.run_netlist(_noise_net("attenuator", 0.0))
    assert np.mean(np.abs(r.wave("x.out")) ** 2) < 1e-3 * 2 * K_BOLTZMANN * 290 / 1e-9


def test_global_temperature_used():
    r = es.run_netlist(_noise_net("attenuator", None, T_glob=1000.0))
    ratio = np.mean(np.abs(r.wave("x.out")) ** 2) / (2 * K_BOLTZMANN * 1000 * 0.9 / 1e-9)
    assert abs(ratio - 1) < 0.05


def test_lossy_delay_line_noise():
    d = _noise_net("delay_line", None)
    d["blocks"][1]["params"] = {"loss_db": 10.0, "tau": 5e-9}
    r = es.run_netlist(d)
    ratio = np.mean(np.abs(r.wave("x.out")[100:]) ** 2) / (2 * K_BOLTZMANN * 290 * 0.9 / 1e-9)
    assert abs(ratio - 1) < 0.05


def test_coupler_passive():
    from envsim.blocks.linear import Coupler
    S = Coupler("c").S()
    assert np.linalg.svd(S, compute_uv=False).max() <= 1 + 1e-12


def test_real_mixer_passband_if_no_mirror():
    d = {"sim": {"h": 2e-9, "n_steps": 4096, "K": 1},
         "frames": [{"name": "rf", "kind": "fixed", "f0": 10e9}, {"name": "lo", "kind": "fixed", "f0": 9e9},
                    {"name": "if", "kind": "fixed", "f0": 1e9}],
         "blocks": [{"id": "s", "type": "source", "params": {"frame": "rf", "offset_hz": 20e6}},
                    {"id": "l", "type": "source", "params": {"frame": "lo", "power_dbm": 5}},
                    {"id": "m", "type": "mixer", "params": {"rf_frame": "rf", "lo_frame": "lo", "if_frame": "if", "iq": False}}],
         "connections": [["s.out", "m.rf"], ["l.out", "m.lo"]]}
    r = es.run_netlist(d)
    f, P = r.spectrum("m.if")
    assert P[np.argmin(abs(f - 20e6))] - P[np.argmin(abs(f + 20e6))] > 60


def test_sim_round_trip():
    d = json.load(open("examples/fmcw_radar.json"))
    c = es.Circuit.from_dict(d)
    assert c.to_dict()["sim"] == d["sim"]
