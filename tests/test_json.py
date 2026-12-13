import glob, json, os
import numpy as np, pytest
import envsim as es

EX = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "..", "examples", "*.json")))


def test_catalog_serialisable():
    s = json.dumps(es.catalog())
    assert "amplifier" in s and "mixer" in s


@pytest.mark.parametrize("path", EX, ids=[os.path.basename(p) for p in EX])
def test_example_roundtrip_and_run(path):
    d = json.load(open(path))
    c = es.Circuit.from_dict(d)
    d2 = json.loads(json.dumps(c.to_dict(), default=lambda o: o.item() if hasattr(o, "item") else None))
    c2 = es.Circuit.from_dict(d2)
    assert [b.to_dict() for b in c.blocks.values()] == [b.to_dict() for b in c2.blocks.values()]
    assert c.connections == c2.connections
    assert c2.sim == d.get("sim", {})
    if d.get("sim", {}).get("mode") == "ac":
        r = es.run_netlist(d2)
        assert np.all(np.isfinite(r.s))
        json.dumps(r.to_dict())
        return
    sim = dict(d.get("sim", {}))
    sim["n_steps"] = min(sim.get("n_steps", 2000), 600)
    d2["sim"] = sim
    r = es.run_netlist(d2)
    for ref in r.ports:
        assert np.all(np.isfinite(r.wave(ref, "b")))
    json.dumps(r.to_dict(max_points=200))


def test_catalog_symbol_hook():
    cat = {b["type"]: b for b in es.catalog()["blocks"]}
    assert all("symbol" in b for b in cat.values())          # built-ins: None -> UI built-in symbol
    from envsim.blocks.linear import Attenuator

    class Pad(Attenuator):
        TYPE = "pad_test"
        SYMBOL = {"body": ["M-18,-12 h36 v24 h-36 Z"], "ports": {"in": [[-30, 0], [-18, 0]], "out": [[30, 0], [18, 0]]}}
    assert json.loads(json.dumps(Pad.schema()))["symbol"]["ports"]["out"] == [[30, 0], [18, 0]]
