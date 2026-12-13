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
    sim = dict(d.get("sim", {}))
    sim["n_steps"] = min(sim.get("n_steps", 2000), 600)
    d2["sim"] = sim
    r = es.run_netlist(d2)
    for ref in r.ports:
        assert np.all(np.isfinite(r.wave(ref, "b")))
    json.dumps(r.to_dict(max_points=200))
