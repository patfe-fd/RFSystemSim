import numpy as np
import envsim as es

K_B = 1.380649e-23


def run(blocks, conns, frames=None, **sim):
    d = {"sim": sim, "frames": frames or [{"name": "main", "kind": "fixed", "f0": 77e9}],
         "blocks": [{"id": i, "type": t, "params": p} for i, t, p in blocks],
         "connections": conns}
    return es.run_netlist(d)


def amp_of(p_dbm):
    return np.sqrt(2 * 10 ** ((p_dbm - 30) / 10))
