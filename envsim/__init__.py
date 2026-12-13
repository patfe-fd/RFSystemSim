"""envsim — envelope-domain block simulator for transceiver front-ends.

Implements the concept "Envelope-Domain Simulation of Transceiver Front-Ends"
(complex envelopes per harmonic zone, power-wave interconnection, exact FOH
recursion for rational linear blocks, per-step mini harmonic balance for
nonlinear blocks, chirp-following carrier frame for FMCW).
"""
from .frames import Frame, BASEBAND
from .circuit import Circuit
from .simulator import Simulator, SimConfig
from .results import Result, spectrum, psd, range_fft, dbm
from .registry import BLOCK_TYPES, catalog, register
from .blocks.base import Block, Param
from .blocks.linear import PoleResidue, LinearBlock, RationalBlock

__version__ = "0.1.0"


def run_netlist(d, progress=None):
    """Run a JSON-style netlist dict {'sim':..., 'frames':..., 'blocks':..., 'connections':...}."""
    circ = Circuit.from_dict(d)
    cfg = SimConfig.from_dict(d.get("sim", {}))
    return Simulator(circ, cfg).run(progress=progress)
