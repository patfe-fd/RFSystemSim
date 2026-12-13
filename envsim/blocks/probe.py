"""Record (probe) block: marks a stage of the chain whose waves are stored in the result
and offered as a separate data set in the UI results panel.

The record block is a pure measurement thru: ideal, noiseless, matched

    in ──► out        S = [[0, 1], [1, 0]] in every zone (envelope and AC mode)

i.e. the non-loading tap of the simulator (like a SPICE node voltage): it sees both travelling
waves and the node voltage without disturbing the circuit -- no reflection, no loss, no noise,
no RNG draws.  Loading is the job of a 'termination' block behind it (record → termination,
e.g. an ADC input as rlc_parallel 1 kΩ ‖ 2 pF, or z_mode 'open').  An unconnected 'out' ends
into matched Z0 like any unconnected port, so quick probing still works.

Quantities (all at port 'in'):
    forward  a_in               wave towards the record point / load      [√W peak]
    reverse  b_in               wave back towards the source              [√W peak]
    voltage  √Z0 · (a_in+b_in)  node voltage                              [V peak]
"""
from __future__ import annotations

import numpy as np

from .base import Block, Param

REMOVED_PARAMS = ("termination", "gamma_mag", "gamma_phase_deg")


class Record(Block):
    TYPE = "record"
    CATEGORY = "probe"
    DESCRIPTION = ("Record point: ideal matched thru (no loss, no noise) that taps waves and node voltage. "
                   "Load it with a termination block behind it (open 'out' = matched Z0). "
                   "Each record appears as a selectable data set in the results panel.")
    PORTS = ["in", "out"]
    PARAMS = [Param("label", "str", "", help="display name in the results panel (empty = block id)"),
              Param("quantity", "choice", "waves", help="waves = forward/reverse power (dBm); voltage = node voltage (dBV rms)",
                    choices=["waves", "voltage"]),
              Param("waves", "choice", "forward", help="which travelling waves to show (quantity = waves)",
                    choices=["forward", "reverse", "both"]),
              Param("z0", "float", 50.0, "Ω", "reference impedance for the voltage", min=0),
              Param("analysis", "choice", "inherit",
                    help="post-processing for this record (inherit = netlist analysis where it applies)",
                    choices=["inherit", "none", "range_fft", "aclr"])]

    def __init__(self, name, **params):
        old = [k for k in REMOVED_PARAMS if k in params]
        if old:
            raise ValueError(f"record '{name}': parameter(s) {old} were removed -- the record block is now a pure "
                             f"thru; model the load as record (thru) → termination block (e.g. z_mode 'open' "
                             f"for high-Z, or 'gamma' / 'rlc_parallel')")
        super().__init__(name, **params)

    def feedthrough(self, n):
        Z = self.ctx.Z
        D = np.zeros((2 * Z, 2 * Z), complex)
        k = np.arange(Z)
        D[k, Z + k] = 1.0              # b_in  = a_out
        D[Z + k, k] = 1.0              # b_out = a_in
        return D

    # ---- AC (small-signal): same thru S as the envelope model, noiseless
    def s_matrix(self, f, ctx):
        S = np.zeros((np.size(f), 2, 2), complex)
        S[:, 0, 1] = S[:, 1, 0] = 1.0
        return S

    def noise_correlation(self, f, ctx):
        return np.zeros((np.size(f), 2, 2), complex)

    @property
    def display_name(self):
        return self.p.get("label") or self.name
