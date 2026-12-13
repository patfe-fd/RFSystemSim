"""Record (probe) block: an ideal, noiseless, matched thru that marks a stage of the
chain whose waves are stored in the result and offered as a separate data set in
the UI results panel.

    in ──► out        S = [[0, 1], [1, 0]] in every zone

forward wave  = wave travelling in -> out   (a at 'in'  == b at 'out')
reverse wave  = wave travelling out -> in   (a at 'out' == b at 'in')

Inserting a record block does not change the circuit: it adds no reflection, no
loss, no noise and no RNG draws.  Leaving 'out' unconnected turns it into a
matched (Z0) load that records the open end of a chain.
"""
from __future__ import annotations

import numpy as np

from .base import Block, Param


class Record(Block):
    TYPE = "record"
    CATEGORY = "probe"
    DESCRIPTION = ("Record point: ideal matched thru (no loss, no noise). Its forward/reverse waves are "
                   "stored and appear as a selectable data set in the results panel. "
                   "Leave 'out' open to record the end of a chain into Z0.")
    PORTS = ["in", "out"]
    PARAMS = [Param("label", "str", "", help="display name in the results panel (empty = block id)"),
              Param("waves", "choice", "forward", help="which travelling waves to show",
                    choices=["forward", "reverse", "both"]),
              Param("analysis", "choice", "inherit",
                    help="post-processing for this record (inherit = netlist analysis where it applies)",
                    choices=["inherit", "none", "range_fft", "aclr"])]

    def feedthrough(self, n):
        Z = self.ctx.Z
        D = np.zeros((2 * Z, 2 * Z), complex)
        k = np.arange(Z)
        D[k, Z + k] = 1.0          # b_in  = a_out
        D[Z + k, k] = 1.0          # b_out = a_in
        return D

    @property
    def display_name(self):
        return self.p.get("label") or self.name
