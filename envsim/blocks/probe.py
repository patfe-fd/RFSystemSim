"""Record (probe) block: marks a stage of the chain whose waves are stored in the result
and offered as a separate data set in the UI results panel.

Mid-chain ('out' connected): ideal, noiseless, matched thru

    in ──► out        S = [[0, 1], [1, 0]] in every zone

which is the non-loading tap of the simulator (like a SPICE node voltage): it sees both
travelling waves and the node voltage without disturbing the circuit -- no reflection,
no loss, no noise, no RNG draws.

Chain end ('out' left open): the record block *is* the load, as the instrument or ADC
input would be in hardware:

    termination = z0      matched (spectrum analyser, power meter, 50 Ω RF input)
                  high_z  open, Γ = +1 (ADC / oscilloscope input): full reflection, V = 2 a √Z0
                  gamma   custom Γ = gamma_mag · e^{j gamma_phase}

The load is ideal and noiseless (an instrument reading, not a component); use a
'termination' block when the load's own thermal noise matters.

AC mode: same S-matrix (thru or end load), noiseless.  A chain-end record can be named as an
AC port (and is picked up by the default port list): the network S-parameters are referred to
Z0 there, the actual circuit (noise, NF) sees its termination Γ -- like a source/termination
port block.

Quantities (all at port 'in'):
    forward  a_in               wave towards the record point / load      [√W peak]
    reverse  b_in               wave back towards the source              [√W peak]
    voltage  √Z0 · (a_in+b_in)  node voltage                              [V peak]
"""
from __future__ import annotations

import numpy as np

from .base import Block, Param

TERMINATIONS = ["z0", "high_z", "gamma"]


class Record(Block):
    TYPE = "record"
    CATEGORY = "probe"
    DESCRIPTION = ("Record point. Mid-chain: ideal matched thru (no loss, no noise) that taps waves and node voltage. "
                   "Leave 'out' open to terminate the chain in the instrument input (Z0, high-Z or custom Γ). "
                   "Each record appears as a selectable data set in the results panel.")
    PORTS = ["in", "out"]
    PARAMS = [Param("label", "str", "", help="display name in the results panel (empty = block id)"),
              Param("quantity", "choice", "waves", help="waves = forward/reverse power (dBm); voltage = node voltage (dBV rms)",
                    choices=["waves", "voltage"]),
              Param("waves", "choice", "forward", help="which travelling waves to show (quantity = waves)",
                    choices=["forward", "reverse", "both"]),
              Param("termination", "choice", "z0", help="load when 'out' is open: z0 (matched), high_z (Γ=+1), gamma (custom)",
                    choices=TERMINATIONS),
              Param("gamma_mag", "float", 0.0, "", "|Γ| for termination = gamma", min=0, max=1),
              Param("gamma_phase_deg", "float", 0.0, "deg", "∠Γ for termination = gamma"),
              Param("z0", "float", 50.0, "Ω", "reference impedance for the voltage", min=0),
              Param("analysis", "choice", "inherit",
                    help="post-processing for this record (inherit = netlist analysis where it applies)",
                    choices=["inherit", "none", "range_fft", "aclr"])]

    @property
    def is_end(self):
        """True when 'out' is unconnected, i.e. the record block terminates the chain."""
        return self.connected is not None and "out" not in self.connected

    @property
    def gamma(self):
        t = self.p["termination"]
        if t == "high_z":
            return 1.0 + 0j
        if t == "gamma":
            return self.p["gamma_mag"] * np.exp(1j * np.deg2rad(self.p["gamma_phase_deg"]))
        return 0j

    def feedthrough(self, n):
        Z = self.ctx.Z
        D = np.zeros((2 * Z, 2 * Z), complex)
        k = np.arange(Z)
        if self.is_end:
            D[k, k] = self.gamma           # b_in = Γ a_in (instrument input)
            D[Z + k, k] = 1.0              # b_out = a_in: leaves into the unconnected port, unused
        else:
            D[k, Z + k] = 1.0              # b_in  = a_out
            D[Z + k, k] = 1.0              # b_out = a_in
        return D

    # ---- AC (small-signal): same S as the envelope model, noiseless
    def s_matrix(self, f, ctx):
        F = np.size(f)
        S = np.zeros((F, 2, 2), complex)
        if self.is_end:
            S[:, 0, 0] = self.gamma
            S[:, 1, 0] = 1.0
        else:
            S[:, 0, 1] = S[:, 1, 0] = 1.0
        return S

    def noise_correlation(self, f, ctx):
        return np.zeros((np.size(f), 2, 2), complex)

    @property
    def display_name(self):
        return self.p.get("label") or self.name
