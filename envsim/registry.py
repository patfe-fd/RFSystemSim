"""Block type registry: the single place a UI (or a netlist parser) looks up blocks."""
from .blocks.linear import (Termination, Attenuator, Mismatch, Splitter, Circulator, Coupler,
                            BandpassFilter, TouchstoneBlock, IFFilter, BasebandGain)
from .blocks.delay import DelayLine, RadarChannel
from .blocks.sources import SignalSource
from .blocks.nonlinear import Amplifier
from .blocks.mixer import Mixer
from .blocks.probe import Record
from .frames import FRAME_SCHEMA

BLOCK_TYPES = {cls.TYPE: cls for cls in [
    SignalSource, Termination, Attenuator, Mismatch, Splitter, Circulator, Coupler,
    BandpassFilter, TouchstoneBlock, DelayLine, RadarChannel, Amplifier, Mixer, IFFilter, BasebandGain, Record]}


def register(cls):
    """Decorator for user-defined blocks: @register class MyBlock(Block): ..."""
    BLOCK_TYPES[cls.TYPE] = cls
    return cls


def catalog():
    """JSON-serialisable description of all block types and frame parameters."""
    from .ac import AC_SIM_SCHEMA
    return {"blocks": [c.schema() for c in BLOCK_TYPES.values()], "frame": FRAME_SCHEMA, "ac_sim": AC_SIM_SCHEMA}
