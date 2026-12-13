"""Netlist (blocks + wave connections + frames), JSON round-trip for the UI."""
from __future__ import annotations

import json
import numpy as np

from .frames import Frame, BASEBAND
from .registry import BLOCK_TYPES


class Circuit:
    def __init__(self, name="circuit"):
        self.name = name
        self.blocks: dict = {}
        self.connections: list[tuple[str, str]] = []
        self.frames: dict = {"main": Frame(), "bb": BASEBAND}
        self.meta: dict = {}
        self.sim: dict = {}

    # ------------------------------------------------------------ building
    def add_frame(self, frame: Frame):
        self.frames[frame.name] = frame
        return frame

    def add(self, block):
        if block.name in self.blocks:
            raise ValueError(f"duplicate block id '{block.name}'")
        self.blocks[block.name] = block
        return block

    def connect(self, p1: str, p2: str):
        self.connections.append((p1, p2))

    def split(self, ref):
        blk, port = ref.split(".")
        b = self.blocks[blk]
        if port not in b.ports:
            raise ValueError(f"block '{blk}' has no port '{port}' (ports: {b.ports})")
        return b, b.ports.index(port)

    def validate(self):
        used = {}
        msgs = []
        for p1, p2 in self.connections:
            for p in (p1, p2):
                if p in used:
                    raise ValueError(f"port {p} connected twice")
                used[p] = True
            (b1, i1), (b2, i2) = self.split(p1), self.split(p2)
            f1, f2 = b1.port_frame(b1.ports[i1]), b2.port_frame(b2.ports[i2])
            if f1 != f2:
                raise ValueError(f"frame mismatch: {p1} ({f1}) <-> {p2} ({f2})")
        for b in self.blocks.values():
            if b.TYPE == "record" and b.p["termination"] != "z0" and f"{b.name}.out" in used:
                msgs.append(f"{b.name}: termination '{b.p['termination']}' ignored ('out' is connected, record acts as thru)")
            for port in b.ports:
                ref = f"{b.name}.{port}"
                if ref not in used and not (b.TYPE == "record" and port == "out"):   # open record = Z0 sink
                    msgs.append(f"{ref} unconnected (terminated in Z0)")
        return msgs

    # ------------------------------------------------------------ json
    def to_dict(self):
        return {"name": self.name, "sim": self.sim,
                "frames": [f.to_dict() for k, f in self.frames.items() if k != "bb"],
                "blocks": [b.to_dict() for b in self.blocks.values()],
                "connections": [list(c) for c in self.connections],
                "meta": self.meta}

    @classmethod
    def from_dict(cls, d):
        c = cls(d.get("name", "circuit"))
        for fd in d.get("frames", []):
            c.add_frame(Frame.from_dict(fd))
        for bd in d["blocks"]:
            typ = bd["type"]
            if typ not in BLOCK_TYPES:
                raise ValueError(f"unknown block type '{typ}'")
            c.add(BLOCK_TYPES[typ](bd["id"], **bd.get("params", {})))
        for p1, p2 in d.get("connections", []):
            c.connect(p1, p2)
        c.meta = d.get("meta", {})
        c.sim = d.get("sim", {})
        return c

    @classmethod
    def load(cls, path):
        with open(path) as fh:
            return cls.from_dict(json.load(fh))

    def save(self, path):
        with open(path, "w") as fh:
            json.dump(self.to_dict(), fh, indent=2, default=_json_default)


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    raise TypeError(type(o))
