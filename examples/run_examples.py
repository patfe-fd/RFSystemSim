"""Run all example netlists and write PNG plots + a metrics summary.

    python examples/run_examples.py            # all
    python examples/run_examples.py fmcw_radar # one
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import envsim as es                       # noqa: E402
from envsim.analysis import analyze       # noqa: E402

HERE = Path(__file__).parent
OUT = HERE / "out"


def run(path: Path):
    net = json.loads(path.read_text())
    res = es.run_netlist(net)
    an = res.to_dict() if getattr(res, "mode", None) == "ac" else analyze(res, net)
    OUT.mkdir(exist_ok=True)
    figure(an["plots"], net["name"], OUT / f"{path.stem}.png")
    for ds in an.get("datasets", [])[1:]:              # one figure per record block (transient)
        figure(ds["plots"], f"{net['name']} — record {ds['label']}", OUT / f"{path.stem}__{ds['id']}.png")
    print(f"{path.stem:28s} {an['summary']['runtime_s']:6.2f} s  metrics={json.dumps(an['metrics'])}")
    return an


def figure(plots, title, out):
    plots = [p for p in plots if p["traces"]]
    fig, axes = plt.subplots(len(plots), 1, figsize=(9, 3.2 * len(plots)), squeeze=False)
    axes = axes[:, 0]
    for ax, p in zip(axes, plots):
        if p.get("kind") == "smith":
            import numpy as np
            th = np.linspace(0, 2 * np.pi, 361)
            ax.plot(np.cos(th), np.sin(th), color="0.6", lw=0.8)
            ax.axhline(0, color="0.8", lw=0.6)
            ax.set_aspect("equal")
        for tr in p["traces"]:
            ax.plot(tr["x"], tr["y"], lw=0.9, label=tr["name"])
        ax.set_title(p["title"]); ax.set_xlabel(p["xlabel"]); ax.set_ylabel(p["ylabel"])
        ax.grid(alpha=0.3); ax.legend(fontsize=7)
        if "Range" in p["title"] or "spectra" in p["title"]:
            ymax = max(max(t["y"]) for t in p["traces"])
            ax.set_ylim(ymax - 120, ymax + 5)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    names = sys.argv[1:]
    for p in sorted(HERE.glob("*.json")):
        if not names or p.stem in names:
            run(p)
