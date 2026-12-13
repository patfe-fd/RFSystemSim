"""Small web UI for envsim (standard library only).

    python -m envsim.ui            # http://127.0.0.1:8765

API (JSON):
    GET  /api/catalog              block types + parameter schemas
    GET  /api/examples             example netlists
    POST /api/validate  netlist    -> {"ok", "warnings" | "error"}
    POST /api/run       netlist    -> {"job": id}
    GET  /api/job/<id>             -> {"state", "progress", "result" | "error"}
"""
from __future__ import annotations

import json
import sys
import threading
import traceback
import uuid
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path

import numpy as np

from .. import Circuit, SimConfig, Simulator, catalog
from ..analysis import analyze
from ..ac import ACConfig, ACAnalysis, analyze_ac

STATIC = Path(__file__).parent / "static"
EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
JOBS: dict = {}
PLOTLY_CDN = "https://cdn.jsdelivr.net/npm/plotly.js-dist-min@2.35.2/plotly.min.js"


def _plotly_path():
    """Serve plotly.js offline if available (static/vendor or the 'plotly' Python package)."""
    cand = [STATIC / "vendor" / "plotly.min.js"]
    try:
        import plotly
        cand.append(Path(plotly.__file__).parent / "package_data" / "plotly.min.js")
    except ImportError:
        pass
    return next((c for c in cand if c.exists()), None)
MAX_STEPS = 200_000
MAX_AC_POINTS = 20_001
MAX_AC_CELLS = 4_000_000          # F * M^2 bound: the solver holds a few dense (F, M, M) complex arrays


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return v if np.isfinite(v) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    return o


def _run_job(jid, net):
    job = JOBS[jid]
    try:
        circ = Circuit.from_dict(net)
        mode = str((net.get("sim") or {}).get("mode") or "transient").lower()
        if mode == "ac":
            acfg = ACConfig.from_dict(net.get("sim", {}))
            n = len(acfg.freqs) if isinstance(acfg.freqs, (list, tuple)) else int(acfg.n_points)
            if n > MAX_AC_POINTS:
                raise ValueError(f"AC points {n} > UI limit {MAX_AC_POINTS}")
            M = sum(b.n_ports for b in circ.blocks.values())
            if n * M * M > MAX_AC_CELLS:
                raise ValueError(f"AC problem too large for the UI: {n} points x {M}^2 ports > {MAX_AC_CELLS} "
                                 f"(reduce n_points)")
            res = ACAnalysis(circ, acfg).run()
            job["progress"] = 1.0
            job["result"] = _clean(analyze_ac(res))
            job["state"] = "done"
            return
        if mode != "transient":
            raise ValueError(f"unknown sim.mode '{mode}'")
        cfg = SimConfig.from_dict(net.get("sim", {}))
        if cfg.K > 7:
            raise ValueError("K > 7 not allowed in the UI")
        if cfg.n_steps > MAX_STEPS:
            raise ValueError(f"n_steps {cfg.n_steps} > UI limit {MAX_STEPS}")
        sim = Simulator(circ, cfg)

        def prog(i, n):
            job["progress"] = i / n
        res = sim.run(progress=prog)
        job["result"] = _clean(analyze(res, net))
        job["state"] = "done"
    except Exception as e:  # report to UI
        job["state"] = "error"
        job["error"] = f"{type(e).__name__}: {e}"
        job["trace"] = traceback.format_exc(limit=4)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _json(self, obj, code=200):
        body = json.dumps(_clean(obj)).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        n = int(self.headers.get("Content-Length", 0) or 0)
        if n <= 0 or n > 5_000_000:
            return {}
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self):
        p = self.path.split("?")[0]
        if p in ("/", "/index.html"):
            body = (STATIC / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif p == "/symbols.js":
            body = (STATIC / "symbols.js").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "application/javascript; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif p == "/plotly.min.js":
            src = _plotly_path()
            if src is None:
                self.send_response(302)
                self.send_header("Location", PLOTLY_CDN)
                self.end_headers()
                return
            body = src.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "application/javascript")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=86400")
            self.end_headers()
            self.wfile.write(body)
        elif p == "/api/catalog":
            self._json(catalog())
        elif p == "/api/examples":
            ex = []
            for f in sorted(EXAMPLES.glob("*.json")):
                try:
                    d = json.loads(f.read_text())
                    ex.append({"file": f.stem, "name": d.get("name", f.stem), "netlist": d})
                except Exception:
                    pass
            self._json(ex)
        elif p.startswith("/api/job/"):
            job = JOBS.get(p.rsplit("/", 1)[-1])
            if not job:
                return self._json({"error": "unknown job"}, 404)
            self._json({k: v for k, v in job.items() if k != "thread"})
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        p = self.path
        try:
            net = self._body()
        except Exception as e:
            return self._json({"error": f"bad JSON: {e}"}, 400)
        if p == "/api/validate":
            try:
                c = Circuit.from_dict(net)
                if str((net.get("sim") or {}).get("mode") or "transient").lower() == "ac":
                    ACConfig.from_dict(net.get("sim", {})).frequencies()
                self._json({"ok": True, "warnings": c.validate()})
            except Exception as e:
                self._json({"ok": False, "error": f"{type(e).__name__}: {e}"})
        elif p == "/api/run":
            for old in list(JOBS)[:-20]:
                if JOBS[old]["state"] != "running":
                    JOBS.pop(old, None)
            jid = uuid.uuid4().hex[:10]
            JOBS[jid] = {"state": "running", "progress": 0.0}
            th = threading.Thread(target=_run_job, args=(jid, net), daemon=True)
            th.start()
            self._json({"job": jid})
        else:
            self._json({"error": "not found"}, 404)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="envsim web UI")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args(argv)
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f"envsim UI on http://{a.host}:{a.port}  (Ctrl+C to stop)", file=sys.stderr)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
