#!/usr/bin/env python3
# coding: utf-8
"""
WrapRec live dashboard: one page showing what ./run_baseline.sh / ./run_improved.sh are doing right now.

Started automatically by both run scripts; it can also run on its own:
    python scripts/dashboard.py [--port 8765] [--host 127.0.0.1] [--live_dir reports/live]
(--port is the first port tried; a busy one is skipped and the next is used, until one is free)

It is a read-only viewer (Python standard library only). It reads the launcher queue and worker snapshots,
or state.json for a standalone run. Live state, saved results, diagrams and significance tests are sent to
scripts/dashboard.html over Server-Sent Events (the page falls back to polling /api/snapshot).

Remote machine: ssh -L 8765:127.0.0.1:8765 <host>, then open http://127.0.0.1:8765.
"""

import argparse
import ast
import glob
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))
REPORTS = os.path.join(ROOT, "reports")
sys.path.insert(0, os.path.join(ROOT, "src"))
from utils import results_store  # noqa: E402  (stdlib only; no torch needed)
from utils.significance import has_paired_scores, report_mismatch

METRIC_KEYS = (
    "recall@10",
    "recall@20",
    "recall@50",
    "ndcg@10",
    "ndcg@20",
    "ndcg@50",
    "precision@20",
    "map@20",
)


def read_json(path, default=None):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def mtime(path):
    try:
        return os.stat(path).st_mtime_ns
    except OSError:
        return 0


def pid_alive(pid):
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except Exception:  # PermissionError etc.: it exists
        return True


def static_wrappers():
    """{name: {side, doc, modules}} read from src/wrappers/*.py without importing torch: the registered name, ``side``
    (inherited through base classes) and the docstring. Used to draw a diagram of a cell that was not trained now.
    """
    classes = {}
    for path in glob.glob(os.path.join(ROOT, "src", "wrappers", "*.py")):
        try:
            tree = ast.parse(open(path, encoding="utf-8").read())
        except (OSError, SyntaxError):
            continue
        for n in tree.body:
            if not isinstance(n, ast.ClassDef):
                continue
            info = {
                "bases": [getattr(b, "id", getattr(b, "attr", "")) for b in n.bases],
                "name": None,
                "side": None,
                "doc": (ast.get_docstring(n) or "").split("\n")[0][:140],
                "modules": [],
            }
            for d in n.decorator_list:
                if (
                    isinstance(d, ast.Call)
                    and getattr(d.func, "id", "") == "register_wrapper"
                    and d.args
                    and isinstance(d.args[0], ast.Constant)
                ):
                    info["name"] = d.args[0].value
            for b in n.body:
                if (
                    isinstance(b, ast.Assign)
                    and any(getattr(t, "id", "") == "side" for t in b.targets)
                    and isinstance(b.value, ast.Constant)
                ):
                    info["side"] = b.value.value
                if isinstance(b, ast.FunctionDef) and b.name == "__init__":
                    for a in ast.walk(
                        b
                    ):  # self.<attr> = SomeModule(...): the wrapper's own sub-modules
                        if isinstance(a, ast.Assign) and isinstance(a.value, ast.Call):
                            fn = getattr(
                                a.value.func, "id", getattr(a.value.func, "attr", "")
                            )
                            for t in a.targets:
                                if (
                                    isinstance(t, ast.Attribute)
                                    and getattr(t.value, "id", "") == "self"
                                    and fn[:1].isupper()
                                    and fn not in ("Parameter", "TrainSet")
                                    and t.attr != "backbone"
                                ):
                                    info["modules"].append(t.attr)
            classes[n.name] = info

    def side_of(c, depth=0):
        info = classes.get(c)
        if not info or depth > 8:
            return "output"
        return info["side"] or next(
            (side_of(b, depth + 1) for b in info["bases"] if b in classes), "output"
        )

    return {
        i["name"]: {
            "side": side_of(c),
            "doc": i["doc"],
            "modules": sorted(set(i["modules"])),
        }
        for c, i in classes.items()
        if i["name"]
    }


def static_levels(wr, wrappers):
    """Wrapper stack of a mode as describe_model() would report it (outermost first), without parameter counts."""
    names = [] if wr == "raw" else wr.split("+")
    return [
        {
            "name": n,
            "cls": n,
            "side": wrappers.get(n, {}).get("side", "output"),
            "params": None,
            "modules": wrappers.get(n, {}).get("modules", []),
            "doc": wrappers.get(n, {}).get("doc", ""),
        }
        for n in reversed(names)
    ]


class Snapshot:
    """Everything the page needs in one JSON document; rebuilt only when an input file changed."""

    def __init__(self, live_dir, reports_dir=REPORTS):
        self.live_dir = live_dir
        self.reports_dir = reports_dir
        self.state_path = os.path.join(live_dir, "state.json")
        self.manifest_path = os.path.join(live_dir, "run.json")
        self.history_path = os.path.join(
            reports_dir, "benchmark_history.json"
        )  # legacy single file, still read
        self.graphs_path = os.path.join(reports_dir, "model_graphs.json")
        self._lock = threading.Lock()
        self._cache = (
            {}
        )  # wrapper -> (signature, version, doc); one entry per viewed wrapper
        self._workers = {}  # shard path -> (mtime, last snapshot)

    def _inputs(self, wrapper):
        paths = [self.history_path, self.graphs_path]
        for mode in {
            "raw",
            wrapper or "raw",
        }:  # the stored results: history, <stem>.json, <stem>.md
            paths += [
                os.path.join(self.reports_dir, results_store.json_stem(mode) + ".json"),
                os.path.join(self.reports_dir, results_store.stem(mode) + ".md"),
            ]
        paths += sorted(glob.glob(os.path.join(ROOT, "src", "wrappers", "*.py")))
        if wrapper and wrapper != "raw":
            paths.append(
                os.path.join(self.reports_dir, f"{wrapper.replace('+', '_')}_significance.json")
            )
        return paths

    def _run_state(self, manifest, alive):
        """Merge independently written cell snapshots in the launcher's queue order."""
        queue, cells, active, stamps = [], {}, [], []
        for job in manifest.get("queue", []):
            key = job["key"]
            number = job.get("worker")
            state = {}
            if number is not None:
                path = os.path.join(self.live_dir, "workers", str(number), "state.json")
                stamp = mtime(path)
                stamps.append((number, stamp))
                cached = self._workers.get(path)
                if cached is None or cached[0] != stamp:
                    cached = self._workers[path] = (stamp, read_json(path, {}) or {})
                state = cached[1]

            result = state.get("cells", {}).get(key)
            code = job.get("exit_code")
            if (code is not None and code != 0) or (
                not alive and number is not None and not result and code is None
            ):
                status = "failed"
            elif result:
                cells[key] = result
                status = result.get("status_kind", "done")
            elif code == 0:
                status = "done"
            elif number is not None:
                status = "running"
                current = state.get("current") or {
                    "key": key,
                    "dataset": job["dataset"],
                    "model": job["model"],
                    "phase": "starting",
                    "started": job["started"],
                    "curve": [],
                    "epoch": 0,
                    "batch": 0,
                    "total_epochs": "?",
                }
                active.append(dict(current, device=state.get("device")))
            else:
                status = "pending"
            queue.append(
                {k: job[k] for k in ("key", "dataset", "model")} | {"status": status}
            )

        devices = dict.fromkeys(c["device"] for c in active if c["device"])
        if not devices:
            devices = dict.fromkeys(
                doc["device"] for _, doc in self._workers.values() if doc.get("device")
            )
        state = {
            k: manifest[k] for k in ("session", "started", "wrapper", "pid", "jobs")
        }
        state.update(
            queue=queue,
            cells=cells,
            active=active,
            current=active[0] if active else None,
            device=" / ".join(devices),
            finished=all("exit_code" in job for job in manifest["queue"]),
        )
        return state, tuple(stamps)

    def get(self, wrapper=None):
        """-> (version, doc). The version changes whenever an input file changed (or the process liveness did)."""
        with self._lock:
            # Capture each timestamp before reading its file. If a writer replaces it
            # during the read, the next poll still notices the newer timestamp.
            stamp = mtime(self.manifest_path)
            manifest = read_json(self.manifest_path) if stamp else None
            if manifest:
                alive = pid_alive(manifest["pid"])
                state, shards = self._run_state(manifest, alive)
                state_sig = (stamp, shards)
            else:
                state_sig = mtime(self.state_path)
                state = read_json(self.state_path, {}) or {}
                alive = pid_alive(state.get("pid"))
            wr = wrapper or state.get("wrapper") or "raw"
            sig = (alive, state_sig, tuple(mtime(p) for p in self._inputs(wr)))
            old = self._cache.get(wr)
            if old is None or old[0] != sig:
                version = (old[1] + 1) if old else 1
                old = (sig, version, self._build(state, wr, alive))
                self._cache[wr] = old
            return old[1], old[2]

    def _build(self, state, wr, alive):
        history = read_json(self.history_path, []) or []
        wrappers = static_wrappers()
        files = {
            stem if stem in wrappers else stem.replace('_', '+')
            for p in glob.glob(os.path.join(self.reports_dir, "*_results.*"))
            if p.endswith(('.json', '.md'))
            for stem in [os.path.basename(p).rsplit('_results.', 1)[0]]
        }
        files.discard(
            "baseline"
        )  # baseline_results.json is the raw mode, not a wrapper
        modes = sorted(
            {r.get("feature_mode", "raw") for r in history} | {"raw"} | files
        )
        fields = METRIC_KEYS + (
            "status",
            "epochs",
            "time_taken",
            "time_sec",
            "best_valid_r20",
        )

        def index(
            mode,
        ):  # stored results of a mode: its results json, legacy history, then the report table
            return {
                f"{r['dataset']}/{r['model']}": {k: r.get(k) for k in fields}
                for r in results_store.load_results(self.reports_dir, mode).values()
            }

        baseline = index('raw')
        results = index(wr) if wr != 'raw' else {}
        sig, sig_issues = {}, {}
        if wr != "raw":
            raw = (
                read_json(
                    os.path.join(self.reports_dir, f"{wr.replace('+', '_')}_significance.json"),
                    {},
                )
                or {}
            )
            for c in raw.values():
                if c.get('split', 'test') != 'test':
                    continue
                key = f"{c['dataset']}/{c['model']}"
                wrapped = results.get(key)
                if wr == state.get('wrapper'):
                    wrapped = (state.get('cells', {}).get(key) or {}).get('record') or wrapped
                if not has_paired_scores(c):
                    sig_issues[key] = {'status': c.get('status'), 'reason': c.get('reason')}
                elif reason := report_mismatch(c, baseline.get(key), wrapped):
                    sig_issues[key] = {'status': 'report_mismatch', 'reason': reason}
                else:
                    sig[key] = {m: c[m] for m in ('recall@20', 'ndcg@20')}
        graphs = {
            k.split("|")[0]: g
            for k, g in (read_json(self.graphs_path, {}) or {}).items()
            if k.split("|")[1:] == [wr]
        }  # diagrams of cells built before (real parameter counts)
        return {
            "state": state,
            "wrapper": wr,
            "alive": alive,
            "modes": modes,
            "baseline": baseline,
            "results": results,
            "significance": sig,
            "significance_issues": sig_issues,
            "graphs": graphs,
            "static_levels": static_levels(
                wr, wrappers
            ),  # fallback structure for cells never built here
        }


def make_handler(snapshot, curves_dir):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):  # keep the log file quiet
            pass

        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj).encode(), "application/json")

        def do_GET(self):
            url = urlparse(self.path)
            q = parse_qs(url.query)
            wrapper = (q.get("wrapper") or [None])[0]
            try:
                if url.path in ("/", "/index.html"):
                    with open(os.path.join(HERE, "dashboard.html"), "rb") as f:
                        self._send(200, f.read(), "text/html; charset=utf-8")
                elif url.path.startswith(
                    "/fonts/"
                ):  # the bundled Ubuntu font (works offline)
                    name = os.path.basename(url.path)
                    fp = os.path.join(HERE, "fonts", name)
                    if not name.endswith(".woff2") or not os.path.isfile(fp):
                        return self._json({"error": "not found"}, 404)
                    with open(fp, "rb") as f:
                        body = f.read()
                    self._send(200, body, "font/woff2")
                elif url.path == "/api/snapshot":
                    version, doc = snapshot.get(wrapper)
                    self._json(dict(doc, version=version, server_time=time.time()))
                elif (
                    url.path == "/api/curve"
                ):  # finished cell's saved curve: ?model=&dataset=&tag=
                    name = "-".join(
                        (q.get(k) or [""])[0] for k in ("model", "dataset", "tag")
                    )
                    if "/" in name or ".." in name:
                        return self._json({"error": "bad name"}, 400)
                    self._json(
                        read_json(
                            os.path.join(curves_dir, name + ".json"), {"curve": []}
                        )
                    )
                elif url.path == "/events":
                    self._events(wrapper)
                else:
                    self._json({"error": "not found"}, 404)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:
                try:
                    self._json({"error": f"{type(e).__name__}: {e}"}, 500)
                except Exception:
                    pass

        def _events(self, wrapper):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            seen, last = -1, 0.0
            while True:
                version, doc = snapshot.get(wrapper)
                now = time.time()
                if (
                    version != seen or now - last > 5
                ):  # also a heartbeat, so the page can tell the server is up
                    self.wfile.write(
                        b"data: "
                        + json.dumps(
                            dict(doc, version=version, server_time=now)
                        ).encode()
                        + b"\n\n"
                    )
                    self.wfile.flush()
                    seen, last = version, now
                time.sleep(0.4)

    return Handler


def serve(args):
    import signal
    import socket
    import shutil

    args.live_dir = args.live_dir or os.path.join(args.reports_dir, 'live')
    os.makedirs(args.live_dir, exist_ok=True)
    curves = (
        args.curves_dir
        or os.environ.get("CRAFT_CURVES_DIR")
        or os.path.join(args.live_dir, "curves")
    )
    handler = make_handler(Snapshot(args.live_dir, args.reports_dir), curves)
    server = None
    for port in range(
        args.port, 65536
    ):  # a busy port is not fatal: keep incrementing until one is free
        try:
            server = ThreadingHTTPServer((args.host, port), handler)
            break
        except OSError:
            continue
    if server is None:
        sys.exit(f"no free port from {args.port} up")
    server.daemon_threads = True
    port = server.server_address[1]
    with open(
        os.path.join(args.live_dir, "dashboard.pid"), "w"
    ) as f:  # read by scripts/run_queue.py
        f.write(f"{os.getpid()} {port}")
    print(
        f"WrapRec dashboard on http://{args.host}:{port}  (state: {args.live_dir})",
        flush=True,
    )

    def stop(*_):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    if args.parent_pid:  # the run script died without cleaning up: do not linger

        def watch():
            while pid_alive(args.parent_pid):
                time.sleep(2)
            os.kill(os.getpid(), signal.SIGTERM)

        threading.Thread(target=watch, daemon=True).start()
    try:
        server.serve_forever()
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        if args.clean_on_exit:
            shutil.rmtree(args.live_dir, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument('--reports-dir', default=REPORTS, help='report root for this run group')
    ap.add_argument(
        "--live_dir",
        help="this run's state folder (default: <reports-dir>/live)",
    )
    ap.add_argument(
        "--curves_dir",
        default="",
        help="saved curves (default: $CRAFT_CURVES_DIR or <live_dir>/curves)",
    )
    ap.add_argument(
        "--parent_pid",
        type=int,
        default=0,
        help="exit when this process (the run script) is gone",
    )
    ap.add_argument(
        "--clean_on_exit",
        action="store_true",
        help="delete the live dir when the server stops",
    )
    serve(ap.parse_args())


if __name__ == "__main__":
    main()
