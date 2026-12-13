#!/usr/bin/env python3
# coding: utf-8
"""
CRAFT-MMRec live dashboard: one page showing what ./run_baseline.sh / ./run_improved.sh are doing right now.

Started automatically by both run scripts (scripts/start_dashboard.sh); it can also run on its own:
    python scripts/dashboard.py [--port 8765] [--host 127.0.0.1] [--live_dir reports/live]

It is a read-only viewer (python standard library only). Training processes write reports/live/state.json
(src/utils/live_state.py); this server streams it, together with the stored results in
reports/benchmark_history.json and the paired tests in reports/<wrapper>_significance.json, to
scripts/dashboard.html over Server-Sent Events (the page falls back to polling /api/snapshot).

Remote machine: ssh -L 8765:127.0.0.1:8765 <host>, then open http://127.0.0.1:8765.
"""
import argparse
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
METRIC_KEYS = ("recall@10", "recall@20", "recall@50", "ndcg@10", "ndcg@20", "ndcg@50", "precision@20", "map@20")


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


class Snapshot:
    """Everything the page needs in one JSON document; rebuilt only when an input file changed."""

    def __init__(self, live_dir):
        self.live_dir = live_dir
        self.state_path = os.path.join(live_dir, "state.json")
        self.history_path = os.path.join(REPORTS, "benchmark_history.json")
        self._lock = threading.Lock()
        self._cache = {}  # wrapper -> (signature, version, doc); one entry per viewed wrapper

    def _inputs(self, wrapper):
        paths = [self.state_path, self.history_path]
        if wrapper and wrapper != "raw":
            paths.append(os.path.join(REPORTS, f"{wrapper.replace('+', '_')}_significance.json"))
        return paths

    def get(self, wrapper=None):
        """-> (version, doc). The version changes whenever an input file changed (or the process liveness did)."""
        with self._lock:
            state = read_json(self.state_path, {}) or {}
            wr = wrapper or state.get("wrapper") or "raw"
            alive = pid_alive(state.get("pid")) if state else False
            sig = (alive, tuple(mtime(p) for p in self._inputs(wr)))
            old = self._cache.get(wr)
            if old is None or old[0] != sig:
                version = (old[1] + 1) if old else 1
                old = (sig, version, self._build(state, wr, alive))
                self._cache[wr] = old
            return old[1], old[2]

    def _build(self, state, wr, alive):
        history = read_json(self.history_path, []) or []
        modes = sorted({r.get("feature_mode", "raw") for r in history})
        def index(mode):
            out = {}
            for r in history:
                if r.get("feature_mode", "raw") == mode:
                    out[f"{r['dataset']}/{r['model']}"] = {k: r.get(k) for k in
                        METRIC_KEYS + ("status", "epochs", "time_taken", "time_sec", "best_valid_r20")}
            return out
        sig = {}
        if wr != "raw":
            raw = read_json(os.path.join(REPORTS, f"{wr.replace('+', '_')}_significance.json"), {}) or {}
            for k, c in raw.items():  # store keys are "Model/dataset"; the page keys cells "dataset/Model"
                sig[f"{c['dataset']}/{c['model']}"] = {m: c.get(m) for m in ("recall@20", "ndcg@20")}
        doc = {
            "state": state,
            "wrapper": wr,
            "alive": alive,
            "modes": modes,
            "baseline": index("raw"),
            "results": index(wr) if wr != "raw" else {},
            "significance": sig,
        }
        # the finished cells of the running session carry full records; stored history covers earlier runs
        return doc


def make_handler(snapshot, live_dir):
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
                elif url.path.startswith("/fonts/"):  # the bundled Ubuntu font (works offline)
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
                elif url.path == "/api/curve":  # finished cell's saved curve: ?model=&dataset=&tag=
                    name = "-".join((q.get(k) or [""])[0] for k in ("model", "dataset", "tag"))
                    if "/" in name or ".." in name:
                        return self._json({"error": "bad name"}, 400)
                    self._json(read_json(os.path.join(live_dir, "curves", name + ".json"), {"curve": []}))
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
                if version != seen or now - last > 5:  # also a heartbeat, so the page can tell the server is up
                    self.wfile.write(b"data: " + json.dumps(dict(doc, version=version, server_time=now)).encode() + b"\n\n")
                    self.wfile.flush()
                    seen, last = version, now
                time.sleep(0.4)

    return Handler


def serve(args):
    import signal
    import socket
    import shutil

    os.makedirs(args.live_dir, exist_ok=True)
    handler = make_handler(Snapshot(args.live_dir), args.live_dir)
    server = None
    for port in range(args.port, args.port + 10):  # a busy port is not fatal: use the next free one
        try:
            server = ThreadingHTTPServer((args.host, port), handler)
            break
        except OSError:
            continue
    if server is None:
        sys.exit(f"no free port in {args.port}-{args.port + 9}")
    server.daemon_threads = True
    port = server.server_address[1]
    with open(os.path.join(args.live_dir, "dashboard.pid"), "w") as f:  # read by scripts/start_dashboard.sh
        f.write(f"{os.getpid()} {port}")
    print(f"CRAFT-MMRec dashboard on http://{args.host}:{port}  (live dir: {args.live_dir})", flush=True)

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
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--live_dir", default=os.path.join(REPORTS, "live"))
    ap.add_argument("--parent_pid", type=int, default=0, help="exit when this process (the run script) is gone")
    ap.add_argument("--clean_on_exit", action="store_true", help="delete the live dir when the server stops")
    serve(ap.parse_args())


if __name__ == "__main__":
    main()
