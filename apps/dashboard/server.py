"""Serve the GPT-Live dashboard. Standard library only.

Display only. It reads the run folders the live app writes and never writes to
them. The page gets one full snapshot per update over server-sent events.

    python server.py                      follow the newest run
    python server.py --replay latest      play a recorded run again, no paid call
"""

import argparse
import json
import os
import shutil
import signal
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from fold import Fold

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "screen-agent" / ".data" / "runs"
REPLAYS = HERE / ".data" / "replays"
LOG = "events.jsonl"
STALL = 15  # seconds without the 5 second stats event before a run counts as stalled
STALL_OLD = 300  # the same for runs recorded before the stats event


def find_runs(roots):
    """Run folders that hold an event log, newest first."""
    found = []
    for root in roots:
        if not root.is_dir():
            continue
        for log in root.glob(f"*/{LOG}"):
            try:
                changed = log.stat().st_mtime
            except OSError:
                continue
            found.append({"id": log.parent.name, "path": log, "changed": changed})
    return sorted(found, key=lambda run: (run["changed"], run["id"]), reverse=True)


class Tail:
    """Reads new lines from one event log and folds them."""

    def __init__(self, run, backend_model=None):
        self.run = run["id"]
        self.path = run["path"]
        self.backend_model = backend_model
        self.reset()

    def reset(self):
        self.offset = 0
        self.rest = b""
        self.changed = 0.0
        self.fold = Fold(self.backend_model)

    def read(self):
        """Fold any new events. Returns how many arrived."""
        try:
            stat = self.path.stat()
        except OSError:
            return 0
        if stat.st_size < self.offset:
            self.reset()  # the file was replaced
        if stat.st_size == self.offset:
            return 0
        with self.path.open("rb") as f:
            f.seek(self.offset)
            data = f.read()
        self.offset += len(data)
        self.changed = stat.st_mtime
        *lines, self.rest = (self.rest + data).split(b"\n")
        count = 0
        for line in lines:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if isinstance(event, dict):
                self.fold.add(event)
                count += 1
        return count

    def snapshot(self, now=None):
        fold = self.fold
        now = time.time() if now is None else now
        speed = (fold.config.get("replay") or {}).get("speed") or 1
        quiet = max(0.0, now - self.changed)
        limit = STALL if fold.counts["stats"] else STALL_OLD
        lost = fold.ended is None and quiet > max(limit, limit / speed)
        state = fold.snapshot(fold.last_t + quiet * speed, lost)
        state["run"] = self.run
        state["quiet"] = round(quiet, 1)
        return state


def replay(source, target, speed, backend_model=None, ready=None, name=None):
    """Write a recorded run to a new log at its recorded pace."""
    events = []
    for line in source.read_text(encoding="utf-8").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict):
            events.append(event)
    note = {"speed": speed, "source": name or source.parent.name}
    if events and events[0].get("event") == "config":
        head = events.pop(0)
    else:
        head = {"t": 0, "event": "config"}
        if backend_model:
            head.update(backend_model=backend_model, backend_model_assumed=True)
    head["replay"] = note
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as f:
        f.write(json.dumps(head) + "\n")
        f.flush()
        if ready:
            ready.wait(10)  # start when the page is watching
        begun = time.monotonic()
        for event in events:
            due = float(event.get("t") or 0) / speed
            time.sleep(max(0.0, due - (time.monotonic() - begun)))
            f.write(json.dumps(event) + "\n")
            f.flush()


class Dashboard(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows this option lets two servers share a port, so a busy port looks free.
    allow_reuse_address = sys.platform != "win32"

    def __init__(self, address, roots, backend_model=None, pinned=None):
        super().__init__(address, Handler)
        self.roots = roots
        self.backend_model = backend_model
        self.pinned = pinned  # a run id to show instead of the newest
        self.watching = threading.Event()
        self.stopping = threading.Event()

    def runs(self):
        return find_runs(self.roots)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status, kind, body):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/":
            page = (HERE / "index.html").read_bytes()
            self.reply(200, "text/html; charset=utf-8", page)
        elif url.path == "/stream":
            want = (parse_qs(url.query).get("run") or ["latest"])[0]
            try:
                self.stream(want)
            except (BrokenPipeError, ConnectionError, OSError):
                pass
        else:
            self.reply(404, "text/plain", b"Not found")

    def send(self, payload):
        self.wfile.write(b"data: " + json.dumps(payload).encode() + b"\n\n")
        self.wfile.flush()

    def stream(self, want):
        server = self.server
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        tail = None
        sent = looked = 0.0
        runs = []
        while not server.stopping.is_set():
            now = time.time()
            changed = False
            if now - looked >= 1:
                looked = now
                runs = server.runs()
                wanted = server.pinned if want == "latest" else want
                known = {run["id"]: run for run in runs}
                # An unknown id falls back to the newest run. Ids never reach a path.
                run = known.get(wanted) or (runs[0] if runs else None)
                if run and (tail is None or tail.path != run["path"]):
                    tail = Tail(run, server.backend_model)
                    changed = True
            if tail:
                changed = tail.read() > 0 or changed
                if tail.run == server.pinned:
                    server.watching.set()
            active = tail is not None and tail.fold.ended is None
            if changed or now - sent >= (0.5 if active else 3):
                state = (
                    tail.snapshot(now)
                    if tail
                    else {"run": None, "where": str(server.roots[0])}
                )
                state["runs"] = [run["id"] for run in runs[:30]]
                self.send(state)
                sent = now
            time.sleep(0.15)


CODE = ("server.py", "fold.py")  # what runs inside this process


def code_stamp(folder=HERE):
    """When the server's own code was last edited."""
    return max((folder / name).stat().st_mtime for name in CODE)


def code_compiles(folder=HERE):
    """False while an edit is half saved, so a restart never lands on broken code."""
    try:
        for name in CODE:
            compile((folder / name).read_text(encoding="utf-8"), name, "exec")
    except (OSError, SyntaxError):
        return False
    return True


def serve(port, roots, backend_model=None, pinned=None, host="127.0.0.1"):
    """Bind the first free port from `port` upward."""
    for candidate in range(port, port + 20):
        try:
            return Dashboard((host, candidate), roots, backend_model, pinned)
        except OSError:
            continue
    raise SystemExit(f"No free port from {port} to {port + 19}.")


def resolve(name, roots):
    """A run named by id, by "latest", or by a path to a folder or a log file."""
    path = Path(name).expanduser()
    if path.is_dir():
        path = path / LOG
    if path.is_file():
        path = path.resolve()
        return (path.parent.name if path.name == LOG else path.stem), path
    runs = find_runs(roots)
    if name == "latest" and runs:
        return runs[0]["id"], runs[0]["path"]
    for run in runs:
        if run["id"] == name:
            return run["id"], run["path"]
    raise SystemExit(f"No run named {name!r} in {', '.join(map(str, roots))}.")


def main():
    parser = argparse.ArgumentParser(description="GPT-Live dashboard, display only.")
    parser.add_argument("--runs", type=Path, default=RUNS, help="folder of run folders")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-open", action="store_true", help="do not open a browser")
    parser.add_argument("--replay", metavar="RUN", help="run id, latest, or a path")
    parser.add_argument("--speed", type=float, default=1.0, help="replay speed")
    parser.add_argument(
        "--backend-model",
        help="backend model to assume for runs recorded without a config event",
    )
    args = parser.parse_args()
    if args.speed <= 0:
        raise SystemExit("Speed must be above 0.")
    roots = [args.runs.expanduser().resolve()]
    pinned = folder = None
    if args.replay:
        name, source = resolve(args.replay, roots)
        pinned = f"replay-{name}-{time.strftime('%H%M%S')}"
        folder = REPLAYS / pinned
        roots.append(REPLAYS)
    server = serve(args.port, roots, args.backend_model or None, pinned)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    if folder:
        threading.Thread(
            target=replay,
            args=(
                source,
                folder / LOG,
                args.speed,
                args.backend_model,
                server.watching,
                name,
            ),
            daemon=True,
        ).start()
        print(f"Replaying {name} at {args.speed:g}x.")
    print(f"Dashboard at {url}  (Ctrl+C to stop)", flush=True)
    if not args.no_open:
        webbrowser.open(url)

    def stop(*_):
        raise KeyboardInterrupt

    # The page is read from disk on every request, but the folding runs in this process. When
    # its code is edited, restart in place on the same port. The open page reconnects by itself.
    started, restart = code_stamp(), threading.Event()

    def watch_code():
        while not server.stopping.wait(1.0):
            if code_stamp() != started and code_compiles():
                restart.set()
                server.shutdown()
                return

    # Windows cannot replace a running process, so there an edit needs a manual restart.
    if sys.platform != "win32":
        threading.Thread(target=watch_code, daemon=True).start()
    signal.signal(signal.SIGTERM, stop)  # so a plain kill also cleans up
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.stopping.set()
        server.server_close()
        if folder:
            shutil.rmtree(folder, ignore_errors=True)  # only this replay's copy
    if restart.is_set():
        print("Dashboard code changed. Restarting.", flush=True)
        keep = [a for a in sys.argv[1:] if a != "--no-open"]
        if "--port" not in keep:
            keep += ["--port", str(server.server_address[1])]
        os.execv(sys.executable, [sys.executable, sys.argv[0], *keep, "--no-open"])


if __name__ == "__main__":
    main()
