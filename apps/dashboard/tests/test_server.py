import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from server import LOG, Dashboard, Tail, find_runs, replay, resolve

FIXTURES = HERE.parent / "fixtures"


def write(path, *events, mode="w"):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open(mode, encoding="utf-8") as f:
        for event in events:
            f.write(json.dumps(event) + "\n")


class RunFolderTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def run_log(self, name, *events, age=0):
        log = self.root / name / LOG
        write(log, *events)
        stamp = time.time() - age
        os.utime(log, (stamp, stamp))
        return log

    def test_newest_run_comes_first_and_empty_folders_are_skipped(self):
        self.run_log("20260101-000000", {"t": 0, "event": "session.started"}, age=50)
        self.run_log("20260102-000000", {"t": 0, "event": "session.started"}, age=5)
        (self.root / "20260103-000000").mkdir()
        runs = find_runs([self.root, self.root / "missing"])
        self.assertEqual(
            [r["id"] for r in runs], ["20260102-000000", "20260101-000000"]
        )

    def test_tail_reads_only_whole_new_lines(self):
        log = self.run_log("a", {"t": 1, "event": "session.started", "model": "m"})
        tail = Tail(find_runs([self.root])[0])
        self.assertEqual(tail.read(), 1)
        self.assertEqual(tail.read(), 0)
        with log.open("a", encoding="utf-8") as f:
            f.write('{"t": 2, "event": "session.delegation.created"}\n{"t": 3, "eve')
        self.assertEqual(tail.read(), 1)
        with log.open("a", encoding="utf-8") as f:
            f.write('nt": "stopped", "frames": 9, "samples": 0}\nnot json\n')
        self.assertEqual(tail.read(), 1)
        state = tail.snapshot()
        self.assertEqual((state["run"], state["session"]["state"]), ("a", "closed"))
        self.assertEqual(state["session"]["events"], 3)

    def test_tail_starts_over_when_the_file_is_replaced(self):
        log = self.run_log("a", {"t": 1, "event": "x"}, {"t": 2, "event": "y"})
        tail = Tail(find_runs([self.root])[0])
        tail.read()
        write(log, {"t": 1, "event": "z"})
        self.assertEqual(tail.read(), 1)
        self.assertEqual(tail.fold.count, 1)

    def test_live_clock_runs_between_events(self):
        self.run_log("a", {"t": 10, "event": "session.started", "model": "m"}, age=4)
        tail = Tail(find_runs([self.root])[0])
        tail.read()
        state = tail.snapshot()
        self.assertEqual(state["session"]["state"], "live")
        self.assertAlmostEqual(state["session"]["clock"], 14, delta=0.5)

    def test_a_silent_run_without_a_close_event_is_stalled(self):
        started = {"t": 10, "event": "session.started", "model": "m"}
        stats = {"t": 15, "event": "stats", "frames": 5, "samples": 0}
        self.run_log("with-stats", started, stats, age=20)
        self.run_log("old-format", started, age=20)
        self.run_log("old-format-dead", started, age=400)
        states = {}
        for run in find_runs([self.root]):
            tail = Tail(run)
            tail.read()
            states[run["id"]] = tail.snapshot()["session"]
        self.assertEqual(states["with-stats"]["state"], "stalled")
        self.assertEqual(states["with-stats"]["clock"], 15)
        self.assertEqual(states["old-format"]["state"], "live")
        self.assertEqual(states["old-format-dead"]["state"], "stalled")

    def test_resolve_takes_an_id_latest_or_a_path(self):
        log = self.run_log("20260101-000000", {"t": 0, "event": "x"})
        self.assertEqual(resolve("latest", [self.root]), ("20260101-000000", log))
        self.assertEqual(resolve("20260101-000000", [self.root])[1], log)
        self.assertEqual(resolve(str(log.parent), [self.root])[0], "20260101-000000")
        name = resolve(str(FIXTURES / "herdr-voice-agent.jsonl"), [self.root])[0]
        self.assertEqual(name, "herdr-voice-agent")
        with self.assertRaises(SystemExit):
            resolve("nope", [self.root])

    def test_replay_copies_every_event_and_marks_the_run(self):
        source = FIXTURES / "herdr-voice-agent.jsonl"
        target = self.root / "replay" / LOG
        replay(source, target, 2000, name="herdr-voice-agent")
        lines = [json.loads(x) for x in target.read_text(encoding="utf-8").splitlines()]
        original = [
            json.loads(x) for x in source.read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(
            lines[0]["replay"], {"speed": 2000, "source": "herdr-voice-agent"}
        )
        self.assertEqual(lines[0]["wall"], original[0]["wall"])
        self.assertEqual(lines[0]["backend_model"], "gpt-6.3-astra")
        self.assertEqual(lines[1:], original[1:])
        self.assertEqual(
            source.read_text(encoding="utf-8"),
            "".join(json.dumps(e) + "\n" for e in original),
        )

    def test_replay_of_an_old_run_states_the_assumed_model(self):
        source = FIXTURES / "recorded-voice-agents.jsonl"
        target = self.root / "replay" / LOG
        replay(source, target, 5000, "gpt-6.3-astra", name="recorded")
        tail = Tail({"id": "replay", "path": target})
        tail.read()
        state = tail.snapshot()
        self.assertEqual(state["replay"]["source"], "recorded")
        self.assertAlmostEqual(state["cost"]["backend"], 0.449, delta=0.002)
        self.assertEqual(state["session"]["state"], "closed")


class HttpTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.server = Dashboard(("127.0.0.1", 0), [self.root])
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 5)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.addCleanup(self.server.stopping.set)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def first(self, query=""):
        with urllib.request.urlopen(
            self.url + "/stream" + query, timeout=5
        ) as response:
            self.assertEqual(response.headers["Content-Type"], "text/event-stream")
            line = response.readline().decode()
        self.assertTrue(line.startswith("data: "))
        return json.loads(line[6:])

    def test_page_is_self_contained(self):
        with urllib.request.urlopen(self.url + "/", timeout=5) as response:
            page = response.read().decode()
        self.assertIn("EventSource", page)
        for remote in ("http://", "https://", "//cdn", "@import"):
            self.assertNotIn(remote, page.replace("http://www.w3.org", ""))
        with self.assertRaises(urllib.error.HTTPError):
            urllib.request.urlopen(self.url + "/server.py", timeout=5)

    def test_every_section_has_a_title_to_collapse_it_by(self):
        page = (HERE.parent / "index.html").read_text(encoding="utf-8")
        sections = page.count("<section class=")
        self.assertGreaterEqual(sections, 10)
        self.assertEqual(sections, page.count("</h2>"))  # one title each
        for needed in (
            "section.panel.collapsed > :not(h2) { display: none; }",
            'localStorage.setItem("folded"',
            "aria-expanded",
        ):
            self.assertIn(needed, page)

    def test_a_collapsed_section_gives_up_its_space(self):
        """An inline size on a section beats the collapse rule and leaves an empty box."""
        import re

        page = (HERE.parent / "index.html").read_text(encoding="utf-8")
        self.assertEqual(re.findall(r"<section[^>]*style=", page), [])
        self.assertIn("section.panel.collapsed { flex: none; }", page)
        # The Tools section keeps its own key, apart from the older table of the same name.
        self.assertIn(
            '<section class="panel grow big" id="definitions"><h2>Tools', page
        )

    def test_tool_definitions_sit_in_code_blocks_under_a_title(self):
        page = (HERE.parent / "index.html").read_text(encoding="utf-8")
        for needed in (
            '<div class="name"',
            '<div class="code">',
            ".defs .code {",
            "--code:",
        ):
            self.assertIn(needed, page)

    def test_no_text_is_smaller_than_16px(self):
        """Every font size the page sets, in its styles and in the timeline it draws."""
        import re

        page = (HERE.parent / "index.html").read_text(encoding="utf-8")
        sizes = [int(n) for n in re.findall(r"font-size: (\d+)px", page)]
        sizes += [int(n) for n in re.findall(r"font: (?:\d+ )?(\d+)px", page)]
        self.assertGreater(len(sizes), 15)
        self.assertGreaterEqual(min(sizes), 16)
        title = re.search(r"\.panel > h2 \{[^}]*font-size: (\d+)px", page)
        self.assertGreaterEqual(int(title.group(1)), 19)  # section titles stand out

    def test_sections_have_gradients_and_a_chevron_tile_to_collapse_them(self):
        page = (HERE.parent / "index.html").read_text(encoding="utf-8")
        self.assertIn("--panel: linear-gradient(", page)
        self.assertIn("background: var(--panel);", page)
        self.assertNotIn("\u25be", page)  # the small caret is gone
        self.assertIn(
            "section.panel.collapsed > h2::before { transform: rotate(-90deg); }", page
        )

    def test_icon_is_embedded_for_the_tab_and_the_title(self):
        """The page carries its own icon, so an older running server still shows it."""
        import base64
        import re

        page = (HERE.parent / "index.html").read_text(encoding="utf-8")
        icon = (HERE.parent / "icon.svg").read_bytes()
        found = re.findall(r'(?:href|src)="data:image/svg\+xml;base64,([^"]+)"', page)
        self.assertEqual(len(found), 2)  # the tab icon and the mark left of the title
        for data in found:
            self.assertEqual(base64.b64decode(data), icon)
        self.assertNotIn('"icon.svg"', page)

    def test_run_selector_labels_are_opaque_and_keep_run_values(self):
        page = (HERE.parent / "index.html").read_text(encoding="utf-8")
        self.assertIn("function sessionLabel(id)", page)
        self.assertIn(
            '<option value="latest"${want === "latest" ? " selected" : ""}>Newest run${want === "latest" ? ": " + esc(sessionLabel(s.run)) : ""}</option>',
            page,
        )
        self.assertIn(
            '<option value="${esc(r)}"${want === r ? " selected" : ""}>${esc(sessionLabel(r))}</option>',
            page,
        )

    def test_date_stamped_run_ids_are_masked_across_non_transcript_ui(self):
        page = (HERE.parent / "index.html").read_text(encoding="utf-8")
        for needed in (
            "const maskRunIds =",
            "Replay of ${maskRunIds(s.replay.source)}",
            "const args = maskRunIds(t.arguments), result = maskRunIds(t.result);",
            'const text = e.kind === "person" || e.kind === "model" ? e.text : maskRunIds(e.text);',
            "const detail = maskRunIds(a.detail);",
            "maskRunIds(se.error)",
        ):
            self.assertIn(needed, page)

    def test_stream_says_when_there_are_no_runs(self):
        state = self.first()
        self.assertIsNone(state["run"])
        self.assertEqual(state["runs"], [])

    def test_stream_follows_the_newest_run_and_serves_a_named_one(self):
        old = self.root / "20260101-000000" / LOG
        write(old, {"t": 1, "event": "session.started", "model": "old"})
        stamp = time.time() - 60
        os.utime(old, (stamp, stamp))
        write(
            self.root / "20260102-000000" / LOG,
            {"t": 1, "event": "session.started", "model": "new"},
        )
        newest = self.first()
        self.assertEqual(newest["run"], "20260102-000000")
        self.assertEqual(newest["session"]["live_model"], "new")
        self.assertEqual(newest["runs"], ["20260102-000000", "20260101-000000"])
        self.assertEqual(
            self.first("?run=20260101-000000")["session"]["live_model"], "old"
        )
        # An id that is not a known run never reaches the file system.
        self.assertEqual(self.first("?run=../../etc")["run"], "20260102-000000")

    def test_a_new_run_takes_over_an_open_stream(self):
        write(
            self.root / "a" / LOG,
            {"t": 1, "event": "stopped", "frames": 1, "samples": 0},
        )
        with urllib.request.urlopen(self.url + "/stream", timeout=10) as response:
            self.assertEqual(json.loads(response.readline()[6:])["run"], "a")
            write(
                self.root / "b" / LOG,
                {"t": 1, "event": "session.started", "model": "m"},
            )
            deadline = time.time() + 8
            seen = None
            while time.time() < deadline and seen != "b":
                line = response.readline()
                if line.startswith(b"data: "):
                    seen = json.loads(line[6:])["run"]
        self.assertEqual(seen, "b")


if __name__ == "__main__":
    unittest.main()


class RestartTests(unittest.TestCase):
    @unittest.skipIf(
        sys.platform == "win32", "Windows cannot replace a process in place"
    )
    def test_server_restarts_itself_when_its_code_changes(self):
        """The folding runs inside the server, so an edit to it must not need a manual restart."""
        import shutil
        import socket
        import subprocess

        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        app = Path(temp.name) / "dashboard"
        app.mkdir()
        for name in ("server.py", "fold.py", "index.html"):
            shutil.copy(HERE.parent / name, app / name)
        (Path(temp.name) / "runs").mkdir()
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        proc = subprocess.Popen(
            [
                sys.executable,
                "server.py",
                "--no-open",
                "--port",
                str(port),
                "--runs",
                str(Path(temp.name) / "runs"),
            ],
            cwd=app,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        self.addCleanup(proc.wait, 10)
        self.addCleanup(proc.terminate)

        def page():
            for _ in range(60):
                try:
                    with urllib.request.urlopen(
                        f"http://127.0.0.1:{port}/", timeout=2
                    ) as response:
                        return response.status
                except OSError:
                    time.sleep(0.1)
            return None

        self.assertEqual(page(), 200)
        # A half-saved edit must not restart it. A complete one must.
        (app / "fold.py").write_text(
            (app / "fold.py").read_text(encoding="utf-8") + "\ndef broken(:\n"
        )
        time.sleep(1.6)
        self.assertIsNone(proc.poll())
        (app / "fold.py").write_text(
            (HERE.parent / "fold.py").read_text(encoding="utf-8") + "\nEDITED = True\n"
        )
        lines = []
        for _ in range(3):
            lines.append(proc.stdout.readline())
            if "Restarting" in lines[-1]:
                break
        self.assertIn("Dashboard code changed. Restarting.", "".join(lines))
        self.assertEqual(page(), 200)  # same port, new code
        self.assertIsNone(proc.poll())  # same process id, replaced in place
