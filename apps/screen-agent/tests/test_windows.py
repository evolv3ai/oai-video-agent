"""The Windows side of host.py, against the real desktop, speech engine and processes."""

import asyncio
import io
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from PIL import Image

import host
from agent import select_window
from media import RATE, Feed, decode

if host.WINDOWS:
    import screen_windows

APP = Path(__file__).resolve().parents[1]


@unittest.skipUnless(host.WINDOWS, "Windows only")
class WindowsTests(unittest.TestCase):
    def python(self, code, **options):
        return subprocess.Popen(
            [sys.executable, "-c", code],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            cwd=APP,
            env=os.environ | {"PYTHONIOENCODING": "utf-8"},
            text=True,
            encoding="utf-8",
            **options,
        )

    def test_the_display_streams_as_jpeg(self):
        feed = Feed()
        self.addCleanup(feed.close)
        with Image.open(io.BytesIO(feed.grab())) as image:
            self.assertEqual(image.format, "JPEG")
            self.assertGreater(min(image.size), 400)

    def test_each_monitor_streams_at_its_own_size(self):
        monitors = screen_windows.monitors()
        self.assertEqual(len(host.monitors().splitlines()), len(monitors))
        self.assertIn((0, 0), [place[:2] for place in monitors.values()])
        for name, (_, _, width, height) in monitors.items():
            with self.subTest(name):
                feed = Feed(select_window(name))
                self.addCleanup(feed.close)
                with Image.open(io.BytesIO(feed.grab())) as image:
                    self.assertEqual(image.size, (width, height))

    def test_a_monitor_that_is_gone_ends_the_stream_with_its_reason(self):
        with self.assertRaisesRegex(ValueError, "display99 is not connected"):
            select_window("display99")
        feed = Feed("display99")
        feed.LOST = 2
        self.addCleanup(feed.close)
        with self.assertRaisesRegex(RuntimeError, "display99 is not connected"):
            feed.grab()

    def test_a_window_that_is_gone_ends_the_stream_with_its_reason(self):
        feed = Feed("1")
        self.addCleanup(feed.close)
        with self.assertRaisesRegex(RuntimeError, "Window is unavailable"):
            feed.grab()

    def test_a_window_can_be_selected_only_while_it_is_listed(self):
        for line in host.windows().splitlines():
            self.assertRegex(line, r"^\d+  .+  \d+x\d+  at \(-?\d+, -?\d+\)$")
        with self.assertRaisesRegex(ValueError, "Window is unavailable"):
            host.select_window("1")

    def test_a_typed_question_becomes_speech(self):
        with tempfile.TemporaryDirectory() as folder:
            audio = Path(folder) / f"question{host.SPEECH}"
            host.say('What\'s <b>on</b> $env:PATH; "screen"?', audio)
            seconds = len(decode(audio)) / 2 / RATE
        self.assertTrue(1 < seconds < 20, seconds)

    def test_typed_lines_arrive_and_the_end_of_input_ends_them(self):
        code = """
import asyncio, host
async def main():
    reader, close = await host.typed()
    while line := await reader.readline():
        print(line.decode().strip().upper(), flush=True)
    print("end")
asyncio.run(main())
"""
        with self.python(code) as process:
            out, _ = process.communicate("one\nh\u00e9 two\n", 20)
        self.assertEqual(out.splitlines(), ["ONE", "H\u00c9 TWO", "end"])
        self.assertEqual(process.returncode, 0)

    def test_a_session_can_end_while_input_is_still_open(self):
        code = "import asyncio, host; asyncio.run(host.typed())"
        with self.python(code) as process:
            self.assertEqual(process.wait(20), 0)

    def test_the_screen_streams_while_a_typed_line_is_awaited(self):
        app = self.python("""
import asyncio, host, media

async def main():
    await host.typed()
    await asyncio.sleep(0.5)  # the reader is now waiting for a line
    media.Feed.LOST = 4
    feed = media.Feed()
    try:
        print(len(await asyncio.to_thread(feed.grab)) > 0)
    finally:
        feed.close()

asyncio.run(main())
""")
        self.addCleanup(app.communicate)
        self.assertEqual(app.stdout.readline().strip(), "True")

    def test_kill_ends_the_processes_a_process_started(self):
        child = "import time; print(1, flush=True); time.sleep(60)"
        code = (
            f"import subprocess, sys; subprocess.run([sys.executable, '-c', {child!r}])"
        )
        with self.python(code) as process:
            process.stdout.readline()
            host.kill(process)
            # The pipe closes only when the last process holding it has ended.
            started = time.monotonic()
            process.stdout.read()
            self.assertLess(time.monotonic() - started, 10)

    def test_the_event_loop_can_connect_to_a_pipe(self):
        with self.assertRaises(OSError):
            asyncio.run(host.connect("C:/no/such/herdr.sock", 1024))


if __name__ == "__main__":
    unittest.main()
