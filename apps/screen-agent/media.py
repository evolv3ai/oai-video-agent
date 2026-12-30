import asyncio
import io
import queue
import subprocess
import tempfile
import threading
import time
from fractions import Fraction
from pathlib import Path

import av
from aiortc import AudioStreamTrack, VideoStreamTrack
from PIL import Image

import host

RATE = 48000
SAMPLES = RATE // 50
BLOCK = SAMPLES * 2


def decode(path):
    resampler = av.AudioResampler(format="s16", layout="mono", rate=RATE)
    with av.open(str(path)) as container:
        frames = [
            out
            for frame in container.decode(audio=0)
            for out in resampler.resample(frame)
        ]
        frames.extend(resampler.resample(None))
    return b"".join(bytes(f.planes[0])[: f.samples * 2] for f in frames)


class Voice(AudioStreamTrack):
    def __init__(self):
        super().__init__()
        self.blocks = queue.Queue(maxsize=25)
        self.pts = 0
        self.deadline = None
        self.muted = False

    def microphone(self, data, *_):
        if not self.muted and not self.blocks.full():
            self.blocks.put_nowait(bytes(data))

    async def speak(self, path):
        # A typed question shares the track with the microphone. Mute the
        # microphone while the question plays so the two never interleave.
        self.muted = True
        try:
            pcm = await asyncio.to_thread(decode, path)
            for i in range(0, len(pcm), BLOCK):
                while self.blocks.full():
                    await asyncio.sleep(0.01)
                self.blocks.put_nowait(pcm[i : i + BLOCK].ljust(BLOCK, b"\0"))
            while not self.blocks.empty():
                await asyncio.sleep(0.01)
        finally:
            self.muted = False

    async def recv(self):
        now = time.monotonic()
        # Catch up after a short stall (up to 100 ms) by sending the queued
        # blocks back to back. Resetting to now would drop microphone audio.
        self.deadline = max(now - 0.1, (self.deadline or now) + 0.02)
        await asyncio.sleep(max(0, self.deadline - now))
        frame = av.AudioFrame(format="s16", layout="mono", samples=SAMPLES)
        try:
            block = self.blocks.get_nowait()
        except queue.Empty:
            block = bytes(BLOCK)
        frame.planes[0].update(block)
        frame.pts, frame.sample_rate, frame.time_base = (
            self.pts,
            RATE,
            Fraction(1, RATE),
        )
        self.pts += SAMPLES
        return frame


def capture(window=None):
    """One screenshot. For a stream of frames use Feed."""
    selection = ["-o", f"-l{window}"] if window else ["-m"]
    with tempfile.NamedTemporaryFile(suffix=".jpg") as image:
        subprocess.run(
            ["screencapture", "-x", *selection, "-t", "jpg", image.name],
            check=True,
            timeout=4,
        )
        data = Path(image.name).read_bytes()
    if not data.startswith(b"\xff\xd8"):
        raise RuntimeError("Screen capture failed. Check Screen Recording access.")
    return data


class Feed:
    """The newest frame of the display or one window, from one long-running helper
    (screen.swift, or screen_windows.py on Windows). It runs next to a QuickTime
    recording. A helper that exits or goes quiet is started again, and the last frame is
    used until it is back."""

    QUIET = 5  # seconds without a word from the helper before it is started again
    LOST = 15  # seconds without a word before the session fails
    FINAL = 2  # helper exit code: trying again will not help

    def __init__(self, window=None, command=host.SCREEN):
        self.command = [*command, *([str(window)] if window else [])]
        self.image = None
        self.error = ""
        self.restarts = -1
        self.news = threading.Condition()
        self.heard = time.monotonic()
        self.start()

    def start(self):
        self.restarts += 1
        self.started = time.monotonic()
        try:
            self.helper = subprocess.Popen(
                self.command,
                # On Windows a Python helper that inherits stdin hangs at startup while
                # this app waits there for a typed line.
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                **host.APART,
            )
        except FileNotFoundError:
            raise RuntimeError("Screen helper missing. Run just install.") from None
        threading.Thread(target=self.read, args=(self.helper,), daemon=True).start()

    def read(self, helper):
        with helper.stdout, helper.stderr:
            while len(head := helper.stdout.read(4)) == 4:
                size = int.from_bytes(head)
                data = helper.stdout.read(size)
                if len(data) < size:
                    break
                with self.news:
                    self.heard = time.monotonic()
                    self.image = data or self.image  # empty: the screen did not change
                    self.news.notify_all()
            said = helper.stderr.read().decode(errors="replace").strip()
        helper.wait()
        with self.news:
            self.error = said or self.error
            self.news.notify_all()

    def stop(self):
        if self.helper.poll() is None:
            self.helper.kill()
            self.helper.wait()

    def grab(self):
        with self.news:
            while True:
                now = time.monotonic()
                code = self.helper.poll()
                if code == self.FINAL or now - self.heard > self.LOST:
                    self.news.wait(0.2)  # the reason can arrive just after the exit
                    raise RuntimeError(self.error or "The screen stream went quiet.")
                quiet = now - max(self.heard, self.started)
                if quiet > (self.QUIET if code is None else 1):
                    self.stop()
                    self.start()
                if self.image:
                    return self.image
                self.news.wait(0.2)

    def close(self):
        self.stop()


FPS = 2  # screen frames sent each second, unless --fps says otherwise


class Screen(VideoStreamTrack):
    def __init__(self, grab, failure):
        super().__init__()
        self.grab = grab
        self.failure = failure
        self.start = time.monotonic()
        self.last = 0
        self.count = 0
        # Seconds between frames and the largest frame sent. Both set how fast
        # GPT-Live's context window fills, which decides how often it resets.
        self.interval = 1 / FPS
        self.box = (1280, 720)

    def frame(self):
        with Image.open(io.BytesIO(self.grab())) as img:
            scale = min(self.box[0] / img.width, self.box[1] / img.height)
            size = tuple(max(2, int(n * scale) // 2 * 2) for n in img.size)
            return av.VideoFrame.from_image(img.convert("RGB").resize(size))

    async def recv(self):
        try:
            await asyncio.sleep(max(0, self.last + self.interval - time.monotonic()))
            self.last = time.monotonic()
            # Decode and resize off the event loop. A full display takes about
            # 30 ms per frame, which would stall the 20 ms audio track.
            frame = await asyncio.to_thread(self.frame)
            frame.pts = round((time.monotonic() - self.start) * 90000)
            frame.time_base = Fraction(1, 90000)
            self.count += 1
            return frame
        except Exception as exc:
            self.failure(exc)
            raise
