"""What differs between macOS and Windows. Everything else in this app is shared."""

import asyncio
import os
import shutil
import subprocess
import sys
import threading
from contextlib import suppress
from pathlib import Path

WINDOWS = sys.platform == "win32"
# How prompts and tool descriptions name this computer.
NAME = "this Windows PC" if WINDOWS else "this Mac"
# What a pi agent can do here. Only the macOS one can click and type in apps, with steer.
WORK = (
    "work in code, files, terminals and a web browser on this Windows PC"
    if WINDOWS
    else "work in code and operate apps on this Mac"
)
# The long-running helper that streams the screen. See media.Feed.
SCREEN = (
    (sys.executable, str(Path(__file__).with_name("screen_windows.py")))
    if WINDOWS
    else (".data/screen",)
)
SPEECH = ".wav" if WINDOWS else ".aiff"  # what say() writes
# Popen options that keep Control-C in this app and away from a child process.
APART = (
    {"creationflags": subprocess.CREATE_NO_WINDOW}
    if WINDOWS
    else {"start_new_session": True}
)
CALCULATOR = ".data/calculator"


def calculator(*args):
    """The macOS helper that lists windows and drives the Calculator demo."""
    return subprocess.check_output([CALCULATOR, *args], text=True, timeout=5).strip()


def check():
    """Fail early when the screen cannot be captured."""
    if not WINDOWS:
        calculator()
        return
    import screen_windows

    if screen_windows.locked():
        raise RuntimeError(screen_windows.LOCKED)


def windows():
    if not WINDOWS:
        return calculator("windows")
    import screen_windows

    return screen_windows.listing()


def monitors():
    if not WINDOWS:
        raise RuntimeError("Only the main display can be shared on a Mac.")
    import screen_windows

    return screen_windows.monitor_listing()


def select_monitor(name):
    """The name of a monitor that is connected now, such as display2."""
    if not WINDOWS:
        raise ValueError("Only the main display can be shared on a Mac. Use display.")
    import screen_windows

    if name not in screen_windows.monitors():
        raise ValueError(screen_windows.NO_MONITOR.format(name))
    return name


def select_window(window):
    """The id of a window that is on screen now."""
    if not WINDOWS:
        return calculator("select", window)
    import screen_windows

    if int(window) not in screen_windows.windows():
        raise ValueError(screen_windows.GONE)
    return window


# The text comes from the environment, so nothing in it can be read as PowerShell.
# 3 creates the file for writing. 16 says the text is not XML.
SAPI = """
$ErrorActionPreference = 'Stop'
$file = New-Object -ComObject SAPI.SpFileStream
$file.Format.Type = 34
$file.Open($env:SAY_FILE, 3)
$voice = New-Object -ComObject SAPI.SpVoice
$voice.AudioOutputStream = $file
[void]$voice.Speak($env:SAY_TEXT, 16)
$file.Close()
"""


def say(text, audio):
    """Write text as speech to an audio file."""
    if not WINDOWS:
        subprocess.run(["say", "-o", str(audio), "--", text], check=True, timeout=10)
        return
    subprocess.run(
        [shutil.which("pwsh") or "powershell", "-NoProfile", "-Command", SAPI],
        env=os.environ | {"SAY_TEXT": text, "SAY_FILE": str(Path(audio).resolve())},
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        check=True,
        timeout=30,
        **APART,
    )


def terminal_input():
    """Where typed questions are read from.

    The event loop makes the file it reads non-blocking. In a terminal, stdin
    and stdout are one open file, so reading stdin itself would make stdout
    non-blocking too, and a long print would fail with BlockingIOError. Reading
    the terminal through its own open file leaves stdout alone.
    """
    if sys.stdin.isatty():
        return open(os.ttyname(sys.stdin.fileno()), "rb", buffering=0)
    return sys.stdin


async def typed():
    """What the person types, as a stream of lines and a function that closes it."""
    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader()
    if not WINDOWS:
        pipe, _ = await loop.connect_read_pipe(
            lambda: asyncio.StreamReaderProtocol(reader), terminal_input()
        )
        return reader, pipe.close

    # The Windows event loop cannot wait on a console or an ordinary pipe. The file is
    # unbuffered, because a thread that waits inside sys.stdin holds a lock that Python
    # needs when it exits.
    stdin = open(sys.stdin.fileno(), "rb", buffering=0, closefd=False)

    def read():
        try:
            while data := stdin.read(4096):
                loop.call_soon_threadsafe(reader.feed_data, data)
        except OSError:
            pass
        except RuntimeError:  # the session ended and its loop is closed
            return
        with suppress(RuntimeError):
            loop.call_soon_threadsafe(reader.feed_eof)

    threading.Thread(target=read, daemon=True).start()
    return reader, lambda: None


def herdr_home():
    """The folder of herdr's default session."""
    if WINDOWS:
        return Path(os.environ["APPDATA"]) / "herdr"
    return Path.home() / ".config" / "herdr"


async def connect(path, limit):
    """Open herdr's API socket. On Windows herdr serves it as a named pipe that has the
    socket's path in its name."""
    if not WINDOWS:
        return await asyncio.open_unix_connection(path, limit=limit)
    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader(limit=limit)
    protocol = asyncio.StreamReaderProtocol(reader)
    transport, _ = await loop.create_pipe_connection(lambda: protocol, pipe_name(path))
    return reader, asyncio.StreamWriter(transport, protocol, reader, loop)


def pipe_name(path):
    return rf"\\.\pipe\{path}"


def program(name):
    """The path of a program on PATH. Windows starts npm's .cmd files only by full path."""
    return shutil.which(name) or name


def kill(process):
    """End a process and every process it started."""
    if WINDOWS:
        # pi is a .cmd file, so the process we know is cmd.exe and node runs below it.
        subprocess.run(
            ["taskkill", "/T", "/F", "/PID", str(process.pid)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            **APART,
        )
        return
    import signal

    os.killpg(process.pid, signal.SIGKILL)
