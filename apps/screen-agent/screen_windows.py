"""The Windows counterpart of screen.swift and of the window list in calculator.swift.

    python screen_windows.py [window id | display2]

Streams the main display, another monitor, or one window, as JPEG frames on stdout until stdout closes.
The records are the ones screen.swift writes: a 4 byte big endian length, then that many
bytes of JPEG. A length of 0 means the screen has not changed. Exit code 2 means trying
again will not help. Any other exit can be retried.
"""

import ctypes
import io
import sys
import time
from ctypes import wintypes as w
from pathlib import PureWindowsPath

from PIL import Image, ImageGrab

INTERVAL = 0.25  # the highest --fps
FINAL = 2
GONE = "Window is unavailable. List windows again on the capture PC."
NO_MONITOR = "{} is not connected. List monitors with just agent monitors."
LOCKED = "Unlock the Windows desktop before starting."

user32 = ctypes.WinDLL("user32", use_last_error=True)
gdi32 = ctypes.WinDLL("gdi32")
kernel32 = ctypes.WinDLL("kernel32")
dwmapi = ctypes.WinDLL("dwmapi")
wtsapi32 = ctypes.WinDLL("wtsapi32")

# Handles are pointers. Without these, ctypes passes and returns them as 32 bit integers.
ENUM = ctypes.WINFUNCTYPE(w.BOOL, w.HWND, w.LPARAM)
MONITOR_ENUM = ctypes.WINFUNCTYPE(
    w.BOOL, w.HMONITOR, w.HDC, ctypes.POINTER(w.RECT), w.LPARAM
)


class MonitorInfo(ctypes.Structure):
    """MONITORINFOEXW"""

    _fields_ = [
        ("size", w.DWORD),
        ("area", w.RECT),
        ("work_area", w.RECT),
        ("flags", w.DWORD),
        ("device", w.WCHAR * 32),
    ]


for function, result, arguments in (
    (user32.EnumWindows, w.BOOL, (ENUM, w.LPARAM)),
    (user32.IsWindow, w.BOOL, (w.HWND,)),
    (user32.IsWindowVisible, w.BOOL, (w.HWND,)),
    (user32.IsIconic, w.BOOL, (w.HWND,)),
    (user32.GetWindowTextLengthW, ctypes.c_int, (w.HWND,)),
    (user32.GetWindowLongW, w.LONG, (w.HWND, ctypes.c_int)),
    (user32.GetWindowRect, w.BOOL, (w.HWND, ctypes.POINTER(w.RECT))),
    (user32.GetWindowThreadProcessId, w.DWORD, (w.HWND, ctypes.POINTER(w.DWORD))),
    (
        user32.EnumDisplayMonitors,
        w.BOOL,
        (w.HDC, ctypes.POINTER(w.RECT), MONITOR_ENUM, w.LPARAM),
    ),
    (user32.GetMonitorInfoW, w.BOOL, (w.HMONITOR, ctypes.POINTER(MonitorInfo))),
    (user32.GetDC, w.HDC, (w.HWND,)),
    (user32.ReleaseDC, ctypes.c_int, (w.HWND, w.HDC)),
    (user32.PrintWindow, w.BOOL, (w.HWND, w.HDC, w.UINT)),
    (gdi32.CreateCompatibleDC, w.HDC, (w.HDC,)),
    (gdi32.CreateCompatibleBitmap, w.HBITMAP, (w.HDC, ctypes.c_int, ctypes.c_int)),
    (gdi32.SelectObject, w.HGDIOBJ, (w.HDC, w.HGDIOBJ)),
    (
        gdi32.BitBlt,
        w.BOOL,
        (w.HDC, *[ctypes.c_int] * 4, w.HDC, ctypes.c_int, ctypes.c_int, w.DWORD),
    ),
    (gdi32.DeleteObject, w.BOOL, (w.HGDIOBJ,)),
    (gdi32.DeleteDC, w.BOOL, (w.HDC,)),
    (
        gdi32.GetDIBits,
        ctypes.c_int,
        (w.HDC, w.HBITMAP, w.UINT, w.UINT, w.LPVOID, w.LPVOID, w.UINT),
    ),
    (kernel32.OpenProcess, w.HANDLE, (w.DWORD, w.BOOL, w.DWORD)),
    (kernel32.CloseHandle, w.BOOL, (w.HANDLE,)),
    (
        kernel32.QueryFullProcessImageNameW,
        w.BOOL,
        (w.HANDLE, w.DWORD, w.LPWSTR, ctypes.POINTER(w.DWORD)),
    ),
    (
        dwmapi.DwmGetWindowAttribute,
        ctypes.c_long,
        (w.HWND, w.DWORD, w.LPVOID, w.DWORD),
    ),
    (
        wtsapi32.WTSQuerySessionInformationW,
        w.BOOL,
        (
            w.HANDLE,
            w.DWORD,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(w.DWORD),
        ),
    ),
    (wtsapi32.WTSFreeMemory, None, (ctypes.c_void_p,)),
):
    function.restype, function.argtypes = result, arguments

# Real pixels instead of scaled ones, on every monitor.
ctypes.WinDLL("shcore").SetProcessDpiAwareness(2)


def locked():
    """True while the session is locked. A UAC prompt does not count, because it ends."""
    data, size = ctypes.c_void_p(), w.DWORD()
    current, info_ex = 0xFFFFFFFF, 25  # WTS_CURRENT_SESSION, WTSSessionInfoEx
    if not wtsapi32.WTSQuerySessionInformationW(
        None, current, info_ex, ctypes.byref(data), ctypes.byref(size)
    ):
        return False
    try:
        # WTSINFOEXW: level, padding, session id, state, flags. A flag of 0 is locked.
        return ctypes.cast(data, ctypes.POINTER(w.LONG))[4] == 0
    finally:
        wtsapi32.WTSFreeMemory(data)


def bounds(window):
    rect = w.RECT()
    user32.GetWindowRect(window, ctypes.byref(rect))
    return rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top


def owner(window):
    """The program a window belongs to, without its path or extension."""
    pid = w.DWORD()
    user32.GetWindowThreadProcessId(window, ctypes.byref(pid))
    process = kernel32.OpenProcess(0x1000, False, pid.value)  # limited information
    if not process:
        return "unknown"
    try:
        path, size = ctypes.create_unicode_buffer(1024), w.DWORD(1024)
        kernel32.QueryFullProcessImageNameW(process, 0, path, ctypes.byref(size))
        return PureWindowsPath(path.value).stem or "unknown"
    finally:
        kernel32.CloseHandle(process)


def shareable(window):
    """A window a person would recognise: visible, titled and not a tool window."""
    cloaked = w.DWORD()  # set for suspended store apps and other virtual desktops
    dwmapi.DwmGetWindowAttribute(window, 14, ctypes.byref(cloaked), 4)
    tool_window = user32.GetWindowLongW(window, -20) & 0x80
    return bool(
        user32.IsWindowVisible(window)
        and not user32.IsIconic(window)
        and not cloaked.value
        and not tool_window
        and user32.GetWindowTextLengthW(window)
        and min(bounds(window)[2:]) > 1
    )


def windows():
    """The ids of the windows that can be shared, front to back."""
    found = []

    @ENUM
    def visit(window, _):
        if shareable(window):
            found.append(window)
        return True

    user32.EnumWindows(visit, 0)
    return found


def listing():
    """One line for each window, in the format of the macOS list. No titles."""
    lines = []
    for window in windows():
        x, y, width, height = bounds(window)
        lines.append(f"{window}  {owner(window)}  {width}x{height}  at ({x}, {y})")
    return "\n".join(lines)


def paint(width, height, draw):
    """An image of what draw(screen, memory) puts in a bitmap, or None if it fails."""
    screen = user32.GetDC(None)
    memory = gdi32.CreateCompatibleDC(screen)
    bitmap = gdi32.CreateCompatibleBitmap(screen, width, height)
    before = gdi32.SelectObject(memory, bitmap)
    try:
        if not draw(screen, memory):
            return None
        gdi32.SelectObject(memory, before)  # GetDIBits needs the bitmap deselected
        # BITMAPINFOHEADER for 32 bit rows from top to bottom.
        header = b"".join(
            value.to_bytes(size, "little", signed=True)
            for value, size in (
                (40, 4),
                (width, 4),
                (-height, 4),
                (1, 2),
                (32, 2),
                *[(0, 4)] * 6,
            )
        )
        pixels = ctypes.create_string_buffer(width * height * 4)
        if not gdi32.GetDIBits(
            memory, bitmap, 0, height, pixels, ctypes.create_string_buffer(header), 0
        ):
            return None
        return Image.frombuffer("RGB", (width, height), pixels.raw, "raw", "BGRX", 0, 1)
    finally:
        gdi32.SelectObject(memory, before)
        gdi32.DeleteObject(bitmap)
        gdi32.DeleteDC(memory)
        user32.ReleaseDC(None, screen)


def shoot(window):
    """One window, also when others cover it.

    PW_RENDERFULLCONTENT is what makes this work for windows drawn by the GPU, such as
    browsers and Windows Terminal. Copying their device context gives a black image.
    """
    _, _, width, height = bounds(window)
    if min(width, height) < 2:
        return None
    return paint(width, height, lambda _, to: user32.PrintWindow(window, to, 2))


def monitors():
    """Every monitor by name, as (x, y, width, height). display2 is \\\\.\\DISPLAY2."""
    found = {}

    @MONITOR_ENUM
    def visit(monitor, *_):
        info = MonitorInfo(size=ctypes.sizeof(MonitorInfo))
        if user32.GetMonitorInfoW(monitor, ctypes.byref(info)):
            r = info.area
            name = info.device.rpartition("\\")[2].lower()
            found[name] = r.left, r.top, r.right - r.left, r.bottom - r.top
        return True

    user32.EnumDisplayMonitors(None, None, visit, 0)
    return dict(sorted(found.items(), key=lambda item: (len(item[0]), item[0])))


def monitor_listing():
    """One line for each monitor, with where it is from the primary one."""
    found = monitors()
    # The primary monitor is always the one at (0, 0).
    wide, high = next(m[2:] for m in found.values() if m[:2] == (0, 0))
    lines = []
    for name, (x, y, width, height) in found.items():
        place = (
            "primary"
            if (x, y) == (0, 0)
            else "right of primary"
            if x >= wide
            else "left of primary"
            if x + width <= 0
            else "below primary"
            if y >= high
            else "above primary"
        )
        lines.append(f"{name}  {width}x{height}  at ({x}, {y})  {place}")
    return "\n".join(lines)


def shoot_monitor(name):
    """One monitor, without reading the others."""
    if not (place := monitors().get(name)):
        return None
    x, y, width, height = place
    return paint(
        width,
        height,
        lambda screen, to: gdi32.BitBlt(
            to,
            0,
            0,
            width,
            height,
            screen,
            x,
            y,
            0x00CC0020,  # SRCCOPY
        ),
    )


def frame(source=None):
    """The current picture of the primary monitor, a monitor by name or a window by id, or
    None when there is none to take right now, as while a
    window is minimised or a UAC prompt covers the desktop."""
    if source is None:
        try:
            return ImageGrab.grab().convert("RGB")
        except OSError:
            return None
    if isinstance(source, str):
        return shoot_monitor(source)
    return None if user32.IsIconic(source) else shoot(source)


def stop(message, code):
    print(message, file=sys.stderr, flush=True)
    raise SystemExit(code)


def stream(source=None):
    last = None
    while True:
        started = time.perf_counter()
        if locked():
            stop(LOCKED if last is None else "The screen is locked.", FINAL)
        if isinstance(source, int) and not user32.IsWindow(source):
            stop(GONE, FINAL)
        # A monitor can come back, for example after it slept, so this can be retried.
        if isinstance(source, str) and source not in monitors():
            stop(NO_MONITOR.format(source), 1)
        image = frame(source)
        data = b""
        if image is not None and (pixels := (image.size, image.tobytes())) != last:
            last = pixels
            jpeg = io.BytesIO()
            image.save(jpeg, "JPEG", quality=90)
            data = jpeg.getvalue()
        try:
            sys.stdout.buffer.write(len(data).to_bytes(4) + data)
            sys.stdout.buffer.flush()
        except OSError:  # the app has gone
            return
        time.sleep(max(0, INTERVAL - (time.perf_counter() - started)))


if __name__ == "__main__":
    chosen = sys.argv[1] if len(sys.argv) > 1 else None
    stream(int(chosen) if chosen and chosen.isdecimal() else chosen)
