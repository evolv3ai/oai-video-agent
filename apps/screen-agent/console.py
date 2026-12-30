"""What a session prints in the terminal: one line per event, as time, who and text.

  0:07.8  gpt-live  Saving that note now.
  0:09.4  tool      save_note called: text=The probe ran.
  0:11.2  backend   Saved "The probe ran" in notes.md.  (2,707 in, 14 out)

Speech arrives a word at a time, from both speakers at once, so it is collected into
whole sentences. An event that arrives while a sentence is being spoken waits for
that sentence, which keeps the lines in the order things started.
"""

import json
import os
import re
import shutil
import sys
import textwrap
import time
from asyncio import get_running_loop

from agents import clip

QUIET = 1.2  # seconds without a new word before a spoken line is printed
HOLD = 5  # the longest an event line waits for a sentence before it cuts in
SHORT = 20  # a sentence shorter than this stays on the line of the next one
INDENT = 20  # the column the text starts in: 8 for the time, 8 for who, 2 between
# A sentence end with the start of the next sentence after it.
BREAK = re.compile(r"[.?!][\"'”’)\]]*\s+(?=\S)")
# The dashboard's colour for each actor.
COLORS = {
    "you": "38;5;75",
    "gpt-live": "38;5;208",
    "backend": "38;5;36",
    "tool": "38;5;178",
    "agent": "38;5;141",
}


def say(*parts, **options):
    """Print to the terminal. A full or closed terminal must never stop the session."""
    try:
        print(*parts, flush=True, **options)
    except (BlockingIOError, BrokenPipeError):
        pass


def utf8():
    """Windows gives piped output a code page that lacks characters this app prints."""
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")


def stamp(seconds):
    """Minutes and seconds since the session started."""
    tenths = round(seconds * 10)
    return f"{tenths // 600:3d}:{tenths % 600 / 10:04.1f}"


def brief(value, size=300):
    """One line for a tool's arguments or result."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return clip(value, size)
    if not isinstance(value, dict):
        return clip(value, size)
    parts = []
    for key, item in value.items():
        if item is None or item == "" or item == []:
            continue
        if isinstance(item, list):
            # A list of records is shown by the first field of each, such as the agent name.
            names = [
                next(iter(x.values()), "") if isinstance(x, dict) else x for x in item
            ]
            item = "[" + ", ".join(map(str, names)) + "]"
        elif isinstance(item, dict):
            item = f"{len(item)} fields"
        parts.append(f"{key}={clip(item, 160)}")
    return clip(", ".join(parts), size)


def took(ms):
    return f"{ms / 1000:.1f} s" if ms >= 1000 else f"{ms} ms"


def describe(event, fields, rate):
    """An event as (who, text, note, failed). None keeps the event off the terminal."""
    get = fields.get
    if event == "session.started":
        return "session", f"started, {get('model')}", "", False
    if event == "session.closed":
        usage = get("usage") or {}
        billed = ", ".join(
            f"{usage[key]} s {name}"
            for key, name in (
                ("active_seconds", "active"),
                ("paused_seconds", "paused"),
            )
            if key in usage
        )
        return "session", "closed", billed and f"server count: {billed}", False
    if event == "session.paused":
        return "session", "standby, waiting for speech", "", False
    if event == "session.resumed":
        return "session", "awake", "", False
    if event == "session.delegation.created":
        return "gpt-live", "hands the request to the backend", "", False
    if event in ("response.completed", "response.done"):
        usage, calls = get("usage") or {}, get("calls") or []
        names = [c.get("name") if isinstance(c, dict) else c for c in calls]
        text = get("text") or (
            f"asks for {', '.join(map(str, names))}" if names else "responded"
        )
        tokens = f"{usage.get('input_tokens') or 0:,} in, {usage.get('output_tokens') or 0:,} out"
        return "backend", text, tokens, False
    if event == "tool_call":
        return "tool", f"{get('name')} called: {brief(get('arguments'))}", "", False
    if event == "tool":
        result, ms = get("result"), get("ms")
        after = f" in {took(ms)}" if isinstance(ms, (int, float)) else ""
        if isinstance(result, dict) and result.get("error"):
            return (
                "tool",
                f"{get('name')} failed{after}: {clip(result['error'], 300)}",
                "",
                True,
            )
        return "tool", f"{get('name')} returned{after}: {brief(result)}", "", False
    if event == "agent_update":
        return "agent", f"{get('agent')} {get('status')}: {get('text')}", "", False
    if event == "prompt":
        return "session", "typed question sent as speech", "", False
    if event == "reply":
        # The same words were printed as GPT-Live spoke them.
        return None
    if event == "stopped":
        heard = (get("samples") or 0) / rate
        note = f"{get('frames') or 0} frames sent, {heard:.1f} s of audio received"
        return "session", "stopped", note, False
    return "session", f"{event} {brief(fields)}".strip(), "", False


def render(seconds, who, text, note="", failed=False):
    """One event as terminal text. In a terminal the columns hold when the text wraps."""
    terminal = sys.stdout.isatty()
    color = terminal and "NO_COLOR" not in os.environ
    width = shutil.get_terminal_size().columns - INDENT if terminal else 0
    # The note follows the text after two spaces and must not break across lines,
    # so its spaces are swapped out while the text is wrapped.
    if note:
        text = f"{text} \0({note})".replace(f"({note})", f"({note})".replace(" ", "\0"))
    lines = []
    for part in str(text).split("\n"):
        part = " ".join(part.split())
        wrapped = textwrap.wrap(part, width) if width > 20 else [part]
        lines += [line.replace("\0", " ").strip() for line in wrapped] or [""]
    body = ("\n" + " " * INDENT).join(lines)
    when = stamp(seconds) if seconds is not None else " " * 8
    label = f"{who:<8}"
    if color:
        if note and body.endswith(f"({note})"):
            body = f"{body[: -len(note) - 2]}\033[2m({note})\033[0m"
        if failed:
            body = f"\033[31m{body}\033[0m"
        when = f"\033[2m{when}\033[0m"
        label = f"\033[{COLORS.get(who, '2')}m{label}\033[0m"
    return f"{when}  {label}  {body}"


def tell(text, who=""):
    """A line outside a session, such as the check before it starts."""
    say(render(None, who, str(text)))


class Console:
    """The terminal lines of one session."""

    def __init__(self, rate):
        self.rate = rate  # audio samples a second, to report seconds of audio
        self.speech = {}  # who: the sentence being spoken, as start, text and quiet timer
        self.held = []  # event lines waiting for a sentence, with the time they arrived
        self.cut = {}  # who: when an event last cut into their sentence

    def event(self, record):
        """Print a logged event."""
        fields = {k: v for k, v in record.items() if k not in ("t", "event")}
        line = describe(record["event"], fields, self.rate)
        if line is None:
            return
        if self.speech:
            self.held.append((time.monotonic(), (record["t"], *line)))
        else:
            say(render(record["t"], *line))

    def tell(self, text, who=""):
        """A line with no time, printed after everything that came before it."""
        self.close()
        tell(text, who)

    def speak(self, seconds, who, delta):
        """Add transcript text to a speaker's sentence and print the sentences that ended."""
        now = time.monotonic()
        sentence = self.speech.get(who)
        if sentence is None:
            # Words that follow a cut continue the sentence that was cut.
            cut = self.cut.pop(who, None)
            resumed = cut is not None and now - cut < QUIET
            sentence = self.speech[who] = {
                "start": seconds,
                "text": "… " if resumed else "",
                "timer": None,
            }
        sentence["text"] += delta
        while found := next(
            (m for m in BREAK.finditer(sentence["text"]) if m.end() >= SHORT), None
        ):
            done, rest = (
                sentence["text"][: found.end()],
                sentence["text"][found.end() :],
            )
            say(render(sentence["start"], who, done))
            sentence["start"], sentence["text"] = seconds, rest
            self.release()
        if self.held and now - self.held[0][0] > HOLD:
            for speaker in list(self.speech):
                self.end(speaker, cut=True)
            return
        if sentence["timer"]:
            sentence["timer"].cancel()
        sentence["timer"] = get_running_loop().call_later(QUIET, self.quiet)

    def quiet(self):
        """End every sentence whose speaker went quiet, the oldest first. The Windows clock
        moves in steps of 16 ms, so two sentences can run out at the same moment."""
        loop = get_running_loop()
        now = loop.time() + time.get_clock_info("monotonic").resolution
        over = [who for who, s in self.speech.items() if s["timer"].when() <= now]
        for who in sorted(over, key=lambda who: self.speech[who]["start"]):
            self.end(who)

    def end(self, who, cut=False):
        """Print what a speaker has said so far, then the event lines that waited for it."""
        sentence = self.speech.pop(who, None)
        if sentence is None:
            return
        if sentence["timer"]:
            sentence["timer"].cancel()
        text = sentence["text"].strip()
        if text and text != "…":
            if cut:
                self.cut[who] = time.monotonic()
                text += " …"
            say(render(sentence["start"], who, text))
        self.release()

    def release(self):
        """Print the held event lines that started before every sentence still being spoken."""
        first = min((s["start"] for s in self.speech.values()), default=None)
        while self.held and (first is None or self.held[0][1][0] < first):
            say(render(*self.held.pop(0)[1]))

    def close(self):
        """Print everything that is waiting."""
        for who in list(self.speech):
            self.end(who)
        self.release()
