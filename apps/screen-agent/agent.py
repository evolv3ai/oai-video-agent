import argparse
import asyncio
import io
import os
import re
import shutil
import subprocess
import sys
import time
from contextlib import ExitStack, closing
from pathlib import Path

from PIL import Image, ImageChops

import host
from agents import MODES, load
from console import tell, utf8
from host import calculator
from live import Live
from media import FPS, RATE, SAMPLES, Feed, capture
from problem import Problem

PROMPTS = {
    "/explain": "Explain what is on screen, what the person is doing, and what visible details support your explanation. Separate anything uncertain.",
    "/changes": "What changed since my previous question? Describe the sequence and point out anything unexpected.",
    "/next": "What is the next useful check based on this screen? Give one reason. Do not take any action.",
}


def select_window(target):
    if target == "display":
        return None
    if target == "calculator" and not host.WINDOWS:
        return calculator("window")
    if target.isascii() and re.fullmatch(r"display[1-9]\d*", target):
        return host.select_monitor(target)
    if target.isascii() and target.isdecimal() and int(target) > 0:
        return host.select_window(target)
    if host.WINDOWS:
        raise ValueError(
            "Choose display, a monitor from just agent monitors, "
            "or a window ID from just agent windows."
        )
    raise ValueError("Choose display, calculator, or a window ID from the capture Mac.")


def unchanged(a, b):
    with Image.open(io.BytesIO(a)) as left, Image.open(io.BytesIO(b)) as right:
        return (
            left.size == right.size and not ImageChops.difference(left, right).getbbox()
        )


async def demo(problem):
    if host.WINDOWS:
        raise RuntimeError("The Calculator demo needs macOS.")
    for prompt in ("open", "solve", "result"):
        if not Path(f".data/prompts/{prompt}.mp3").is_file():
            raise SystemExit(
                "Generate the three prompts with just speech prompts. "
                "For a Mini demo, also run just mini prompts."
            )
    subprocess.run(["open", "-a", "Calculator"], check=True)
    await asyncio.sleep(1)
    window = calculator("window")

    async def press(key):
        await asyncio.to_thread(calculator, key, window)
        await asyncio.sleep(0.55)

    await press("clear")
    await press("clear")

    def grab():
        return capture(window)

    await Live(grab).run(lambda session: exercise(session, problem, press, grab))


async def exercise(session, problem, press, grab):
    session.log("problem", expression=problem.expression, expected=problem.answer)
    name = await session.ask("open")
    if "calculator" not in name.lower():
        raise RuntimeError("App not identified. Stopping.")
    for key in problem.expression:
        await press(key)
        session.log("key", key=key)
    before = await asyncio.to_thread(grab)
    (session.folder / "before.jpg").write_bytes(before)
    prediction = await session.ask("solve")
    if not problem.correct(prediction):
        raise RuntimeError(f"Expected {problem.answer}. Enter withheld.")
    if not unchanged(before, await asyncio.to_thread(grab)):
        raise RuntimeError("Calculator changed during prediction. Enter withheld.")
    session.log("sending_enter")
    await press("enter")
    session.log("enter")
    after = await asyncio.to_thread(grab)
    (session.folder / "after.jpg").write_bytes(after)
    if unchanged(before, after) or not problem.correct(await session.ask("result")):
        raise RuntimeError("Result was not confirmed")
    session.log("verified")


LIVE_MINUTES = 120  # default and longest live session: two hours


STANDBY = 30  # quiet seconds before a live session goes to standby


def standby_seconds(value):
    seconds = int(value)
    if seconds and not 5 <= seconds <= 60:
        raise argparse.ArgumentTypeError("Use 0 for no standby, or 5 to 60 seconds.")
    return seconds


def frame_rate(value):
    rate = float(value)
    if not 0.1 <= rate <= 4:
        raise argparse.ArgumentTypeError("Use 0.1 to 4 frames a second.")
    return rate


def session_minutes(value):
    minutes = int(value)
    if not 1 <= minutes <= LIVE_MINUTES:
        raise argparse.ArgumentTypeError(f"Use 1 to {LIVE_MINUTES} minutes.")
    return minutes


async def until_quit(reader, answer, keyboard):
    """Answer lines in order until /quit. A person at the keyboard who types it is done at
    once, also during an answer that never comes. In piped input the lines before it are
    answered first."""
    lines = asyncio.Queue()

    async def read():
        text = ""
        while line := await reader.readline():
            text = line.decode().strip()
            if text == "/quit":
                break
            lines.put_nowait(text)
        lines.put_nowait(None)
        return text == "/quit" and keyboard

    async def work():
        while (text := await lines.get()) is not None:
            await answer(text)

    reading, working = asyncio.create_task(read()), asyncio.create_task(work())
    try:
        done, _ = await asyncio.wait(
            {reading, working}, return_when=asyncio.FIRST_COMPLETED
        )
        if working in done or not reading.result():
            await working
    finally:
        reading.cancel()
        working.cancel()
        await asyncio.gather(reading, working, return_exceptions=True)


async def watch(target, voice=False, minutes=5, mode="herdr", standby=0, fps=FPS):
    window = select_window(target)
    # Check the agent mode before the paid session starts.
    tell(await load(mode).check(), "setup")
    reader, stop_reading = await host.typed()
    devices = ExitStack()
    speaker = None
    if voice:
        import sounddevice as sd

        speaker = devices.enter_context(
            sd.RawOutputStream(samplerate=RATE, channels=1, dtype="int16")
        )

    async def questions(session):
        if voice:
            # Open the microphone once the call is up so no backlog builds.
            devices.enter_context(
                sd.RawInputStream(
                    samplerate=RATE,
                    channels=1,
                    dtype="int16",
                    blocksize=SAMPLES,
                    callback=session.voice.microphone,
                )
            )
        ways = "Speak or type" if voice else "Type"
        show = session.console.tell
        show(
            f"Sharing {target} for up to {minutes} minutes. {ways} a question, /help or /quit.",
            "setup",
        )
        turn = 0

        async def answer(text):
            nonlocal turn
            if not text:
                return
            if text == "/status":
                show(
                    f"Sharing {target} | {session.screen.count} frames | {session.folder}"
                )
                return
            if text == "/agents":
                listed = await session.agents.call("list_agents", {})
                for agent in listed["agents"] or ["No agents."]:
                    show(agent)
                return
            if text.startswith("/") and text not in PROMPTS:
                show("/explain  /changes  /next  /status  /agents  /help  /quit")
                return
            text = PROMPTS.get(text, text)
            if len(text) > 500:
                show("Keep each question under 501 characters.")
                return
            turn += 1
            audio = session.folder / f"question-{turn}{host.SPEECH}"
            await asyncio.to_thread(host.say, text, audio)
            await session.ask(f"question-{turn}", audio)
            show("Next question or /quit")

        await until_quit(reader, answer, sys.stdin.isatty())

    try:
        feed = Feed(window)
        devices.callback(feed.close)
        await asyncio.to_thread(feed.grab)  # a frame first, then the paid session
        async with asyncio.timeout(minutes * 60) as timer:
            info = {"target": target, "voice": voice, "minutes": minutes}
            await Live(feed.grab, speaker, mode, info, standby, fps).run(questions)
    except TimeoutError:
        if not timer.expired():
            raise
        tell(f"{minutes}-minute limit reached.")
    finally:
        devices.close()
        stop_reading()


RUNS = Path(".data/runs")  # one folder per session


def running(runs=RUNS, fresh=15):
    """Sessions that are running now. A session writes its log at least every five seconds,
    and its last event is stopped."""
    now = time.time()
    return sorted(
        log.parent.name
        for log in Path(runs).glob("*/events.jsonl")
        if now - log.stat().st_mtime < fresh
        and '"event": "stopped"'
        not in log.read_text(encoding="utf-8").rstrip().rpartition("\n")[2]
    )


def clear_work(runs=RUNS):
    """Delete the scratch folders agents worked in. Returns the folders removed.

    Only <run>/agents/<name>/work goes. Session logs, recordings and notes stay, and so
    does any project folder an agent was pointed at.
    """
    removed = []
    for work in sorted(Path(runs).glob("*/agents/*/work")):
        if work.is_symlink():
            work.unlink()
        else:
            shutil.rmtree(work)
        removed.append(work)
        for folder in (
            work.parent,
            work.parent.parent,
        ):  # the agent's folder, then agents/
            if not any(folder.iterdir()):
                folder.rmdir()
    return removed


async def reset(force=False, runs=RUNS):
    """Free the names of voice-started agents and clear their scratch work."""
    if (live := running(runs)) and not force:
        raise RuntimeError(
            f"A session is running ({', '.join(live)}). Quit it first, or add --force "
            "to close its agents and delete their work too."
        )
    herdr = load("herdr")
    try:
        closed = await herdr.reset()
    except herdr.HerdrError as exc:
        if exc.code != "not_running":
            raise
        tell("herdr is not running, so no panes were open.", "reset")
    else:
        if closed is None:
            said = f"herdr workspace {herdr.WORKSPACE} was not open, so no names were held."
        else:
            said = (
                f"Closed herdr workspace {herdr.WORKSPACE} with {len(closed)} panes: "
                f"{', '.join(closed)}. Those names are free again."
            )
        tell(said, "reset")
    removed = clear_work(runs)
    tell(f"Deleted {len(removed)} agent work folders in {runs}.", "reset")


async def talk(seconds):
    import sounddevice as sd

    with (
        closing(Feed()) as feed,
        sd.RawOutputStream(samplerate=RATE, channels=1, dtype="int16") as speaker,
    ):
        await asyncio.to_thread(feed.grab)  # a frame first, then the paid session
        session = Live(feed.grab, speaker)
        with sd.RawInputStream(
            samplerate=RATE,
            channels=1,
            dtype="int16",
            blocksize=SAMPLES,
            callback=session.voice.microphone,
        ):
            await session.run(lambda _: asyncio.sleep(seconds))


def options():
    """The command line of every mode."""
    parser = argparse.ArgumentParser()
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("windows")
    modes.add_parser("monitors")
    modes.add_parser("demo").add_argument("expression", nargs="?", default="37+58")
    typed = modes.add_parser("watch")
    typed.add_argument("target")
    live = modes.add_parser("live")
    live.add_argument("target")
    live.add_argument("minutes", type=session_minutes, nargs="?", default=LIVE_MINUTES)
    for sub in (typed, live):
        # herdr: agents and terminals in herdr panes. pi: private pi processes.
        sub.add_argument("--agents", choices=MODES, default="herdr")
        # Your own command that starts pi in a herdr pane, such as the ipi function.
        sub.add_argument("--pi", metavar="COMMAND")
        # Go to standby ($0.02 a minute) after this many quiet seconds. 0 keeps it
        # active. A live session does it by default, a typed one only when asked.
        sub.add_argument(
            "--standby",
            type=standby_seconds,
            default=STANDBY if sub is live else 0,
            metavar="SECONDS",
        )
        # Screen frames sent each second. Fewer frames mean fewer context resets.
        sub.add_argument("--fps", type=frame_rate, default=FPS)
    modes.add_parser("talk").add_argument("seconds", type=int)
    # Close voice-started agents and delete their scratch work. --force does it
    # while a session is running.
    modes.add_parser("reset").add_argument("--force", action="store_true")
    return parser


if __name__ == "__main__":
    utf8()
    os.umask(0o077)
    parser = options()
    args = parser.parse_args()
    try:
        if args.mode not in ("reset", "demo"):
            host.check()
        if args.mode == "reset":
            asyncio.run(reset(args.force))
        elif args.mode == "windows":
            print(host.windows())
        elif args.mode == "monitors":
            print(host.monitors())
        elif args.mode == "demo":
            asyncio.run(demo(Problem.parse(args.expression)))
        elif args.mode in ("watch", "live"):
            if args.pi:
                if args.agents != "herdr":
                    raise ValueError(
                        "--pi needs herdr mode. The command is typed in a herdr pane."
                    )
                load("herdr").PI_COMMAND = args.pi
            asyncio.run(
                watch(
                    args.target,
                    args.mode == "live",
                    getattr(args, "minutes", 5),
                    args.agents,
                    args.standby,
                    args.fps,
                )
            )
        else:
            asyncio.run(talk(args.seconds))
    except (ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from exc
    except KeyboardInterrupt:
        pass
