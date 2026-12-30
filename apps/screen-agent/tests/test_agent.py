import asyncio
import io
import time
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from PIL import Image

import host
from agent import unchanged, until_quit
from media import BLOCK, Voice
from problem import Problem


class DemoTests(unittest.TestCase):
    def test_prediction(self):
        correct = Problem.parse("37+58").correct
        for reply in ("37 + 58 is 95.", "Ninety-five!", "ninety five"):
            self.assertTrue(correct(reply))
        for reply in (
            "",
            "195",
            "not 95",
            "1.95",
            "-95",
            "95? Actually 96.",
            "I can't see.",
        ):
            self.assertFalse(correct(reply))

    def test_compare_pixels(self):
        def screenshot(color, note):
            buf = io.BytesIO()
            Image.new("RGB", (20, 20), color).save(buf, "JPEG", comment=note)
            return buf.getvalue()

        first = screenshot("blue", b"a")
        self.assertTrue(unchanged(first, screenshot("blue", b"b")))
        self.assertFalse(unchanged(first, screenshot("red", b"a")))


class AudioTests(unittest.IsolatedAsyncioTestCase):
    async def test_audio_clock(self):
        voice = Voice()
        first = await voice.recv()
        self.assertEqual(bytes(first.planes[0]), bytes(BLOCK))
        voice.microphone(b"ab" * (BLOCK // 2))
        second = await voice.recv()
        self.assertEqual(second.pts, first.samples)
        self.assertEqual(bytes(second.planes[0])[:2], b"ab")

    async def test_typed_question_mutes_microphone(self):
        voice = Voice()
        question = b"q" * BLOCK

        def decode(_):
            voice.microphone(b"m" * BLOCK)
            return question

        with patch("media.decode", decode):
            playing = asyncio.create_task(voice.speak("question.aiff"))
            sent = []
            while not playing.done():
                await asyncio.sleep(0.01)
                while not voice.blocks.empty():
                    sent.append(voice.blocks.get_nowait())
            await playing
        self.assertEqual(sent, [question])
        voice.microphone(b"m" * BLOCK)
        self.assertEqual(voice.blocks.get_nowait(), b"m" * BLOCK)

    async def test_audio_catches_up_after_stall(self):
        voice = Voice()
        await voice.recv()
        for _ in range(4):
            voice.microphone(b"m" * BLOCK)
        await asyncio.sleep(0.08)
        start = time.monotonic()
        for _ in range(4):
            await voice.recv()
        self.assertLess(time.monotonic() - start, 0.04)


class QuitTests(unittest.IsolatedAsyncioTestCase):
    async def answers(self, typed, keyboard, stuck=False, end=False):
        reader, answered = asyncio.StreamReader(), []

        async def answer(text):
            await (asyncio.Event().wait() if stuck else asyncio.sleep(0.01))
            answered.append(text)

        reader.feed_data(typed)
        if end:
            reader.feed_eof()
        async with asyncio.timeout(2):
            await until_quit(reader, answer, keyboard)
        return answered

    async def test_quit_works_while_an_answer_never_comes(self):
        self.assertEqual(await self.answers(b"hello\n/quit\n", True, stuck=True), [])

    async def test_piped_questions_are_answered_before_quit(self):
        self.assertEqual(
            await self.answers(b"one\ntwo\n/quit\nthree\n", False), ["one", "two"]
        )

    async def test_the_end_of_input_lets_questions_finish(self):
        for keyboard in (True, False):
            self.assertEqual(
                await self.answers(b"one\ntwo\n", keyboard, end=True), ["one", "two"]
            )

    async def test_a_failed_answer_ends_the_session(self):
        async def answer(_):
            raise RuntimeError("No spoken response")

        reader = asyncio.StreamReader()
        reader.feed_data(b"hello\n")
        with self.assertRaisesRegex(RuntimeError, "No spoken response"):
            async with asyncio.timeout(2):
                await until_quit(reader, answer, True)


class ModeTests(unittest.IsolatedAsyncioTestCase):
    async def test_watch_checks_the_agent_mode_before_the_paid_session(self):
        from unittest.mock import AsyncMock

        import agent

        failing = AsyncMock(side_effect=RuntimeError("herdr is not running."))
        with (
            patch("herdr_mode.check", failing),
            patch("agent.Live") as live,
            self.assertRaisesRegex(RuntimeError, "herdr is not running"),
        ):
            await agent.watch("display")
        failing.assert_awaited_once()
        live.assert_not_called()

    def test_live_and_watch_default_to_herdr_mode(self):
        import inspect

        import agent
        from live import Live

        self.assertEqual(
            inspect.signature(agent.watch).parameters["mode"].default, "herdr"
        )
        self.assertEqual(inspect.signature(Live).parameters["mode"].default, "herdr")


class OptionTests(unittest.TestCase):
    def test_two_frames_a_second_is_the_default(self):
        import inspect

        import agent
        from live import Live
        from media import FPS, Screen

        self.assertEqual(FPS, 2)
        self.assertEqual(Screen(lambda: b"", lambda exc: None).interval, 0.5)
        self.assertEqual(inspect.signature(Live).parameters["fps"].default, 2)
        self.assertEqual(inspect.signature(agent.watch).parameters["fps"].default, 2)

    def test_live_goes_to_standby_after_30_quiet_seconds_unless_told_otherwise(self):
        import agent

        parse = agent.options().parse_args
        self.assertEqual(parse(["live", "display"]).standby, 30)
        self.assertEqual(parse(["live", "display", "120", "--pi", "ipi"]).standby, 30)
        self.assertEqual(parse(["live", "display", "--standby", "0"]).standby, 0)
        self.assertEqual(parse(["live", "display", "--standby", "45"]).standby, 45)
        self.assertEqual(parse(["watch", "display"]).standby, 0)

    def test_standby_and_frame_rate_options_are_checked(self):
        import argparse

        import agent

        self.assertEqual(
            (agent.standby_seconds("0"), agent.standby_seconds("30")), (0, 30)
        )
        self.assertEqual((agent.frame_rate("1"), agent.frame_rate("0.2")), (1.0, 0.2))
        for check, bad in (
            (agent.standby_seconds, "3"),
            (agent.standby_seconds, "90"),
            (agent.frame_rate, "0"),
            (agent.frame_rate, "10"),
        ):
            with self.assertRaises(argparse.ArgumentTypeError):
                check(bad)


class ResetTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        import io
        import os
        import tempfile
        from contextlib import redirect_stdout

        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.runs = Path(temp.name) / "runs"
        for file in (
            "one/events.jsonl",
            "one/notes.md",
            "one/agents/scout/work/src/a.txt",
            "one/agents/root/work/.keep",
            "two/events.jsonl",
            "two/agents/pi1/work/b.txt",
            "two/agents/pi1/events.jsonl",
        ):
            (self.runs / file).parent.mkdir(parents=True, exist_ok=True)
            (self.runs / file).write_text("x")
        self.project = Path(temp.name) / "project" / "work"
        self.project.mkdir(parents=True)
        for log in self.runs.glob("*/events.jsonl"):
            os.utime(log, (time.time() - 3600,) * 2)  # both sessions ended an hour ago
        self.out = io.StringIO()
        self.enterContext(redirect_stdout(self.out))

    def left(self):
        return sorted(
            p.relative_to(self.runs).as_posix()
            for p in self.runs.rglob("*")
            if p.is_file()
        )

    async def test_reset_frees_the_names_and_clears_scratch_work(self):
        import agent

        with patch("herdr_mode.reset", AsyncMock(return_value=["scout", "root"])):
            await agent.reset(runs=self.runs)
        self.assertEqual(
            self.left(),
            [
                "one/events.jsonl",
                "one/notes.md",
                "two/agents/pi1/events.jsonl",
                "two/events.jsonl",
            ],
        )
        self.assertFalse(
            (self.runs / "one" / "agents").exists()
        )  # empty folders go too
        self.assertTrue(self.project.is_dir())  # a project folder is never touched
        said = self.out.getvalue()
        self.assertIn("with 2 panes: scout, root. Those names are free again.", said)
        self.assertIn("Deleted 3 agent work folders", said)

    async def test_reset_refuses_while_a_session_is_running(self):
        import os

        import agent

        os.utime(self.runs / "two" / "events.jsonl")  # written just now
        closing = AsyncMock(return_value=[])
        before = self.left()
        with patch("herdr_mode.reset", closing):
            with self.assertRaisesRegex(RuntimeError, r"A session is running \(two\)"):
                await agent.reset(runs=self.runs)
            closing.assert_not_awaited()
            self.assertEqual(self.left(), before)
            await agent.reset(force=True, runs=self.runs)
        closing.assert_awaited_once()
        self.assertEqual(len(self.left()), 4)

    async def test_reset_runs_right_after_a_session_stopped(self):
        import agent

        log = self.runs / "two" / "events.jsonl"  # written just now
        log.write_text('{"t": 1, "event": "stats"}\n{"t": 2, "event": "stopped"}\n')
        with patch("herdr_mode.reset", AsyncMock(return_value=None)):
            await agent.reset(runs=self.runs)
        self.assertEqual(len(self.left()), 4)

    async def test_reset_clears_work_when_herdr_is_not_running(self):
        import agent
        from herdr_mode import HerdrError

        down = AsyncMock(side_effect=HerdrError("not_running", "herdr is not running."))
        with patch("herdr_mode.reset", down):
            await agent.reset(runs=self.runs)
        self.assertIn(
            "herdr is not running, so no panes were open.", self.out.getvalue()
        )
        self.assertEqual(len(self.left()), 4)
        with patch("herdr_mode.reset", AsyncMock(return_value=None)):
            await agent.reset(runs=self.runs)
        self.assertIn("was not open, so no names were held.", self.out.getvalue())

    def test_reset_is_a_command_of_its_own(self):
        import agent

        parse = agent.options().parse_args
        self.assertEqual(
            (parse(["reset"]).mode, parse(["reset"]).force), ("reset", False)
        )
        self.assertTrue(parse(["reset", "--force"]).force)


class LimitTests(unittest.TestCase):
    def test_live_runs_for_two_hours_by_default_and_at_most(self):
        import argparse

        import agent

        self.assertEqual(agent.LIVE_MINUTES, 120)
        self.assertEqual(agent.session_minutes("120"), 120)
        for bad in ("0", "121"):
            with self.assertRaises(argparse.ArgumentTypeError):
                agent.session_minutes(bad)


class TerminalTests(unittest.TestCase):
    @unittest.skipIf(host.WINDOWS, "Windows reads typed input in a thread")
    def test_reading_typed_input_leaves_stdout_blocking(self):
        """In a terminal, stdin and stdout are one open file. Reading stdin through the event
        loop made stdout non-blocking, and a long print then failed with BlockingIOError."""
        import os
        import pty
        import subprocess
        import sys

        code = """
import asyncio, os, sys
import host

async def main():
    loop = asyncio.get_running_loop()
    make = lambda: asyncio.StreamReaderProtocol(asyncio.StreamReader())
    await loop.connect_read_pipe(make, host.terminal_input())
    fixed = os.get_blocking(sys.stdout.fileno())
    await loop.connect_read_pipe(make, sys.stdin)  # the old way, as a control
    print(fixed, os.get_blocking(sys.stdout.fileno()), file=sys.stderr)

asyncio.run(main())
"""
        master, slave = pty.openpty()
        try:
            done = subprocess.run(
                [sys.executable, "-c", code],
                stdin=slave,
                stdout=slave,
                stderr=subprocess.PIPE,
                cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                text=True,
                timeout=60,
                check=False,
            )
        finally:
            os.close(master)
            os.close(slave)
        self.assertEqual(done.stderr.split()[-2:], ["True", "False"], done.stderr)

    def test_piped_input_is_read_from_stdin(self):
        with patch("host.sys.stdin") as stdin:
            stdin.isatty.return_value = False
            self.assertIs(host.terminal_input(), stdin)
