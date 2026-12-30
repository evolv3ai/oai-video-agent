import asyncio
import io
import os
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import console
from console import Console, describe, render, stamp


class LineTests(unittest.TestCase):
    def line(self, event, **fields):
        return render(7.84, *describe(event, fields, 48000))

    def test_each_event_is_one_line_of_time_who_and_text(self):
        self.assertEqual(
            self.line("session.started", model="gpt-live-1.2"),
            "  0:07.8  session   started, gpt-live-1.2",
        )
        self.assertEqual(
            self.line("session.delegation.created", id="item_1"),
            "  0:07.8  gpt-live  hands the request to the backend",
        )
        self.assertEqual(
            self.line(
                "tool_call", name="save_note", arguments='{"text":"The probe ran."}'
            ),
            "  0:07.8  tool      save_note called: text=The probe ran.",
        )
        self.assertEqual(
            self.line(
                "tool",
                name="save_note",
                result={"saved": True, "file": "notes.md"},
                ms=4700,
            ),
            "  0:07.8  tool      save_note returned in 4.7 s: saved=True, file=notes.md",
        )
        self.assertEqual(
            self.line("agent_update", agent="scout", status="finished", text="banana"),
            "  0:07.8  agent     scout finished: banana",
        )
        self.assertEqual(
            self.line("stopped", frames=3, samples=96000),
            "  0:07.8  session   stopped  (3 frames sent, 2.0 s of audio received)",
        )

    def test_backend_response_shows_what_it_wrote_or_the_tool_it_asked_for(self):
        usage = {"input_tokens": 2707, "output_tokens": 14}
        self.assertEqual(
            self.line(
                "response.completed",
                usage=usage,
                text="Saved it in notes.md.",
                calls=[],
            ),
            "  0:07.8  backend   Saved it in notes.md.  (2,707 in, 14 out)",
        )
        self.assertEqual(
            self.line("response.completed", usage=usage, text="", calls=["save_note"]),
            "  0:07.8  backend   asks for save_note  (2,707 in, 14 out)",
        )
        # The arguments are on the tool line above it, so the name is enough here.
        call = {"name": "create_agent", "arguments": '{"name":"scout"}'}
        self.assertEqual(
            self.line("response.completed", usage=usage, text="", calls=[call]),
            "  0:07.8  backend   asks for create_agent  (2,707 in, 14 out)",
        )

    def test_failed_tool_and_lists_read_plainly(self):
        failed = self.line(
            "tool", name="view_agent", result={"error": "No agent named ghost"}, ms=3
        )
        self.assertEqual(
            failed,
            "  0:07.8  tool      view_agent failed in 3 ms: No agent named ghost",
        )
        listed = {
            "agents": [
                {"agent": "scout", "kind": "pi"},
                {"agent": "path", "kind": "terminal"},
            ]
        }
        self.assertIn(
            "returned: agents=[scout, path]",
            self.line("tool", name="list_agents", result=listed),
        )

    def test_reply_is_not_printed_twice(self):
        self.assertIsNone(describe("reply", {"text": "Ninety-five."}, 48000))

    def test_time_reads_as_minutes_and_seconds(self):
        self.assertEqual(
            [stamp(0.63), stamp(59.96), stamp(2576.57)],
            ["  0:00.6", "  1:00.0", " 42:56.6"],
        )

    def test_long_text_wraps_under_the_text_column_in_a_terminal(self):
        size = os.terminal_size((60, 24))
        with (
            patch("console.sys.stdout.isatty", return_value=True, create=True),
            patch("console.shutil.get_terminal_size", return_value=size),
            patch.dict(os.environ, {"NO_COLOR": "1"}),
        ):
            shown = render(
                7.84,
                "backend",
                "Scout is idle. " * 5 + "\nPath is working.",
                "8,912 in, 16 out",
            )
        lines = shown.split("\n")
        self.assertTrue(all(len(line) <= 60 for line in lines))
        self.assertTrue(all(line.startswith(" " * 20) for line in lines[1:]))
        self.assertEqual(lines[-1].strip(), "Path is working.  (8,912 in, 16 out)")

    def test_colour_only_in_a_terminal(self):
        self.assertNotIn("\033", render(1, "tool", "x"))
        with (
            patch("console.sys.stdout.isatty", return_value=True, create=True),
            patch.dict(os.environ),
        ):
            os.environ.pop("NO_COLOR", None)
            self.assertIn("\033[38;5;178mtool", render(1, "tool", "x"))
            os.environ["NO_COLOR"] = "1"
            self.assertNotIn("\033", render(1, "tool", "x"))


class SpeechTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.out = io.StringIO()
        self.enterContext(redirect_stdout(self.out))
        self.enterContext(patch("console.QUIET", 0.05))
        self.console = Console(48000)

    def lines(self):
        return self.out.getvalue().splitlines()

    def say(self, seconds, who, *deltas):
        for delta in deltas:
            self.console.speak(seconds, who, delta)

    async def test_two_speakers_never_share_a_line(self):
        self.say(1.0, "you", " How are", " we")
        self.say(1.2, "gpt-live", "About", " 44 seconds in")
        self.say(1.3, "you", " doing")
        self.say(1.4, "gpt-live", ", and no agents running.")
        await asyncio.sleep(0.1)
        self.assertEqual(
            self.lines(),
            [
                "  0:01.0  you       How are we doing",
                "  0:01.2  gpt-live  About 44 seconds in, and no agents running.",
            ],
        )

    async def test_a_sentence_prints_when_the_next_one_starts(self):
        self.say(2.0, "gpt-live", "Scout is running the tests now", ".", " It")
        self.assertEqual(
            self.lines(), ["  0:02.0  gpt-live  Scout is running the tests now."]
        )
        self.say(3.0, "gpt-live", " will report back.")
        await asyncio.sleep(0.1)
        self.assertEqual(self.lines()[1], "  0:02.0  gpt-live  It will report back.")

    async def test_short_openers_and_decimals_stay_on_the_line(self):
        self.say(2.0, "gpt-live", "Okay", ".", " That is $0", ".", "05 a minute", ".")
        await asyncio.sleep(0.1)
        self.assertEqual(
            self.lines(), ["  0:02.0  gpt-live  Okay. That is $0.05 a minute."]
        )

    async def test_an_event_waits_for_the_sentence_being_spoken(self):
        self.say(7.8, "gpt-live", "Saving that")
        self.console.event(
            {"t": 8.1, "event": "tool_call", "name": "save_note", "arguments": "{}"}
        )
        self.assertEqual(self.lines(), [])
        self.say(8.2, "gpt-live", " note now.")
        await asyncio.sleep(0.1)
        self.assertEqual(
            self.lines(),
            [
                "  0:07.8  gpt-live  Saving that note now.",
                "  0:08.1  tool      save_note called:",
            ],
        )

    async def test_an_event_cuts_in_when_a_sentence_runs_too_long(self):
        with patch("console.HOLD", 0.005):
            self.say(1.0, "you", " Start an agent named Scout and")
            self.console.event({"t": 2.0, "event": "session.paused"})
            await asyncio.sleep(0.02)
            self.say(3.0, "you", " have it")
            self.say(3.1, "you", " run the tests.")
            await asyncio.sleep(0.1)
        self.assertEqual(
            self.lines(),
            [
                "  0:01.0  you       Start an agent named Scout and have it …",
                "  0:02.0  session   standby, waiting for speech",
                "  0:03.1  you       … run the tests.",
            ],
        )

    async def test_events_print_at_once_when_nobody_is_speaking(self):
        self.console.event(
            {"t": 0.63, "event": "session.started", "model": "gpt-live-1.2"}
        )
        self.assertEqual(self.lines(), ["  0:00.6  session   started, gpt-live-1.2"])

    async def test_close_prints_what_is_waiting(self):
        self.say(5.0, "gpt-live", "Still checking")
        self.console.event({"t": 5.5, "event": "stopped", "frames": 2, "samples": 0})
        self.console.close()
        self.assertEqual(len(self.lines()), 2)
        self.assertEqual(self.lines()[0], "  0:05.0  gpt-live  Still checking")

    async def test_a_plain_line_comes_after_pending_speech(self):
        self.say(5.0, "gpt-live", "Done.")
        self.console.tell("Next question or /quit")
        self.assertEqual(
            self.lines(),
            ["  0:05.0  gpt-live  Done.", " " * 20 + "Next question or /quit"],
        )
        self.assertEqual(
            console.render(None, "setup", "Recording run"),
            " " * 10 + "setup     Recording run",
        )
