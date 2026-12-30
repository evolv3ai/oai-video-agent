import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from PIL import Image

from agent import exercise, select_window
from problem import Problem
from review import review


def image(color):
    data = io.BytesIO()
    Image.new("RGB", (10, 10), color).save(data, "JPEG")
    return data.getvalue()


class ProblemTests(unittest.TestCase):
    def test_operations(self):
        for expression, answer in [
            ("19+81", 100),
            ("80-38", 42),
            ("12*12", 144),
            ("0*8", 0),
        ]:
            with self.subTest(expression=expression):
                self.assertEqual(Problem.parse(expression).answer, answer)

    def test_reject_unsafe_input(self):
        for bad in [
            "9/3",
            "4+3+2",
            "-1+2",
            "09+2",
            "1+3;exit",
            "1+3\n",
            " 1+2",
            "3-9",
            "99*99",
            "100+2",
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                Problem.parse(bad)

    def test_words_and_hundreds(self):
        for phrase in [
            "144",
            "One hundred forty-four.",
            "The answer is one hundred and forty four!",
        ]:
            self.assertTrue(Problem.parse("12*12").correct(phrase))

    def test_false_matches(self):
        for bad in [
            "one hundred forty four",
            "Maybe 44",
            "negative forty-four",
            "0.44",
            "−44",
            "forty-four?",
            "44. Wait, 46.",
        ]:
            self.assertFalse(Problem.parse("40+4").correct(bad))

    @patch("agent.host.select_window", return_value="930")
    def test_window_selection(self, helper):
        self.assertIsNone(select_window("display"))
        helper.assert_not_called()
        self.assertEqual(select_window("930"), "930")
        helper.assert_called_once_with("930")

    def test_bad_window_never_becomes_display(self):
        for bad in [
            "0",
            "all",
            "1; ls",
            "",
            "-3",
            "display0",
            "display 2",
            "display99",
        ]:
            with self.assertRaises(ValueError):
                select_window(bad)

    def test_review_overlapping_speakers(self):
        lines = review(
            [
                dict(t=1, event="session.output_transcript.delta", delta="Nin"),
                dict(t=1.1, event="session.input_transcript.delta", delta="Wait"),
                dict(t=1.2, event="session.output_transcript.delta", delta="ety-five."),
                dict(t=3, event="sending_enter"),
                dict(t=8, event="session.closed", usage={"active_seconds": 15}),
            ]
        )
        self.assertIn("Ninety-five.", lines)
        self.assertIn("Wait", lines)
        self.assertIn("15 active seconds", lines)
        self.assertLess(lines.index("Ninety-five."), lines.index("sending enter"))


class CalculatorFlow(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.session = Mock(folder=Path(temp.name))
        self.session.ask = AsyncMock(side_effect=["Calculator", "Forty-two.", "42"])
        self.press = AsyncMock()
        self.before = image("white")
        self.after = image("blue")
        self.grab = Mock(side_effect=[self.before, self.before, self.after])

    async def run_problem(self):
        await exercise(self.session, Problem.parse("60-18"), self.press, self.grab)

    async def test_enter_after_prediction_and_evidence(self):
        await self.run_problem()
        self.assertEqual(
            [a.args[0] for a in self.press.await_args_list], [*"60-18", "enter"]
        )
        self.assertEqual((self.session.folder / "before.jpg").read_bytes(), self.before)
        self.assertEqual((self.session.folder / "after.jpg").read_bytes(), self.after)
        self.session.log.assert_called_with("verified")

    async def test_no_keys_if_wrong_app(self):
        self.session.ask.side_effect = ["Terminal"]
        with self.assertRaisesRegex(RuntimeError, "App not identified"):
            await self.run_problem()
        self.press.assert_not_awaited()

    async def test_bad_answer_blocks_enter(self):
        self.session.ask.side_effect = ["Calculator", "It is 43."]
        with self.assertRaisesRegex(RuntimeError, "Enter withheld"):
            await self.run_problem()
        self.assertNotIn("enter", [a.args[0] for a in self.press.await_args_list])

    async def test_changed_window_blocks_enter(self):
        self.grab.side_effect = [self.before, self.after]
        with self.assertRaisesRegex(RuntimeError, "changed"):
            await self.run_problem()
        self.assertNotIn("enter", [a.args[0] for a in self.press.await_args_list])

    async def test_timeout_blocks_enter(self):
        self.session.ask.side_effect = ["Calculator", TimeoutError()]
        with self.assertRaises(TimeoutError):
            await self.run_problem()
        self.assertNotIn("enter", [a.args[0] for a in self.press.await_args_list])

    async def test_missing_result_blocks_success(self):
        self.grab.side_effect = [self.before] * 3
        with self.assertRaisesRegex(RuntimeError, "not confirmed"):
            await self.run_problem()
        self.assertEqual(self.session.ask.await_count, 2)

    async def test_wrong_confirmation_blocks_success(self):
        self.session.ask.side_effect = ["Calculator", "42", "43"]
        with self.assertRaisesRegex(RuntimeError, "not confirmed"):
            await self.run_problem()
