import asyncio
import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fake_herdr import Fail, FakeHerdr

import host
from agents import LIMIT, OPERATOR_PROMPT, STEER_SKILL, load
from herdr_mode import (
    NAMES,
    RETURNS,
    TOOLS,
    TYPES,
    WORKSPACE,
    Agents,
    Herdr,
    HerdrError,
    after_message,
    check,
    pane_sizes,
    read_pi_session,
    reset,
    screen_tail,
    socket_path,
)


class HerdrCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        # A short folder name keeps the socket path inside the macOS limit.
        temp = tempfile.TemporaryDirectory(dir=None if host.WINDOWS else "/tmp")
        self.addCleanup(temp.cleanup)
        self.fake = await FakeHerdr(temp.name).start()
        self.addAsyncCleanup(self.fake.stop)
        self.updates = []
        self.agents = Agents(
            Path(temp.name) / "agents",
            lambda *update: self.updates.append(update),
            Herdr(self.fake.path),
        )
        self.addAsyncCleanup(self.agents.close)

    async def announced(self, count=1):
        async with asyncio.timeout(5):
            while len(self.updates) < count:
                await asyncio.sleep(0.01)
        return self.updates[count - 1]

    async def status(self, name):
        listed = (await self.agents.list())["agents"]
        return next(a["status"] for a in listed if a["agent"] == name)


class AgentTests(HerdrCase):
    async def test_create_opens_a_pane_starts_pi_and_announces(self):
        made = await self.agents.create("Scout", "count files")
        self.assertEqual(
            (made["agent"], made["kind"], made["status"], made["workspace"]),
            ("scout", "pi", "working", WORKSPACE),
        )
        self.assertTrue(made["started_by_voice"])
        space = self.fake.sent("workspace.create")[0]
        self.assertEqual((space["label"], space["focus"]), (WORKSPACE, False))
        self.assertTrue(Path(space["cwd"]).is_dir())
        start = self.fake.sent("agent.start")[0]
        self.assertEqual((start["name"], start["kind"]), ("scout", "pi"))
        self.assertIn(str(OPERATOR_PROMPT), start["args"])
        self.assertEqual(str(STEER_SKILL) in start["args"], not host.WINDOWS)
        self.assertEqual(self.fake.sent("agent.prompt")[0]["text"], "count files")
        self.assertEqual(
            await self.announced(), ("scout", "finished", "Done: count files")
        )
        self.assertEqual(await self.status("scout"), "idle")

    async def shapes(self):
        """The distinct pane sizes in the voice workspace, as shares of a 16 by 9 window."""
        tree = next(iter(self.fake.trees.values()))
        return sorted({(width, height) for _, width, height in pane_sizes(tree)})

    async def test_panes_form_a_grid_and_stop_at_the_limit(self):
        shapes = []
        for index in range(LIMIT):
            await self.agents.create(f"a{index}", "slow task")
            shapes.append(await self.shapes())
        self.assertEqual(shapes[1], [(8, 9)])  # two side by side
        self.assertEqual(shapes[3], [(8, 4.5)])  # two rows of two
        self.assertEqual(shapes[7], [(4, 4.5)])  # two rows of four
        self.assertEqual(LIMIT, 8)
        self.assertFalse(any(s["focus"] for s in self.fake.sent("pane.split")))
        self.assertEqual(len(self.fake.sent("workspace.create")), 1)
        with self.assertRaises(RuntimeError) as refused:
            await self.agents.create("extra", "slow task")
        said = str(refused.exception)
        self.assertIn("Limit reached: all 8 voice-started agents are in use", said)
        self.assertIn("Busy: a0, a1, a2, a3, a4, a5, a6, a7.", said)
        self.assertIn("None is free. Delete agents with delete_agent first", said)
        self.assertEqual(len(self.fake.panes), LIMIT)  # nothing was opened

    async def test_at_the_limit_the_free_agents_are_named_for_reuse(self):
        for index in range(LIMIT):
            await self.agents.create(f"a{index}", "slow task")
        for name in ("a1", "a6"):
            pane = next(
                p for p, s in self.fake.panes.items() if s["agent"]["name"] == name
            )
            self.fake.change(pane, "idle")
        with self.assertRaises(RuntimeError) as refused:
            await self.agents.create("extra", "slow task")
        said = str(refused.exception)
        self.assertIn("Free for new work: a1, a6.", said)
        self.assertIn("Busy: a0, a2, a3, a4, a5, a7.", said)
        self.assertIn("Reuse a free agent with steer_agent, or delete agents", said)

    async def test_a_new_pane_fills_the_gap_a_deleted_one_left(self):
        for index in range(LIMIT):
            await self.agents.create(f"a{index}", "slow task")
        await self.agents.delete("a2")
        self.assertEqual(await self.shapes(), [(4, 4.5), (8, 4.5)])
        await self.agents.create("again", "slow task")
        self.assertEqual(await self.shapes(), [(4, 4.5)])

    async def test_layout_falls_back_when_herdr_gives_no_layout(self):
        await self.agents.create("a0", "slow task")

        async def missing(_):  # an older herdr without the call
            raise Fail("unknown_method", "unknown method layout.export")

        self.fake.on_layout_export = missing
        await self.agents.create("a1", "slow task")
        self.assertEqual(self.fake.sent("pane.split")[-1]["direction"], "right")

    async def test_reset_closes_the_voice_workspace_and_frees_the_names(self):
        herdr = Herdr(self.fake.path)
        self.assertIsNone(await reset(herdr))  # nothing open yet
        self.fake.add_foreign("claude", name="fixer", label="website")
        await self.agents.create("scout", "count files")
        await self.agents.create("path", "count files")
        await self.announced(2)  # both turns ended, so nothing is being watched
        self.assertEqual(sorted(await reset(herdr)), ["path", "scout"])
        self.assertEqual(list(self.fake.spaces.values()), ["website"])  # theirs stays
        again = await self.agents.create("scout", "count files")
        self.assertEqual(again["agent"], "scout")  # the name is free again

    async def test_list_shows_agents_the_person_started(self):
        self.fake.add_foreign("claude", label="website", status="working")
        self.fake.add_foreign("codex", name="fixer", label="api")
        await self.agents.create("scout", "slow task")
        listed = (await self.agents.list())["agents"]
        rows = {
            a["agent"]: (a["kind"], a["status"], a["workspace"], a["started_by_voice"])
            for a in listed
        }
        self.assertEqual(rows["fixer"], ("codex", "idle", "api", False))
        self.assertEqual(rows["scout"], ("pi", "working", WORKSPACE, True))
        unnamed = next(a for a in listed if a["kind"] == "claude")
        self.assertRegex(unnamed["agent"], r"^w\d+:p\d+$")
        self.assertEqual(unnamed["status"], "working")
        self.assertEqual(unnamed["title"], "claude - work")

    async def test_view_reads_the_screen_and_the_pi_session_file(self):
        await self.agents.create("scout", "count files")
        await self.announced()
        view = await self.agents.view("scout")
        self.assertEqual(view["last_message"], "Done: count files")
        self.assertEqual(view["recent_actions"], ["bash: ls"])
        self.assertEqual((view["cost_usd"], view["model"]), (0.01, "fake-model"))
        self.assertIn("Done: count files", view["screen"])
        self.assertNotIn("fake-model", view["screen"])  # the TUI footer is cut
        self.assertEqual(view["task"], "count files")

    async def test_view_of_a_working_agent_falls_back_to_the_visible_screen(self):
        await self.agents.create("scout", "slow task")
        view = await self.agents.view("scout")
        self.assertEqual(view["status"], "working")
        self.assertIn("slow task", view["screen"])
        sources = [read["source"] for read in self.fake.sent("agent.read")]
        self.assertEqual(sources, ["recent_unwrapped", "visible"])

    async def test_steer_joins_a_working_run(self):
        self.fake.turn_seconds = 2  # still working when the message arrives
        await self.agents.create("scout", "count files")
        sent = await self.agents.steer("scout", "also list folders")
        self.assertEqual(sent["delivery"], "queued for its current run")
        update = await self.announced()
        self.assertEqual(update[2], "Done: count files | steered: also list folders")
        await asyncio.sleep(0.3)
        self.assertEqual(len(self.updates), 1)

    async def test_steer_starts_a_new_run_for_an_idle_agent(self):
        await self.agents.create("scout", "count files")
        await self.announced()
        sent = await self.agents.steer("scout", "now count folders")
        self.assertEqual(sent["delivery"], "started a new run")
        self.assertEqual(
            await self.announced(2), ("scout", "finished", "Done: now count folders")
        )

    async def test_interrupt_presses_escape_and_announces_nothing(self):
        await self.agents.create("scout", "slow task")
        stopped = await self.agents.interrupt("scout")
        self.assertEqual((stopped["status"], stopped["interrupted"]), ("idle", True))
        self.assertEqual(self.fake.sent("pane.send_keys")[0]["keys"], ["esc"])
        await asyncio.sleep(0.3)
        self.assertEqual(self.updates, [])
        again = await self.agents.interrupt("scout")
        self.assertIn("herdr showed it as idle", again["note"])
        self.assertEqual(len(self.fake.sent("pane.send_keys")), 2)  # pressed anyway
        await self.agents.steer("scout", "quick task")
        self.assertEqual(
            await self.announced(), ("scout", "finished", "Done: quick task")
        )

    async def test_delete_closes_only_panes_started_by_voice(self):
        foreign = self.fake.add_foreign("codex", name="fixer", label="api")
        await self.agents.create("scout", "slow task")
        await self.agents.create("rover", "slow task")
        with self.assertRaisesRegex(RuntimeError, "not started by voice"):
            await self.agents.delete("fixer")
        self.assertIn(foreign, self.fake.panes)
        gone = await self.agents.delete("scout")
        self.assertEqual((gone["deleted"], gone["remaining"]), (True, ["rover"]))
        await self.agents.delete("rover")
        self.assertNotIn(WORKSPACE, self.fake.spaces.values())
        self.assertEqual(self.updates, [])
        with self.assertRaisesRegex(LookupError, "Current agents: fixer"):
            await self.agents.view("scout")
        # The next agent gets a fresh workspace.
        await self.agents.create("scout", "slow task")
        self.assertEqual(len(self.fake.sent("workspace.create")), 2)

    async def test_blocked_agent_asks_and_continues_after_keys(self):
        await self.agents.create("scout", "block on a question")
        name, outcome, detail = await self.announced()
        self.assertEqual((name, outcome), ("scout", "needs input"))
        self.assertIn("Allow this command?", detail)
        with self.assertRaisesRegex(RuntimeError, "send_keys"):
            await self.agents.steer("scout", "carry on")
        sent = await self.agents.send_keys("scout", ["y", "enter"])
        self.assertEqual(sent["sent"], ["y", "enter"])
        self.assertEqual((await self.announced(2))[:2], ("scout", "finished"))

    async def test_idle_between_two_steps_does_not_end_the_turn(self):
        self.agents.settle_seconds = 0.2
        pane = self.fake.add_foreign("claude", name="helper", label="project")
        await self.agents.steer("helper", "flap between steps")
        name, outcome, detail = await self.announced()
        self.assertEqual((name, outcome), ("helper", "finished"))
        self.assertEqual(
            detail, "Done: flap between steps"
        )  # the screen after the message
        await asyncio.sleep(0.3)
        self.assertEqual(len(self.updates), 1)
        self.assertIn(pane, self.fake.panes)

    async def test_send_keys_rejects_bad_input(self):
        await self.agents.create("scout", "slow task")
        with self.assertRaisesRegex(ValueError, "one to twenty"):
            await self.agents.send_keys("scout", [])
        with self.assertRaisesRegex(HerdrError, "unsupported key"):
            await self.agents.send_keys("scout", ["warp"])

    async def test_model_error_is_announced_as_failed(self):
        await self.agents.create("scout", "fail this one")
        self.assertEqual(
            await self.announced(), ("scout", "failed", "model overloaded")
        )

    async def test_pane_closed_by_hand_is_announced(self):
        made = await self.agents.create("scout", "slow task")
        pane = self.fake.resolve(made["agent"])
        await self.fake.on_pane_close({"pane_id": pane})
        self.assertEqual(
            await self.announced(), ("scout", "failed", "Its pane was closed.")
        )

    async def test_start_waits_for_a_new_pane_shell(self):
        self.fake.busy_starts = 2
        made = await self.agents.create("scout", "count files")
        self.assertEqual(made["status"], "working")
        self.assertEqual(len(self.fake.sent("agent.start")), 3)

    async def test_own_pi_command_is_typed_into_the_pane_then_named(self):
        with patch("herdr_mode.PI_COMMAND", "ipi"):
            made = await self.agents.create("Scout", "count files")
        self.assertEqual((made["agent"], made["kind"]), ("scout", "pi"))
        self.assertEqual(self.fake.sent("agent.start"), [])  # herdr did not start it
        typed = self.fake.sent("pane.send_input")[0]
        self.assertTrue(
            typed["text"].startswith("ipi --name scout --append-system-prompt ")
        )
        self.assertIn(str(OPERATOR_PROMPT), typed["text"])
        self.assertNotIn("--thinking", typed["text"])  # the person's own setting stands
        self.assertEqual(typed["keys"], ["enter"])
        self.assertEqual(self.fake.sent("agent.rename")[0]["name"], "scout")
        self.assertEqual(self.fake.sent("agent.prompt")[0]["text"], "count files")
        self.assertEqual(
            await self.announced(), ("scout", "finished", "Done: count files")
        )

    async def test_own_pi_command_that_does_not_start_shows_the_screen(self):
        self.agents.start_seconds = 0.6
        with (
            patch("herdr_mode.PI_COMMAND", "nope"),
            self.assertRaisesRegex(
                RuntimeError, "nope did not start pi in 0.6 seconds"
            ),
        ):
            await self.agents.create("scout", "count files")
        self.assertEqual(self.fake.panes, {})

    async def test_pi_that_never_starts_fails_and_closes_its_pane(self):
        self.agents.start_seconds = 0.2
        with self.assertRaisesRegex(RuntimeError, "pi did not start"):
            await self.agents.create("broken", "task")
        self.assertEqual(self.fake.panes, {})
        self.assertEqual(self.updates, [])

    async def test_names_are_unique_and_matched_loosely(self):
        self.fake.add_foreign("codex", name="fixer", label="api")
        self.fake.add_foreign("claude", label="website")
        first = await self.agents.create("Bench Runner", "slow task")
        second = await self.agents.create("bench runner", "slow task")
        third = await self.agents.create("fixer", "slow task")
        self.assertEqual(
            (first["agent"], second["agent"], third["agent"]),
            ("bench-runner", "bench-runner-2", "fixer-2"),
        )
        agents, _ = await self.agents.fleet()
        pick = self.agents.pick
        self.assertEqual(pick("Bench-Runner-2", agents)["name"], "bench-runner-2")
        self.assertEqual(pick("claude", agents)["agent"], "claude")  # only one
        unnamed = pick("claude", agents)["pane_id"]
        self.assertEqual(pick(unnamed.upper(), agents)["pane_id"], unnamed)
        with self.assertRaisesRegex(LookupError, "Current agents: "):
            pick("ghost", agents)
        with self.assertRaisesRegex(LookupError, "No agent named"):
            pick("bench", agents)  # two agents match

    async def test_steer_types_into_agents_herdr_cannot_prompt(self):
        pane = self.fake.add_foreign("mystery", label="lab", status="idle")
        sent = await self.agents.steer(pane, "hello there")
        self.assertEqual(sent["agent"], pane)
        typed = self.fake.sent("pane.send_input")[0]
        self.assertEqual((typed["text"], typed["keys"]), ("hello there", ["enter"]))

    async def test_missing_directory_and_bad_kind_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Directory not found"):
            await self.agents.create("scout", "task", "pi", "/no/such/folder")
        with self.assertRaisesRegex(ValueError, "Unknown kind"):
            await self.agents.create("scout", "task", "claude")
        with self.assertRaisesRegex(ValueError, "empty"):
            await self.agents.create("scout", "  ")
        self.assertEqual(self.fake.panes, {})

    async def test_close_keeps_panes_and_says_what_is_left(self):
        await self.agents.create("one", "slow task")
        await self.agents.create("two", "slow task")
        note = await self.agents.close()
        self.assertEqual(note, f"Still open in herdr workspace {WORKSPACE}: one, two.")
        self.assertEqual(len(self.fake.panes), 2)
        self.assertEqual(self.agents.runs, {})
        await asyncio.sleep(0.3)
        self.assertEqual(self.updates, [])

    async def test_call_dispatches_every_tool(self):
        call = self.agents.call
        made = await call(
            "create_agent",
            {"name": "scout", "kind": "pi", "task": "slow task", "directory": None},
        )
        self.assertEqual(made["status"], "working")
        self.assertEqual(len((await call("list_agents", {}))["agents"]), 1)
        self.assertEqual((await call("view_agent", {"agent": "scout"}))["kind"], "pi")
        steer = await call("steer_agent", {"agent": "scout", "message": "hi"})
        self.assertEqual(steer["delivery"], "queued for its current run")
        keys = await call("send_keys", {"agent": "scout", "keys": ["tab"]})
        self.assertEqual(keys["sent"], ["tab"])
        stop = await call("interrupt_agent", {"agent": "scout"})
        self.assertTrue(stop["interrupted"])
        self.assertTrue((await call("delete_agent", {"agent": "scout"}))["deleted"])
        with self.assertRaises(KeyError):
            await call("launch_rocket", {"agent": "scout"})

    def declared(self, tool):
        """Every field name the declared return type of a tool allows."""
        text = RETURNS[tool]
        for _ in range(2):  # AgentView refers to Agent
            for name, body in TYPES.items():
                text = re.sub(rf"\b{name}\b", body, text)
        return set(re.findall(r"(\w+)\??:", text))

    async def test_results_fit_the_declared_return_types(self):
        self.assertEqual(set(RETURNS), NAMES)
        call = self.agents.call
        made = await call(
            "create_agent",
            {"name": "scout", "kind": "pi", "task": "count files", "directory": None},
        )
        await self.announced()
        results = {
            "create_agent": made,
            "list_agents": await call("list_agents", {}),
            "view_agent": await call("view_agent", {"agent": "scout"}),
            "steer_agent": await call(
                "steer_agent", {"agent": "scout", "message": "slow task"}
            ),
            "send_keys": await call("send_keys", {"agent": "scout", "keys": ["tab"]}),
            "interrupt_agent": await call("interrupt_agent", {"agent": "scout"}),
        }
        term = await call(
            "create_agent",
            {
                "name": "tests",
                "kind": "terminal",
                "task": "slow server",
                "directory": None,
            },
        )
        results["terminal view"] = await call("view_agent", {"agent": "tests"})
        results["delete_agent"] = await call("delete_agent", {"agent": "scout"})
        self.assertLessEqual(set(term), self.declared("create_agent"))
        for tool, result in results.items():
            name = "view_agent" if tool == "terminal view" else tool
            extra = set(result) - self.declared(name)
            self.assertEqual(
                extra, set(), f"{tool} returned fields its type does not declare"
            )
        for agent in results["list_agents"]["agents"]:
            self.assertLessEqual(set(agent), self.declared("create_agent"))


class TerminalTests(HerdrCase):
    reports = True

    def setUp(self):
        self.enterContext(patch("herdr_mode.REPORTS", self.reports))

    async def test_terminal_runs_a_command_and_announces_the_output(self):
        made = await self.agents.create("tests", "just check", "terminal")
        self.assertEqual((made["kind"], made["status"]), ("terminal", "working"))
        if self.reports:
            report = self.fake.sent("pane.report_agent")[0]
            self.assertEqual((report["agent"], report["state"]), ("terminal", "idle"))
        else:
            self.assertEqual(self.fake.sent("pane.report_agent"), [])
            self.assertEqual(self.fake.sent("pane.rename")[0]["label"], "tests")
        typed = self.fake.sent("pane.send_input")[0]
        self.assertEqual((typed["text"], typed["keys"]), ("just check", ["enter"]))
        self.assertEqual(self.fake.sent("agent.start"), [])
        name, outcome, detail = await self.announced()
        self.assertEqual((name, outcome), ("tests", "finished"))
        self.assertIn("out: just check", detail)
        self.assertEqual(await self.status("tests"), "idle")

    async def test_terminal_view_interrupt_and_second_command(self):
        await self.agents.create("server", "slow server", "terminal")
        view = await self.agents.view("server")
        self.assertEqual((view["status"], view["running"]), ("working", "slow server"))
        stopped = await self.agents.interrupt("server")
        self.assertEqual(self.fake.sent("pane.send_keys")[0]["keys"], ["ctrl+c"])
        self.assertEqual(stopped["status"], "idle")
        self.assertIsNone((await self.agents.view("server"))["running"])
        self.assertEqual(self.updates, [])
        sent = await self.agents.steer("server", "echo again")
        self.assertEqual(sent["delivery"], "command started")
        self.assertIn("out: echo again", (await self.announced())[2])
        gone = await self.agents.delete("server")
        self.assertTrue(gone["deleted"])


class LabelledTerminalTests(TerminalTests):
    """Windows, where herdr keeps no agent for a plain shell."""

    reports = False

    async def test_a_command_the_shell_runs_itself_is_busy_until_the_prompt(self):
        await self.agents.create("nap", "slow nap", "terminal")
        pane = next(iter(self.fake.panes.values()))
        pane["busy"] = None  # no process of its own
        self.assertEqual(await self.status("nap"), "working")
        pane["text"] += "PS C:\\work> "
        self.assertEqual(await self.status("nap"), "idle")
        self.assertEqual((await self.announced())[:2], ("nap", "finished"))

    async def test_names_outlive_the_session_and_reset_frees_them(self):
        await self.agents.create("tests", "just check", "terminal")
        later = Agents(self.fake.folder / "later", None, Herdr(self.fake.path))
        made = await later.create("tests", "again", "terminal")
        await later.close()
        self.assertEqual(made["agent"], "tests-2")
        self.assertEqual(await reset(Herdr(self.fake.path)), ["tests", "tests-2"])

    async def test_a_terminal_closed_by_hand_is_announced(self):
        await self.agents.create("server", "slow server", "terminal")
        pane = next(iter(self.fake.panes))
        await self.fake.on_pane_close({"pane_id": pane})
        self.assertEqual(
            await self.announced(), ("server", "failed", "Its pane was closed.")
        )


class SetupTests(HerdrCase):
    async def test_check_passes_and_names_the_workspace(self):
        line = await check(Herdr(self.fake.path))
        self.assertIn("herdr mode", line)
        self.assertIn(WORKSPACE, line)

    async def test_check_warns_about_an_outdated_integration(self):
        self.fake.claude_integration = "outdated"
        line = await check(Herdr(self.fake.path))
        self.assertIn("herdr integration install claude", line)
        self.assertNotIn("install pi", line)

    async def test_check_names_an_own_pi_command(self):
        with patch("herdr_mode.PI_COMMAND", "ipi"):
            self.assertIn("your own command: ipi", await check(Herdr(self.fake.path)))
        self.assertNotIn("own command", await check(Herdr(self.fake.path)))

    async def test_check_needs_the_pi_integration(self):
        self.fake.pi_integration = "not_installed"
        with self.assertRaisesRegex(RuntimeError, "herdr integration install pi"):
            await check(Herdr(self.fake.path))

    async def test_herdr_not_running_is_a_clear_error(self):
        with self.assertRaisesRegex(HerdrError, "herdr is not running") as caught:
            await check(Herdr("/tmp/no-such-herdr.sock"))
        self.assertEqual(caught.exception.code, "not_running")

    async def test_slow_reply_is_a_timeout_error(self):
        self.fake.add_foreign("claude", name="busy", status="working")
        wait = {"target": "busy", "until": ["idle"], "timeout_ms": 5000}
        with self.assertRaises(HerdrError) as caught:
            await Herdr(self.fake.path).call("agent.wait", wait, timeout=0.1)
        self.assertEqual(caught.exception.code, "timeout")


class DefinitionTests(unittest.TestCase):
    def test_tool_schemas_are_strict(self):
        self.assertEqual(
            NAMES,
            {
                "create_agent",
                "list_agents",
                "view_agent",
                "steer_agent",
                "interrupt_agent",
                "send_keys",
                "delete_agent",
            },
        )
        for spec in TOOLS:
            params = spec["parameters"]
            self.assertTrue(spec["strict"])
            self.assertFalse(params["additionalProperties"])
            self.assertEqual(params["required"], list(params["properties"]))
        create = TOOLS[0]["parameters"]["properties"]
        self.assertEqual(create["kind"]["enum"], ["pi", "terminal"])

    def test_modes_load_by_either_name(self):
        self.assertIs(load("herdr").Agents, Agents)
        self.assertIs(load("herdr_mode").Agents, Agents)
        self.assertEqual(load("pi_mode").__name__, "pi_mode")
        with self.assertRaisesRegex(ValueError, "Use herdr or pi"):
            load("tmux")

    def test_socket_follows_the_herdr_environment(self):
        home = host.herdr_home()
        keep = {k: v for k, v in os.environ.items() if not k.startswith("HERDR_")}
        with patch.dict(os.environ, keep, clear=True):
            self.assertEqual(socket_path(), home / "herdr.sock")
        with patch.dict(os.environ, keep | {"HERDR_SESSION": "demo"}, clear=True):
            self.assertEqual(socket_path(), home / "sessions/demo/herdr.sock")
        with patch.dict(
            os.environ, keep | {"HERDR_SOCKET_PATH": "/tmp/x.sock"}, clear=True
        ):
            self.assertEqual(socket_path(), Path("/tmp/x.sock"))

    def test_screen_tail_drops_rules_blank_lines_and_the_footer(self):
        rule = "─" * 30
        text = f" $ ls\n\n a.txt\n{rule}\n\n{rule}\n/work • scout\n$0.02 model"
        self.assertEqual(screen_tail(text), "$ ls\n a.txt")
        self.assertEqual(
            screen_tail(rule + "\nabove\n" + "\nline" * 9), "above" + "\nline" * 9
        )
        self.assertEqual(screen_tail(""), "")

    def test_after_message_keeps_what_follows_the_sent_text(self):
        screen = "banner v2\n❯ count the\n  files please\n⏺ There are 3 files.\n❯"
        self.assertEqual(
            after_message(screen, "count the files please"), "⏺ There are 3 files. ❯"
        )
        self.assertEqual(
            after_message(screen, "something else"), " ".join(screen.split())
        )
        self.assertEqual(after_message("only this", ""), "only this")
        shown = "❯ Run the command echo hi and report\n⏺ It printed hi."
        self.assertEqual(
            after_message(shown, "Run the command `echo hi` and report"),
            "⏺ It printed hi.",
        )

    def test_pi_session_reader_skips_bad_lines(self):
        with tempfile.TemporaryDirectory() as folder:
            session = Path(folder) / "session.jsonl"
            session.write_text('not json\n{"type": "session"}\n', encoding="utf-8")
            info = read_pi_session(session)
        self.assertEqual((info["last_message"], info["tool_calls"]), (None, 0))
        self.assertEqual((info["cost_usd"], info["error"]), (0.0, None))
