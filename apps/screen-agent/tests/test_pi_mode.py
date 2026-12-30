import asyncio
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import host
from agents import LIMIT, OPERATOR_PROMPT, SKILL
from pi_mode import NAMES, RETURNS, TOOLS, TYPES, Agents, check, pi_command

FAKE = [sys.executable, str(Path(__file__).with_name("fake_pi.py"))]


class AgentTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.updates = []
        self.agents = Agents(
            Path(temp.name),
            lambda *update: self.updates.append(update),
            lambda *_: FAKE,
        )
        self.addAsyncCleanup(self.agents.close)

    async def settle(self, name, status="idle"):
        agent = self.agents.find(name)
        async with asyncio.timeout(5):
            while agent.status != status:
                await asyncio.sleep(0.01)
        return agent

    async def test_create_runs_to_completion_and_announces(self):
        made = await self.agents.create("Scout", "count files")
        self.assertEqual((made["agent"], made["status"]), ("scout", "working"))
        agent = await self.settle("scout")
        self.assertEqual(agent.text, "Done: count files")
        self.assertEqual(self.updates, [("scout", "finished", "Done: count files")])
        self.assertTrue((agent.cwd).is_dir())
        log = [
            json.loads(line)
            for line in agent.log.read_text(encoding="utf-8").splitlines()
        ]
        self.assertIn("tool", [entry["type"] for entry in log])

    async def test_list_and_view_report_the_session(self):
        await self.agents.create("scout", "count files")
        await self.settle("scout")
        listed = self.agents.list()["agents"]
        self.assertEqual(
            [(a["agent"], a["status"]) for a in listed], [("scout", "idle")]
        )
        view = await self.agents.view("scout")
        self.assertEqual(view["last_message"], "Done: count files")
        self.assertEqual(view["recent_actions"], ["bash: echo count files"])
        self.assertEqual((view["cost_usd"], view["model"]), (0.0123, "fake-model"))
        self.assertEqual(view["tool_calls"], 1)

    async def test_steer_queues_for_a_working_agent(self):
        await self.agents.create("scout", "count files")
        sent = await self.agents.steer("scout", "also list folders")
        self.assertEqual(sent["delivery"], "queued before the next step")
        agent = await self.settle("scout")
        self.assertEqual(agent.text, "Done: count files | steered: also list folders")

    async def test_steer_starts_a_new_run_for_an_idle_agent(self):
        await self.agents.create("scout", "count files")
        await self.settle("scout")
        sent = await self.agents.steer("scout", "now count folders")
        self.assertEqual(
            (sent["delivery"], sent["status"]), ("started a new run", "working")
        )
        agent = await self.settle("scout")
        self.assertEqual(agent.text, "Done: now count folders")
        self.assertEqual(len(self.updates), 2)

    async def test_interrupt_stops_work_and_keeps_the_agent(self):
        await self.agents.create("scout", "slow task")
        await self.agents.steer("scout", "queued note")
        stopped = await self.agents.interrupt("scout")
        self.assertEqual(stopped["status"], "interrupted")
        self.assertEqual(stopped["dropped_queued_messages"], 1)
        self.assertEqual(self.updates, [])
        await self.agents.steer("scout", "quick task")
        agent = await self.settle("scout")
        self.assertEqual(agent.text, "Done: quick task")
        again = await self.agents.interrupt("scout")
        self.assertIn("not working", again["note"])

    async def test_delete_stops_the_process(self):
        await self.agents.create("scout", "slow task")
        proc = self.agents.find("scout").proc
        gone = await self.agents.delete("scout")
        self.assertEqual((gone["deleted"], gone["remaining"]), (True, []))
        self.assertIsNotNone(proc.returncode)
        self.assertEqual(self.updates, [])
        with self.assertRaisesRegex(LookupError, "Current agents: none"):
            self.agents.find("scout")

    async def test_names_are_unique_and_matched_loosely(self):
        first = await self.agents.create("Bench Runner", "slow task")
        second = await self.agents.create("bench runner", "slow task")
        self.assertEqual(
            (first["agent"], second["agent"]), ("bench-runner", "bench-runner-2")
        )
        self.assertEqual(self.agents.find("Bench-Runner-2").name, "bench-runner-2")
        await self.agents.delete("bench-runner-2")
        self.assertEqual(self.agents.find("bench").name, "bench-runner")

    async def test_limit_on_live_agents(self):
        for index in range(LIMIT):
            await self.agents.create(f"a{index}", "slow task")
        with self.assertRaisesRegex(RuntimeError, "Limit"):
            await self.agents.create("extra", "slow task")

    async def test_startup_crash_fails_create_without_an_announcement(self):
        with self.assertRaisesRegex(RuntimeError, "exited|not running|stopped"):
            await self.agents.create("scout", "crash now")
        self.assertEqual(self.agents.list()["agents"], [])
        self.assertEqual(self.updates, [])

    async def test_dialog_is_declined_instead_of_hanging(self):
        await self.agents.create("scout", "dialog task")
        agent = await self.settle("scout")
        self.assertIn("dialog cancelled", agent.text)
        self.assertIn("declined dialog: Allow?", agent.activity)

    async def test_missing_directory_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Directory not found"):
            await self.agents.create("scout", "task", "/no/such/folder")

    async def test_close_stops_every_agent(self):
        await self.agents.create("one", "slow task")
        await self.agents.create("two", "slow task")
        procs = [agent.proc for agent in self.agents.agents.values()]
        await self.agents.close()
        self.assertTrue(all(proc.returncode is not None for proc in procs))
        self.assertEqual(self.agents.agents, {})

    async def test_call_dispatches_every_tool(self):
        made = await self.agents.call(
            "create_agent", {"name": "scout", "task": "slow task", "directory": None}
        )
        self.assertEqual(made["status"], "working")
        self.assertEqual(len((await self.agents.call("list_agents", {}))["agents"]), 1)
        self.assertEqual(
            (await self.agents.call("view_agent", {"agent": "scout"}))["agent"], "scout"
        )
        steer = await self.agents.call(
            "steer_agent", {"agent": "scout", "message": "hi"}
        )
        self.assertEqual(steer["delivery"], "queued before the next step")
        stop = await self.agents.call("interrupt_agent", {"agent": "scout"})
        self.assertEqual(stop["status"], "interrupted")
        self.assertTrue(
            (await self.agents.call("delete_agent", {"agent": "scout"}))["deleted"]
        )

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
        results = {
            "create_agent": await call(
                "create_agent",
                {"name": "scout", "task": "slow task", "directory": None},
            ),
            "list_agents": await call("list_agents", {}),
            "view_agent": await call("view_agent", {"agent": "scout"}),
            "steer_agent": await call(
                "steer_agent", {"agent": "scout", "message": "hi"}
            ),
            "interrupt_agent": await call("interrupt_agent", {"agent": "scout"}),
            "delete_agent": await call("delete_agent", {"agent": "scout"}),
        }
        for tool, result in results.items():
            extra = set(result) - self.declared(tool)
            self.assertEqual(
                extra, set(), f"{tool} returned fields its type does not declare"
            )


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
                "delete_agent",
            },
        )
        for tool in TOOLS:
            params = tool["parameters"]
            self.assertTrue(tool["strict"])
            self.assertFalse(params["additionalProperties"])
            self.assertEqual(params["required"], list(params["properties"]))

    def test_check_finds_pi_on_the_path(self):
        with patch("pi_mode.shutil.which", return_value="/usr/bin/pi"):
            self.assertIn("pi mode", asyncio.run(check()))
        missing = patch("pi_mode.shutil.which", return_value=None)
        with missing, self.assertRaisesRegex(RuntimeError, "needs the pi coding"):
            asyncio.run(check())

    def test_pi_command_uses_rpc_mode_and_the_operator_prompt(self):
        command = pi_command("scout", Path("/tmp/sessions"))
        self.assertEqual(Path(command[0]).stem, "pi")
        self.assertEqual(command[1:3], ["--mode", "rpc"])
        self.assertIn(str(OPERATOR_PROMPT), command)
        self.assertTrue(OPERATOR_PROMPT.is_file())
        self.assertIn(str(SKILL), command)
        self.assertEqual(SKILL.name, "browser" if host.WINDOWS else "steer")
        self.assertTrue((SKILL / "SKILL.md").is_file())
        self.assertEqual(
            OPERATOR_PROMPT.parts[-3:-1], ("prompt_engineering", "pi-operator")
        )
