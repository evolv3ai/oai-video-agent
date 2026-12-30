"""pi mode: run pi coding agents as RPC subprocesses owned by this app.

Each agent is one long-lived `pi --mode rpc` process. Commands go in as JSON
lines on stdin. Responses and session events come back as JSON lines on stdout.
The agents have no terminal and stop when the live session ends.
"""

import asyncio
import json
import os
import shutil
import time
from collections import deque
from pathlib import Path

import host
from agents import (
    LIMIT,
    OPERATOR_PROMPT,
    SKILLS,
    clip,
    limit_reached,
    slug,
    tool,
)

DIALOGS = {"select", "confirm", "input", "editor"}


async def check():
    """Fail before the paid session starts if pi is missing."""
    if not shutil.which("pi"):
        raise RuntimeError("pi mode needs the pi coding agent on PATH.")
    return "Agents: pi mode. Each agent is a private pi process."


def pi_command(name, sessions):
    """Command line for one agent. The model defaults to pi's own setting."""
    command = [
        host.program("pi"),
        "--mode",
        "rpc",
        "--name",
        name,
        "--session-dir",
        str(sessions),
        "--no-extensions",
        "--thinking",
        os.environ.get("PI_AGENT_THINKING", "low"),
        "--append-system-prompt",
        str(OPERATOR_PROMPT),
        *SKILLS,
    ]
    if model := os.environ.get("PI_AGENT_MODEL"):
        command += ["--model", model]
    return command


_AGENT = {"type": "string", "description": "The agent's name as the tools return it."}

TOOLS = [
    tool(
        "create_agent",
        f"Start a pi agent that can {host.WORK}. It runs in the background. "
        "Returns right away.",
        {
            "name": {
                "type": "string",
                "description": "Short name of one word that is easy to say.",
            },
            "task": {
                "type": "string",
                "description": "The full request with every detail the person gave.",
            },
            "directory": {
                "type": ["string", "null"],
                "description": "Absolute project folder to work in, or null for a scratch folder.",
            },
        },
    ),
    tool("list_agents", "List every agent with its status and current task.", {}),
    tool(
        "view_agent",
        "View one agent's session: status, recent actions, last message and cost.",
        {"agent": _AGENT},
    ),
    tool(
        "steer_agent",
        "Send an agent a new instruction. A working agent gets it before its next "
        "step. An idle agent starts a new run with it.",
        {
            "agent": _AGENT,
            "message": {"type": "string", "description": "The instruction to send."},
        },
    ),
    tool(
        "interrupt_agent",
        "Stop an agent's current work now. The agent stays alive and can be steered.",
        {"agent": _AGENT},
    ),
    tool(
        "delete_agent",
        "Stop an agent and remove it. Its work so far is kept on disk.",
        {"agent": _AGENT},
    ),
]
NAMES = {tool["name"] for tool in TOOLS}

# What each tool returns, as TypeScript, for the dashboard and the README. A failed call returns
# { error: string } instead. tests/test_pi_mode.py checks real results against these.
TYPES = {
    "Agent": (
        '{ agent: string; status: "starting" | "working" | "idle" | "interrupted" | "failed"; '
        "task: string; seconds: number; tool_calls: number; last_action: string | null }"
    ),
    "AgentView": (
        "Agent & { directory: string; recent_actions: string[]; last_message: string | null; "
        "error: string | null; cost_usd?: number; context_percent?: number | null; "
        "queued_messages?: number; model?: string | null }"
    ),
}
RETURNS = {
    "create_agent": "Agent",
    "list_agents": "{ agents: Agent[] }",
    "view_agent": "AgentView",
    "steer_agent": "{ agent: string; delivery: string; status: string }",
    "interrupt_agent": "Agent & { dropped_queued_messages?: number; note?: string }",
    "delete_agent": "{ agent: string; deleted: true; remaining: string[] }",
}


class Agent:
    def __init__(self, name, task, cwd, log):
        self.name, self.task, self.cwd, self.log = name, task, cwd, log
        self.status = "starting"
        self.started = self.run_started = time.monotonic()
        self.finished = None
        self.activity = deque(maxlen=12)
        self.stderr = deque(maxlen=20)
        self.text = ""
        self.error = ""
        self.tools = 0
        self.runs = 0
        self.proc = None
        self.tasks = []
        self.pending = {}
        self.counter = 0


class Agents:
    def __init__(self, folder, notify=None, command=pi_command):
        # Absolute, because each pi process runs in its own working folder.
        self.folder = Path(folder).resolve()
        self.notify = notify or (lambda name, outcome, detail: None)
        self.command = command
        self.agents = {}

    # ---- lookup and summaries ----

    def find(self, name):
        key = slug(name)
        if key in self.agents:
            return self.agents[key]
        close = [a for k, a in self.agents.items() if key and (key in k or k in key)]
        if len(close) == 1:
            return close[0]
        names = ", ".join(self.agents) or "none"
        raise LookupError(f"No agent named {name!r}. Current agents: {names}.")

    def summary(self, agent):
        end = agent.finished or time.monotonic()
        return {
            "agent": agent.name,
            "status": agent.status,
            "task": clip(agent.task, 160),
            "seconds": round(end - agent.run_started),
            "tool_calls": agent.tools,
            "last_action": agent.activity[-1] if agent.activity else None,
        }

    def list(self):
        return {"agents": [self.summary(agent) for agent in self.agents.values()]}

    # ---- tools ----

    async def create(self, name, task, directory=None):
        if len(self.agents) >= LIMIT:
            raise RuntimeError(
                limit_reached([(a.name, a.status) for a in self.agents.values()])
            )
        base = key = slug(name) or "agent"
        count = 2
        while key in self.agents:
            key, count = f"{base}-{count}", count + 1
        home = self.folder / key
        if directory:
            cwd = Path(directory).expanduser()
            if not cwd.is_dir():
                raise ValueError(f"Directory not found: {directory}")
        else:
            cwd = home / "work"
        cwd.mkdir(parents=True, exist_ok=True)
        home.mkdir(parents=True, exist_ok=True)
        agent = Agent(key, task, cwd, home / "events.jsonl")
        agent.proc = await asyncio.create_subprocess_exec(
            *self.command(key, self.folder / "sessions"),
            cwd=cwd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            **host.APART,
        )
        self.agents[key] = agent
        agent.tasks = [
            asyncio.create_task(self.read(agent)),
            asyncio.create_task(self.read_stderr(agent)),
        ]
        try:
            await self.send(agent, {"type": "prompt", "message": task})
        except Exception:
            await self.stop(agent)
            del self.agents[key]
            raise
        agent.status = "working"
        return self.summary(agent)

    async def view(self, name):
        agent = self.find(name)
        info = self.summary(agent) | {
            "directory": str(agent.cwd),
            "recent_actions": list(agent.activity)[-6:],
            "last_message": clip(agent.text, 700) or None,
            "error": agent.error or None,
        }
        if agent.proc.returncode is None:
            try:
                stats = await self.send(agent, {"type": "get_session_stats"}, 5)
                state = await self.send(agent, {"type": "get_state"}, 5)
            except (RuntimeError, TimeoutError):
                return info
            info["cost_usd"] = round(stats.get("cost") or 0, 4)
            info["context_percent"] = (stats.get("contextUsage") or {}).get("percent")
            info["queued_messages"] = state.get("pendingMessageCount", 0)
            info["model"] = (state.get("model") or {}).get("id")
        return info

    async def steer(self, name, message):
        agent = self.find(name)
        # With streamingBehavior set, pi queues the message for a working agent
        # and starts a new run for an idle one.
        data = await self.send(
            agent, {"type": "prompt", "message": message, "streamingBehavior": "steer"}
        )
        started = data.get("disposition") == "started"
        if started:
            agent.status, agent.finished = "working", None
            agent.run_started = time.monotonic()
        delivery = "started a new run" if started else "queued before the next step"
        return {"agent": agent.name, "delivery": delivery, "status": agent.status}

    async def interrupt(self, name):
        agent = self.find(name)
        if agent.status != "working":
            return self.summary(agent) | {"note": "The agent was not working."}
        cleared = await self.send(agent, {"type": "clear_queue"}, 10)
        await self.send(agent, {"type": "abort"}, 30)
        agent.status = "interrupted"
        agent.finished = agent.finished or time.monotonic()
        dropped = len(cleared.get("steering", [])) + len(cleared.get("followUp", []))
        return self.summary(agent) | {"dropped_queued_messages": dropped}

    async def delete(self, name):
        agent = self.find(name)
        await self.stop(agent)
        del self.agents[agent.name]
        return {"agent": agent.name, "deleted": True, "remaining": list(self.agents)}

    async def call(self, name, args):
        if name == "create_agent":
            return await self.create(args["name"], args["task"], args.get("directory"))
        if name == "list_agents":
            return self.list()
        target = args["agent"]
        if name == "view_agent":
            return await self.view(target)
        if name == "steer_agent":
            return await self.steer(target, args["message"])
        if name == "interrupt_agent":
            return await self.interrupt(target)
        if name == "delete_agent":
            return await self.delete(target)
        raise KeyError(name)

    # ---- process plumbing ----

    async def send(self, agent, command, timeout=20):
        if agent.proc is None or agent.proc.returncode is not None:
            raise RuntimeError(
                f"Agent {agent.name} is not running. {agent.error}".strip()
            )
        agent.counter += 1
        request = f"{agent.name}-{agent.counter}"
        future = asyncio.get_running_loop().create_future()
        agent.pending[request] = future
        try:
            agent.proc.stdin.write(
                json.dumps({"id": request, **command}).encode() + b"\n"
            )
            await agent.proc.stdin.drain()
            async with asyncio.timeout(timeout):
                reply = await future
        except (BrokenPipeError, ConnectionResetError) as exc:
            raise RuntimeError(
                f"Agent {agent.name} stopped. {agent.error}".strip()
            ) from exc
        finally:
            agent.pending.pop(request, None)
        if not reply.get("success"):
            raise RuntimeError(reply.get("error") or f"{command['type']} failed")
        return reply.get("data") or {}

    async def read(self, agent):
        buffer = b""
        # Split on LF only. A line reader would also split on Unicode separators.
        while chunk := await agent.proc.stdout.read(65536):
            *lines, buffer = (buffer + chunk).split(b"\n")
            for line in lines:
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                self.handle(agent, record)
        await agent.proc.wait()
        for future in agent.pending.values():
            if not future.done():
                future.set_result(
                    {"success": False, "error": "The agent process exited."}
                )
        if agent.status != "deleted":
            # A failure during create is reported by create itself.
            announce = agent.status != "starting"
            detail = " ".join(agent.stderr) or f"exit code {agent.proc.returncode}"
            agent.status, agent.error = "failed", clip(detail, 400)
            agent.finished = time.monotonic()
            self.record(agent, {"type": "process_exit", "code": agent.proc.returncode})
            if announce:
                self.notify(agent.name, "failed", agent.error)

    async def read_stderr(self, agent):
        while line := await agent.proc.stderr.readline():
            agent.stderr.append(line.decode(errors="replace").strip())

    def record(self, agent, entry):
        with agent.log.open("a", encoding="utf-8") as f:
            print(
                json.dumps({"t": round(time.monotonic() - agent.started, 2), **entry}),
                file=f,
            )

    def handle(self, agent, record):
        kind = record.get("type")
        if kind == "response":
            future = agent.pending.get(record.get("id"))
            if future and not future.done():
                future.set_result(record)
        elif agent.status == "deleted":
            # Events from a process that is shutting down change nothing.
            return
        elif kind == "agent_start":
            agent.status, agent.finished, agent.error = "working", None, ""
            agent.run_started = time.monotonic()
            agent.runs += 1
            self.record(agent, {"type": kind})
        elif kind == "tool_execution_start":
            agent.tools += 1
            args = record.get("args") or {}
            detail = args.get("command") or args.get("path") or json.dumps(args)
            action = f"{record.get('toolName')}: {clip(detail, 160)}"
            agent.activity.append(action)
            self.record(agent, {"type": "tool", "action": action})
        elif kind == "tool_execution_end" and record.get("isError"):
            agent.activity.append(f"{record.get('toolName')} failed")
            self.record(agent, {"type": "tool_failed", "tool": record.get("toolName")})
        elif kind == "message_end":
            message = record.get("message") or {}
            if message.get("role") != "assistant":
                return
            blocks = message.get("content") or []
            text = " ".join(
                b.get("text", "")
                for b in blocks
                if isinstance(b, dict) and b.get("type") == "text"
            ).strip()
            if text:
                agent.text = text
                self.record(agent, {"type": "message", "text": clip(text, 1000)})
            if message.get("stopReason") == "error":
                agent.error = clip(
                    message.get("errorMessage") or "The model call failed.", 400
                )
        elif kind == "agent_settled":
            aborted = bool(record.get("aborted"))
            agent.status = (
                "interrupted" if aborted else "failed" if agent.error else "idle"
            )
            agent.finished = time.monotonic()
            self.record(agent, {"type": kind, "status": agent.status})
            # An interrupt is reported by the tool that asked for it.
            if not aborted:
                failed = agent.status == "failed"
                self.notify(
                    agent.name,
                    "failed" if failed else "finished",
                    agent.error if failed else agent.text,
                )
        elif kind == "extension_ui_request" and record.get("method") in DIALOGS:
            # Nobody is at this agent's terminal. Decline instead of hanging.
            agent.activity.append(f"declined dialog: {clip(record.get('title'), 120)}")
            reply = {
                "type": "extension_ui_response",
                "id": record.get("id"),
                "cancelled": True,
            }
            agent.proc.stdin.write(json.dumps(reply).encode() + b"\n")
            self.record(
                agent, {"type": "dialog_declined", "title": record.get("title")}
            )

    async def stop(self, agent):
        agent.status = "deleted"
        proc = agent.proc
        if proc and proc.returncode is None:
            try:
                await self.send(agent, {"type": "abort"}, 5)
            except (RuntimeError, TimeoutError):
                pass
            proc.stdin.close()
            for stop in (
                None,
                None if host.WINDOWS else proc.terminate,
                lambda: host.kill(proc),
            ):
                if stop:
                    try:
                        stop()
                    except ProcessLookupError:
                        break
                try:
                    async with asyncio.timeout(5):
                        await proc.wait()
                    break
                except TimeoutError:
                    continue
        for task in agent.tasks:
            task.cancel()
        await asyncio.gather(*agent.tasks, return_exceptions=True)

    async def close(self):
        agents, self.agents = list(self.agents.values()), {}
        await asyncio.gather(
            *(self.stop(agent) for agent in agents), return_exceptions=True
        )
