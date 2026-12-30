"""herdr mode: agents and terminals are panes in herdr.

herdr is a terminal multiplexer that tracks agent state. Every tool here is one
or more requests on herdr's socket API (one JSON object per line over a Unix
socket, or a named pipe on Windows), so this app knows what herdr knows: every
agent, its state, its screen and its session file.

Agents started by voice open in one herdr workspace named live-agents. They are
visible in herdr and keep running when the live session ends.
"""

import asyncio
import json
import os
import shlex
import time
from contextlib import suppress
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

WORKSPACE = "live-agents"  # label of the workspace for voice-started agents
SOURCE = "custom:live-agent"  # this app's identity when it reports terminal state
KINDS = ("pi", "terminal")
SETTLED = ["idle", "done", "blocked"]  # herdr states that end a turn
# On macOS a plain terminal is a herdr agent for as long as this app reports a state for it.
# On Windows herdr drops that agent, and its name, whenever the shell is at its prompt. There
# the name is kept as the pane's label and the state is read from the pane.
REPORTS = not host.WINDOWS
PROMPT_ENDS = tuple(">❯➜»$%#")  # how a shell prompt that waits for a command ends
WINDOW = (16, 9)  # assumed shape of the herdr window, for laying out panes


def socket_path():
    """The herdr session to drive. Inside a herdr pane this is that session."""
    if path := os.environ.get("HERDR_SOCKET_PATH"):
        return Path(path)
    home = host.herdr_home()
    if name := os.environ.get("HERDR_SESSION"):
        return home / "sessions" / name / "herdr.sock"
    return home / "herdr.sock"


class HerdrError(RuntimeError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


class Herdr:
    """herdr's socket API. One connection per request, so waits do not block."""

    def __init__(self, path=None):
        self.path = str(path or socket_path())

    async def call(self, method, params=None, timeout=10):
        try:
            reader, writer = await host.connect(self.path, 1 << 24)
        except OSError as exc:
            raise HerdrError(
                "not_running",
                "herdr is not running. Start it with `herdr`, or use pi mode.",
            ) from exc
        try:
            request = {"id": "live", "method": method, "params": params or {}}
            writer.write(json.dumps(request).encode() + b"\n")
            await writer.drain()
            async with asyncio.timeout(timeout):
                line = await reader.readline()
        except TimeoutError as exc:
            raise HerdrError(
                "timeout", f"herdr did not answer {method} in {timeout} seconds."
            ) from exc
        finally:
            writer.close()
        if not line:
            raise HerdrError("no_reply", f"herdr closed the connection on {method}.")
        reply = json.loads(line)
        if error := reply.get("error"):
            raise HerdrError(error.get("code"), error.get("message") or method)
        return reply["result"]


async def check(herdr=None):
    """Fail before the paid session starts if herdr cannot do the job."""
    herdr = herdr or Herdr()
    pong = await herdr.call("ping")
    found = (await herdr.call("integration.list"))["integrations"]
    state = next((i["state"] for i in found if i["target"] == "pi"), "not_installed")
    if state == "not_installed":
        # Without it herdr never sees pi working, so no turn would ever end.
        raise RuntimeError(
            "herdr cannot track pi agents yet. Run: herdr integration install pi"
        )
    line = (
        f"Agents: herdr mode. herdr {pong.get('version')} at {herdr.path}. "
        f"Voice-started agents open in workspace {WORKSPACE}."
    )
    for old in [i["target"] for i in found if i["state"] == "outdated"]:
        # Seen with an old claude integration: idle while the agent was thinking.
        line += (
            f"\nWarning: herdr's {old} integration is outdated, so {old} agents may "
            f"show as idle while they work. Update: herdr integration install {old}"
        )
    if PI_COMMAND != "pi":
        line += f"\npi agents start with your own command: {PI_COMMAND}"
    return line


async def reset(herdr=None):
    """Close the workspace of voice-started agents, which frees their names. An agent
    name is taken for as long as herdr has a pane with it. Returns the name of each
    pane it closed, or None when the workspace was not open."""
    herdr = herdr or Herdr()
    agents = (await herdr.call("agent.list"))["agents"]
    named = {a["pane_id"]: ident(a) for a in agents}
    closed = None
    for space in (await herdr.call("workspace.list"))["workspaces"]:
        if space.get("label") != WORKSPACE:
            continue
        key = {"workspace_id": space["workspace_id"]}
        panes = (await herdr.call("pane.list", key))["panes"]
        closed = (closed or []) + [
            named.get(p["pane_id"]) or p.get("label") or p["pane_id"] for p in panes
        ]
        await herdr.call("workspace.close", key)
    return closed


# How a pi agent is started in its pane. `pi` goes through herdr's agent.start. Anything else is
# the person's own way to start pi, such as the `ipi` shell function, and is typed into the pane.
PI_COMMAND = os.environ.get("PI_AGENT_COMMAND", "pi")


def pi_args(name, own=False):
    """Arguments for an interactive pi in a pane. The model is pi's own default. With the
    person's own command, thinking is theirs too unless PI_AGENT_THINKING is set."""
    args = ["--name", name, "--append-system-prompt", str(OPERATOR_PROMPT)]
    args += SKILLS
    thinking = os.environ.get("PI_AGENT_THINKING") or ("" if own else "low")
    if thinking:
        args += ["--thinking", thinking]
    if model := os.environ.get("PI_AGENT_MODEL"):
        args += ["--model", model]
    return args


def pane_sizes(node, width=WINDOW[0], height=WINDOW[1]):
    """Each pane of a herdr layout with its share of the window, in layout order."""
    if node.get("type") != "split":
        return [(node["pane_id"], width, height)]
    ratio = node.get("ratio", 0.5)
    if node.get("direction") in ("right", "left"):
        first, second = (width * ratio, height), (width * (1 - ratio), height)
    else:
        first, second = (width, height * ratio), (width, height * (1 - ratio))
    return pane_sizes(node["first"], *first) + pane_sizes(node["second"], *second)


def is_rule(line):
    text = line.strip()
    return len(text) >= 8 and sum(c in "─━═╌" for c in text) > 0.6 * len(text)


def screen_tail(text, size=1500):
    """The end of a pane's text without blank lines, rules or a TUI footer."""
    lines = [line.rstrip() for line in str(text or "").splitlines() if line.strip()]
    # A TUI agent draws its input box and status footer under a rule line.
    recent = range(max(0, len(lines) - 6), len(lines))
    cut = next((i for i in recent if is_rule(lines[i])), None)
    if cut is not None:
        lines = lines[:cut]
    return "\n".join(line for line in lines if not is_rule(line))[-size:].strip()


def after_message(screen, message):
    """The part of a screen that follows the message an agent was sent."""
    # Agent screens render Markdown, so compare without its marks.
    plain = str.maketrans("", "", "`*")
    text = " ".join(screen.translate(plain).split())
    sent = " ".join(str(message or "").translate(plain).split())
    key = sent[:60]
    at = text.rfind(key) if key else -1
    while at >= 0:
        full = text.startswith(sent, at)
        rest = text[at + (len(sent) if full else len(key)) :].strip()
        if rest:
            return rest
        # The agent's reply ended with the same words. Use the one before.
        at = text.rfind(key, 0, at)
    return text


def read_pi_session(path):
    """Last message, recent tool calls, cost and model from a pi session file."""
    last, error, model, cost, actions = None, None, None, 0.0, []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            message = row.get("message") or {}
            if row.get("type") != "message" or message.get("role") != "assistant":
                continue
            cost += ((message.get("usage") or {}).get("cost") or {}).get("total") or 0
            model = message.get("model") or model
            failed = message.get("stopReason") == "error"
            error = (
                clip(message.get("errorMessage") or "The model call failed.", 400)
                if failed
                else None
            )
            for block in message.get("content") or []:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "text" and block.get("text", "").strip():
                    last = block["text"].strip()
                elif block.get("type") == "toolCall":
                    args = block.get("arguments") or {}
                    detail = args.get("command") or args.get("path") or json.dumps(args)
                    actions.append(f"{block.get('name')}: {clip(detail, 160)}")
    return {
        "last_message": clip(last, 700) or None,
        "recent_actions": actions[-6:],
        "tool_calls": len(actions),
        "cost_usd": round(cost, 4),
        "model": model,
        "error": error,
    }


def ident(agent):
    """How the tools name an agent: its herdr name, or its pane when unnamed."""
    return agent.get("name") or agent["pane_id"]


_AGENT = {
    "type": "string",
    "description": "The agent's or terminal's name as the tools return it.",
}

TOOLS = [
    tool(
        "create_agent",
        "Open a new pane in herdr and start work in it. Kind pi starts a pi coding "
        f"agent that can {host.WORK}. Kind terminal "
        "runs one shell command. Returns right away.",
        {
            "name": {
                "type": "string",
                "description": "Short name of one word that is easy to say.",
            },
            "kind": {
                "type": "string",
                "enum": list(KINDS),
                "description": "pi for an agent, terminal for a shell command.",
            },
            "task": {
                "type": "string",
                "description": "For pi, the full request with every detail the "
                "person gave. For terminal, the exact shell command.",
            },
            "directory": {
                "type": ["string", "null"],
                "description": "Absolute project folder to work in, or null for a scratch folder.",
            },
        },
    ),
    tool(
        "list_agents",
        "List every agent and terminal herdr knows, with status, kind, workspace "
        "and folder. This includes agents the person started by hand.",
        {},
    ),
    tool(
        "view_agent",
        "View one agent or terminal: status, what is on its screen and, for pi, "
        "its last message, recent actions and cost.",
        {"agent": _AGENT},
    ),
    tool(
        "steer_agent",
        "Send an agent a new instruction, or run another command in a terminal. A "
        "working agent gets it before its next step. An idle agent starts a new run.",
        {
            "agent": _AGENT,
            "message": {
                "type": "string",
                "description": "The instruction, or the shell command for a terminal.",
            },
        },
    ),
    tool(
        "interrupt_agent",
        "Stop an agent's current work or a terminal's running command now. The "
        "pane stays open and can be steered.",
        {"agent": _AGENT},
    ),
    tool(
        "send_keys",
        "Press keys in an agent's or terminal's pane, to answer a question on its "
        "screen or move in a menu.",
        {
            "agent": _AGENT,
            "keys": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Keys in order, such as enter, esc, tab, up, down, "
                "y, n, 1 or ctrl+c.",
            },
        },
    ),
    tool(
        "delete_agent",
        "Close the pane of an agent or terminal that was started by voice. Agents "
        "the person started by hand cannot be deleted here.",
        {"agent": _AGENT},
    ),
]
NAMES = {spec["name"] for spec in TOOLS}

# What each tool returns, as TypeScript, for the dashboard and the README. A failed call returns
# { error: string } instead. tests/test_herdr_mode.py checks real results against these.
TYPES = {
    "Agent": (
        '{ agent: string; kind: "pi" | "terminal" | "claude" | "codex" | string; '
        'status: "idle" | "working" | "blocked" | "done" | "unknown"; workspace: string | null; '
        "directory: string; started_by_voice: boolean; title?: string; task?: string; seconds?: number }"
    ),
    "AgentView": (
        "Agent & { screen: string; last_message?: string | null; recent_actions?: string[]; "
        "tool_calls?: number; cost_usd?: number; model?: string | null; error?: string | null; "
        "running?: string | null }"
    ),
}
RETURNS = {
    "create_agent": "Agent",
    "list_agents": "{ agents: Agent[] }",
    "view_agent": "AgentView",
    "steer_agent": '{ agent: string; delivery: string; status?: "working" }',
    "interrupt_agent": "Agent & { interrupted: true; pressed: string[]; note?: string }",
    "send_keys": "{ agent: string; sent: string[] }",
    "delete_agent": "{ agent: string; deleted: true; remaining: string[] }",
}


class Run:
    """What this session knows about work it gave to an agent or terminal."""

    def __init__(self, name, kind, task):
        self.name, self.kind, self.task = name, kind, task
        self.started = time.monotonic()
        self.finished = None
        self.watcher = None


class Agents:
    start_seconds = 45  # how long pi may take to accept input
    settle_seconds = 1.5  # how long a settled state must hold to end a turn

    def __init__(self, folder, notify=None, herdr=None):
        self.folder = Path(folder).resolve()
        self.notify = notify or (lambda name, outcome, detail: None)
        self.herdr = herdr or Herdr()
        self.runs = {}

    # ---- what herdr knows ----

    async def fleet(self):
        agents = (await self.herdr.call("agent.list"))["agents"]
        spaces = (await self.herdr.call("workspace.list"))["workspaces"]
        labels = {w["workspace_id"]: w.get("label") for w in spaces}
        if not REPORTS:
            agents = agents + await self.terminals(agents, labels)
        return agents, labels

    async def terminals(self, agents, labels):
        """Labelled panes without an agent, in the form herdr lists its agents."""
        known = {agent["pane_id"] for agent in agents}
        found = []
        for space in [key for key, label in labels.items() if label == WORKSPACE]:
            listed = await self.herdr.call("pane.list", {"workspace_id": space})
            for pane in listed["panes"]:
                if pane["pane_id"] in known or not pane.get("label"):
                    continue
                busy, _ = await self.foreground(pane["pane_id"])
                status = "working" if busy else "idle"
                found.append(
                    pane
                    | {
                        "name": pane["label"],
                        "agent": "terminal",
                        "agent_status": status,
                    }
                )
        return found

    async def get(self, name):
        """One agent or terminal by its exact name."""
        if REPORTS:
            return (await self.herdr.call("agent.get", {"target": name}))["agent"]
        for agent in (await self.fleet())[0]:
            if ident(agent) == name:
                return agent
        raise HerdrError("agent_not_found", f"{name} is not open in herdr.")

    def pick(self, name, agents):
        want = str(name or "").strip().lower()
        key = slug(name)
        for agent in agents:
            named = bool(key) and key == slug(agent.get("name"))
            if named or want == agent["pane_id"].lower():
                return agent
        named = [a for a in agents if a.get("name")]
        close = [
            a
            for a in named
            if key and (key in slug(a["name"]) or slug(a["name"]) in key)
        ]
        if len(close) != 1:
            # "the codex agent" works when only one agent of that kind exists.
            close = [a for a in agents if key and key == slug(a.get("agent"))]
        if len(close) == 1:
            return close[0]
        names = ", ".join(ident(a) for a in agents) or "none"
        raise LookupError(f"No agent named {name!r}. Current agents: {names}.")

    def summary(self, agent, labels):
        name = ident(agent)
        space = labels.get(agent.get("workspace_id"))
        info = {
            "agent": name,
            "kind": agent.get("agent") or "unknown",
            "status": agent.get("agent_status"),
            "workspace": space,
            "directory": agent.get("foreground_cwd") or agent.get("cwd"),
            "started_by_voice": space == WORKSPACE,
        }
        if title := agent.get("terminal_title_stripped"):
            info["title"] = clip(title, 80)
        if run := self.runs.get(name):
            info["task"] = clip(run.task, 160)
            info["seconds"] = round((run.finished or time.monotonic()) - run.started)
        return info

    async def inspect(self, agent):
        """Screen text for any agent, plus the session file when herdr knows it."""
        text = ""
        for source in ("recent_unwrapped", "visible"):
            params = {"source": source, "lines": 80}
            if agent.get("agent") == "terminal":
                method, params["pane_id"] = "pane.read", agent["pane_id"]
            else:
                method, params["target"] = "agent.read", ident(agent)
            try:
                text = (await self.herdr.call(method, params))["read"]["text"]
            except HerdrError as exc:
                # herdr refuses scrollback for a working full-screen agent.
                if source == "visible" or exc.code in ("agent_not_found", "timeout"):
                    raise
                continue
            if text.strip():
                break
        info = {"screen": screen_tail(text)}
        session = agent.get("agent_session") or {}
        if session.get("agent") == "pi" and session.get("kind") == "path":
            # The pi integration tells herdr where the session file is.
            with suppress(OSError):
                info |= await asyncio.to_thread(read_pi_session, session["value"])
        if agent.get("agent") == "terminal":
            busy, command = await self.foreground(agent["pane_id"])
            info["running"] = command if busy else None
        return info

    async def foreground(self, pane):
        """A terminal is busy while a command holds its foreground."""
        process = (await self.herdr.call("pane.process_info", {"pane_id": pane}))[
            "process_info"
        ]
        busy = process["foreground_process_group_id"] != process["shell_pid"]
        commands = [p.get("cmdline") for p in process.get("foreground_processes", [])]
        if not REPORTS and not busy:
            # PowerShell runs its own commands, such as Start-Sleep, without a process.
            busy = not await self.at_prompt(pane)
        return busy, clip(" | ".join(c for c in commands if c), 200)

    async def at_prompt(self, pane):
        read = await self.herdr.call(
            "pane.read", {"pane_id": pane, "source": "visible"}
        )
        return read["read"]["text"].rstrip().endswith(PROMPT_ENDS)

    # ---- tools ----

    async def list(self):
        agents, labels = await self.fleet()
        return {"agents": [self.summary(agent, labels) for agent in agents]}

    async def create(self, name, task, kind="pi", directory=None):
        kind = str(kind or "pi").lower()
        if kind not in KINDS:
            raise ValueError(f"Unknown kind {kind!r}. Use pi or terminal.")
        if not str(task or "").strip():
            raise ValueError("The task is empty.")
        agents, labels = await self.fleet()
        ours = [a for a in agents if labels.get(a.get("workspace_id")) == WORKSPACE]
        if len(ours) >= LIMIT:
            raise RuntimeError(
                limit_reached([(ident(a), a.get("agent_status")) for a in ours])
            )
        taken = {slug(a.get("name")) for a in agents}
        base = key = slug(name) or kind
        count = 2
        while key in taken:
            key, count = f"{base}-{count}", count + 1
        if directory:
            cwd = Path(directory).expanduser()
            if not cwd.is_dir():
                raise ValueError(f"Directory not found: {directory}")
        else:
            cwd = self.folder / key / "work"
            cwd.mkdir(parents=True, exist_ok=True)
        pane = await self.open_pane(cwd, labels)
        try:
            if kind == "pi":
                start = {
                    "name": key,
                    "kind": "pi",
                    "pane_id": pane,
                    "args": pi_args(key),
                }
                if PI_COMMAND == "pi":
                    await self.start_agent(start)
                    agent = await self.ready(key)
                else:
                    agent = await self.launch(pane, key)
                await self.herdr.call("agent.prompt", {"target": key, "text": task})
            else:
                if REPORTS:
                    # Reporting state makes a plain terminal a named herdr agent.
                    await self.report(pane, "idle")
                    renamed = await self.herdr.call(
                        "agent.rename", {"target": pane, "name": key}
                    )
                    agent = renamed["agent"]
                else:
                    label = {"pane_id": pane, "label": key}
                    await self.herdr.call("pane.rename", label)
                    agent = {}
                await self.shell_ready(pane)
                await self.type_command(pane, task)
        except Exception:
            with suppress(HerdrError):
                await self.herdr.call("pane.close", {"pane_id": pane})
            raise
        self.assign(key, kind, task, agent.get("state_change_seq", 0))
        agents, labels = await self.fleet()
        return self.summary(self.pick(key, agents), labels) | {"status": "working"}

    async def view(self, name):
        agents, labels = await self.fleet()
        agent = self.pick(name, agents)
        return self.summary(agent, labels) | await self.inspect(agent)

    async def steer(self, name, message):
        agents, _ = await self.fleet()
        agent = self.pick(name, agents)
        target, kind = ident(agent), agent.get("agent") or "unknown"
        working = agent.get("agent_status") == "working"
        if kind == "terminal":
            await self.type_command(agent["pane_id"], message)
            delivery = (
                "typed into the running command" if working else "command started"
            )
        else:
            try:
                await self.herdr.call(
                    "agent.prompt", {"target": target, "text": message}
                )
            except HerdrError as exc:
                if exc.code == "agent_blocked":
                    raise RuntimeError(
                        f"{target} is waiting for an answer on its screen. View it, "
                        "then answer with send_keys."
                    ) from exc
                if exc.code != "agent_not_ready":
                    raise
                # herdr only submits prompts to agent kinds it knows. Type it
                # instead. herdr cannot track this turn, so nothing is announced.
                await self.herdr.call(
                    "pane.send_input",
                    {"pane_id": agent["pane_id"], "text": message, "keys": ["enter"]},
                )
                return {"agent": target, "delivery": "typed into its pane"}
            delivery = "queued for its current run" if working else "started a new run"
        self.assign(target, kind, message, agent.get("state_change_seq", 0), working)
        return {"agent": target, "delivery": delivery, "status": "working"}

    async def interrupt(self, name):
        agents, labels = await self.fleet()
        agent = self.pick(name, agents)
        target = ident(agent)
        was = agent.get("agent_status")
        # The interrupt is reported by this tool, so nothing is announced later.
        await self.unwatch(target)
        terminal = agent.get("agent") == "terminal"
        keys = ["ctrl+c"] if terminal else ["esc"]
        await self.press(agent, keys)
        if terminal:
            await self.shell_idle(agent["pane_id"], 3)
        else:
            with suppress(HerdrError):
                wait = {"target": target, "until": ["idle", "done"], "timeout_ms": 5000}
                await self.herdr.call("agent.wait", wait, 8)
        if run := self.runs.get(target):
            run.finished = time.monotonic()
        fresh = await self.get(target)
        result = self.summary(fresh, labels) | {"interrupted": True, "pressed": keys}
        if was not in ("working", "blocked"):
            # herdr can lag behind an agent, so the key is pressed either way.
            result["note"] = (
                f"herdr showed it as {was}, so it may not have been working."
            )
        return result

    async def send_keys(self, name, keys):
        keys = [str(key) for key in keys or []]
        if not 1 <= len(keys) <= 20:
            raise ValueError(
                "Give one to twenty keys, such as enter, esc, y or ctrl+c."
            )
        agents, _ = await self.fleet()
        agent = self.pick(name, agents)
        target, kind = ident(agent), agent.get("agent") or "unknown"
        await self.press(agent, keys)
        if kind != "terminal" and agent.get("agent_status") in ("working", "blocked"):
            # An answered question lets the agent continue. Announce the result.
            run = self.runs.get(target) or Run(target, kind, "answer on its screen")
            self.runs[target] = run
            if not run.watcher or run.watcher.done():
                seq = agent.get("state_change_seq", 0)
                run.watcher = asyncio.create_task(self.watch(run, seq, quiet=True))
        return {"agent": target, "sent": keys}

    async def delete(self, name):
        agents, labels = await self.fleet()
        agent = self.pick(name, agents)
        target = ident(agent)
        if labels.get(agent.get("workspace_id")) != WORKSPACE:
            raise RuntimeError(
                f"{target} was not started by voice, so it can only be closed in herdr."
            )
        await self.unwatch(target)
        self.runs.pop(target, None)
        await self.herdr.call("pane.close", {"pane_id": agent["pane_id"]})
        remaining = [
            ident(a)
            for a in agents
            if a is not agent and labels.get(a.get("workspace_id")) == WORKSPACE
        ]
        return {"agent": target, "deleted": True, "remaining": remaining}

    async def call(self, name, args):
        if name == "create_agent":
            return await self.create(
                args["name"], args["task"], args.get("kind"), args.get("directory")
            )
        if name == "list_agents":
            return await self.list()
        target = args["agent"]
        if name == "view_agent":
            return await self.view(target)
        if name == "steer_agent":
            return await self.steer(target, args["message"])
        if name == "interrupt_agent":
            return await self.interrupt(target)
        if name == "send_keys":
            return await self.send_keys(target, args["keys"])
        if name == "delete_agent":
            return await self.delete(target)
        raise KeyError(name)

    # ---- panes ----

    async def open_pane(self, cwd, labels):
        space = next((key for key, label in labels.items() if label == WORKSPACE), None)
        if space is None:
            params = {"cwd": str(cwd), "label": WORKSPACE, "focus": False}
            made = await self.herdr.call("workspace.create", params)
            return made["root_pane"]["pane_id"]
        panes = (await self.herdr.call("pane.list", {"workspace_id": space}))["panes"]
        # Split the largest pane across its longer side. Four panes make two rows of
        # two and eight make two rows of four. The gap a deleted pane leaves fills first.
        target, direction = panes[-1]["pane_id"], "right"
        with suppress(HerdrError, LookupError, TypeError):
            tab = {"tab_id": panes[0]["tab_id"]}
            root = (await self.herdr.call("layout.export", tab))["layout"]["root"]
            target, width, height = max(
                pane_sizes(root), key=lambda pane: round(pane[1] * pane[2], 6)
            )
            direction = "right" if width >= height else "down"
        made = await self.herdr.call(
            "pane.split",
            {
                "target_pane_id": target,
                "direction": direction,
                "cwd": str(cwd),
                "focus": False,
            },
        )
        return made["pane"]["pane_id"]

    async def start_agent(self, start, seconds=10):
        """A new pane is busy while its shell starts up. Try again until it is free."""
        deadline = time.monotonic() + seconds
        while True:
            try:
                return await self.herdr.call("agent.start", start)
            except HerdrError as exc:
                if exc.code != "agent_pane_busy" or time.monotonic() > deadline:
                    raise
                await asyncio.sleep(0.2)

    async def launch(self, pane, name):
        """Start pi with the person's own command by typing it into the pane's shell. herdr
        finds the agent by itself, and it is named once it is up."""
        await self.shell_ready(pane)
        line = f"{PI_COMMAND} {shlex.join(pi_args(name, own=True))}"
        await self.herdr.call(
            "pane.send_input", {"pane_id": pane, "text": line, "keys": ["enter"]}
        )
        seconds = self.start_seconds
        deadline = time.monotonic() + seconds
        last, up_since = None, None
        while True:
            info = (await self.herdr.call("pane.get", {"pane_id": pane}))["pane"]
            read = await self.herdr.call(
                "pane.read", {"pane_id": pane, "source": "visible"}
            )
            screen = read["read"]["text"]
            up = info.get("agent") == "pi" and info.get("agent_status") == "idle"
            up_since = (up_since or time.monotonic()) if up else None
            # Up, and the screen has stopped drawing or has had three seconds to.
            if up and (screen == last or time.monotonic() - up_since > 3):
                break
            if time.monotonic() > deadline:
                raise RuntimeError(
                    f"{PI_COMMAND} did not start pi in {seconds} seconds. "
                    f"Screen: {clip(screen_tail(screen), 300)}"
                )
            last = screen
            await asyncio.sleep(0.5)
        renamed = await self.herdr.call("agent.rename", {"target": pane, "name": name})
        return renamed["agent"]

    async def ready(self, name):
        """agent.start returns at once. Wait until pi accepts input."""
        seconds = self.start_seconds
        deadline = time.monotonic() + seconds
        while True:
            agent = (await self.herdr.call("agent.get", {"target": name}))["agent"]
            if agent.get("interactive_ready"):
                return agent
            if time.monotonic() > deadline:
                screen = (await self.inspect(agent))["screen"]
                raise RuntimeError(
                    f"pi did not start in {seconds} seconds. Screen: {clip(screen, 300)}"
                )
            await asyncio.sleep(0.25)

    async def shell_ready(self, pane, seconds=5 if REPORTS else 15):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if not REPORTS:
                if await self.at_prompt(pane):
                    return
                await asyncio.sleep(0.2)
                continue
            read = await self.herdr.call(
                "pane.read", {"pane_id": pane, "source": "visible"}
            )
            if read["read"]["text"].strip():
                return
            await asyncio.sleep(0.2)

    async def shell_idle(self, pane, seconds):
        deadline = time.monotonic() + seconds
        while (await self.foreground(pane))[0]:
            if time.monotonic() > deadline:
                return False
            await asyncio.sleep(0.3)
        await self.report(pane, "idle")
        return True

    async def press(self, agent, keys):
        # By pane, because herdr's agent.send_keys refuses terminals.
        params = {"pane_id": agent["pane_id"], "keys": keys}
        await self.herdr.call("pane.send_keys", params)

    async def type_command(self, pane, text):
        await self.herdr.call(
            "pane.send_input", {"pane_id": pane, "text": text, "keys": ["enter"]}
        )
        await self.report(pane, "working", clip(text, 120))

    async def report(self, pane, state, message=None):
        if not REPORTS:
            return
        params = {
            "pane_id": pane,
            "source": SOURCE,
            "agent": "terminal",
            "state": state,
            "message": message,
        }
        await self.herdr.call("pane.report_agent", params)

    # ---- turns ----

    def assign(self, name, kind, task, seq, working=False):
        """Remember the work and watch for the end of the turn."""
        run = self.runs.get(name)
        if not run or not working:
            # A message to a working agent joins its current run instead.
            if run and run.watcher:
                run.watcher.cancel()
            run = self.runs[name] = Run(name, kind, task)
        if not run.watcher or run.watcher.done():
            run.watcher = asyncio.create_task(self.watch(run, seq))

    async def unwatch(self, name):
        run = self.runs.get(name)
        if run and run.watcher and not run.watcher.done():
            run.watcher.cancel()
            await asyncio.gather(run.watcher, return_exceptions=True)

    async def watch(self, run, seq, quiet=False):
        """Wait for the turn to end, then tell the voice model."""
        try:
            if run.kind == "terminal":
                update = await self.command_end(run)
            else:
                update = await self.turn_end(run, seq, quiet)
        except HerdrError as exc:
            gone = exc.code in ("agent_not_found", "pane_not_found")
            update = ("failed", "Its pane was closed." if gone else str(exc))
        run.finished = time.monotonic()
        if update:
            self.notify(run.name, *update)

    async def turn_end(self, run, seq, quiet):
        """herdr counts state changes. The turn is over when the agent settles
        on a later count than the one seen before the message was sent."""
        started = time.monotonic()
        while True:
            try:
                wait = {"target": run.name, "until": SETTLED, "timeout_ms": 30000}
                agent = (await self.herdr.call("agent.wait", wait, 40))["agent"]
            except HerdrError as exc:
                if exc.code != "timeout":
                    raise
                continue
            if agent.get("state_change_seq", 0) > seq:
                if run.kind == "pi" or agent.get("agent_status") == "blocked":
                    break
                # Other agents can show idle for a moment between two steps.
                await asyncio.sleep(self.settle_seconds)
                again = await self.herdr.call("agent.get", {"target": run.name})
                if again["agent"].get("agent_status") in SETTLED:
                    agent = again["agent"]
                    break
                continue
            if time.monotonic() - started > 20:
                return None if quiet else ("failed", "It did not start on the message.")
            await asyncio.sleep(0.25)
        view = await self.inspect(agent)
        if agent.get("agent_status") == "blocked":
            return "needs input", clip(view["screen"][-500:], 500)
        if view.get("error"):
            return "failed", view["error"]
        if view.get("last_message"):
            return "finished", view["last_message"]
        # No session file to read, so report what follows the message on screen.
        return "finished", clip(after_message(view["screen"], run.task)[-600:], 600)

    async def command_end(self, run):
        started, seen = time.monotonic(), False
        while True:
            agent = await self.get(run.name)
            busy, _ = await self.foreground(agent["pane_id"])
            seen = seen or busy
            # A command that ends at once may never be seen in the foreground.
            if not busy and (seen or time.monotonic() - started > 2):
                break
            await asyncio.sleep(0.4)
        await self.report(agent["pane_id"], "idle")
        screen = (await self.inspect(agent))["screen"]
        return "finished", clip(screen[-600:], 600)

    async def close(self):
        """Stop watching. The panes stay open, because herdr owns them."""
        watchers = [run.watcher for run in self.runs.values() if run.watcher]
        for watcher in watchers:
            watcher.cancel()
        await asyncio.gather(*watchers, return_exceptions=True)
        self.runs = {}
        with suppress(HerdrError, OSError):
            agents, labels = await self.fleet()
            ours = [a for a in agents if labels.get(a.get("workspace_id")) == WORKSPACE]
            if ours:
                names = ", ".join(ident(a) for a in ours)
                return f"Still open in herdr workspace {WORKSPACE}: {names}."
        return None
