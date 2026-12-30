"""A stand-in for the herdr server that speaks the same socket protocol.

It keeps workspaces, panes and agents in memory and answers the methods
herdr_mode.py uses. Message text steers its behaviour: "slow" keeps a turn or a
command open until it is interrupted, "block" stops on a question until a key
is pressed, and "fail" ends the turn with a model error.
"""

import asyncio
import json
from pathlib import Path

import host

KNOWN = {"pi", "claude", "codex"}  # kinds herdr can submit prompts to
KEYS = {"enter", "esc", "tab", "up", "down", "backspace", "ctrl+c", "y", "n", "1"}
FOOTER = "\n" + "─" * 40 + "\n" + "─" * 40 + "\n/work/dir\n$0.02 (openai) fake-model"


class Fail(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code, self.message = code, message


class FakeHerdr:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.path = str(self.folder / "herdr.sock")
        self.spaces = {}  # workspace id -> label
        self.panes = {}  # pane id -> state
        self.trees = {}  # workspace id -> layout tree, as layout.export gives it
        self.calls = []  # (method, params) in arrival order
        self.pi_integration = "current"
        self.claude_integration = "current"
        self.start_delay = 0.03
        self.turn_seconds = 0.3
        self.busy_starts = 0  # agent.start calls to refuse while the shell boots
        self.count = 0
        self.server = None
        self.open = set()  # requests in flight

    async def start(self):
        if host.WINDOWS:
            loop = asyncio.get_running_loop()

            def client():
                reader = asyncio.StreamReader()
                return asyncio.StreamReaderProtocol(reader, self.serve)

            (self.server,) = await loop.start_serving_pipe(
                client, host.pipe_name(self.path)
            )
        else:
            self.server = await asyncio.start_unix_server(self.serve, self.path)
        return self

    async def stop(self):
        for pane in self.panes.values():
            if pane["timer"]:
                pane["timer"].cancel()
        for task in list(self.open):
            task.cancel()
        self.server.close()
        if not host.WINDOWS:  # a pipe server has nothing to wait for
            await self.server.wait_closed()

    def sent(self, method):
        return [params for name, params in self.calls if name == method]

    # ---- state ----

    def leaves(self, node):
        if node["type"] == "pane":
            return [node["pane_id"]]
        return self.leaves(node["first"]) + self.leaves(node["second"])

    def place(self, space, pane, target=None, direction="right"):
        """Put a new pane in the layout by splitting the target, or the last pane."""
        leaf = {"type": "pane", "pane_id": pane}
        if space not in self.trees:
            self.trees[space] = leaf
            return
        target = target or self.leaves(self.trees[space])[-1]

        def split(node):
            if node["type"] == "pane":
                if node["pane_id"] != target:
                    return node
                return {
                    "type": "split",
                    "direction": direction,
                    "ratio": 0.5,
                    "first": node,
                    "second": leaf,
                }
            return {
                **node,
                "first": split(node["first"]),
                "second": split(node["second"]),
            }

        self.trees[space] = split(self.trees[space])

    def remove(self, space, pane):
        """Take a pane out of the layout. Its neighbour gets the room."""

        def prune(node):
            if node["type"] == "pane":
                return None if node["pane_id"] == pane else node
            first, second = prune(node["first"]), prune(node["second"])
            if first is None or second is None:
                return first or second
            return {**node, "first": first, "second": second}

        tree = prune(self.trees[space])
        if tree is None:
            del self.trees[space]
        else:
            self.trees[space] = tree

    def add_pane(self, space, cwd="/work/dir", target=None, direction="right"):
        self.count += 1
        pane = f"{space}:p{self.count}"
        self.place(space, pane, target, direction)
        self.panes[pane] = {
            "pane_id": pane,
            "workspace_id": space,
            "cwd": cwd,
            "text": "shell % ",
            "agent": None,
            "label": None,
            "busy": None,
            "timer": None,
            "queue": [],
            "task": "",
        }
        return pane

    def add_space(self, label, cwd="/work/dir"):
        self.count += 1
        space = f"w{self.count}"
        self.spaces[space] = label
        return space, self.add_pane(space, cwd)

    def add_foreign(self, kind="claude", name=None, label="project", status="idle"):
        """An agent the person started by hand, outside the live-agents workspace."""
        space = next((s for s, known in self.spaces.items() if known == label), None)
        pane = self.add_pane(space) if space else self.add_space(label)[1]
        self.panes[pane]["agent"] = self.new_agent(kind, name, status)
        return pane

    def new_agent(self, kind, name=None, status="idle"):
        return {"kind": kind, "name": name, "status": status, "seq": 1, "ready": True}

    def info(self, pane):
        state = self.panes[pane]
        agent = state["agent"]
        info = {
            "pane_id": pane,
            "workspace_id": state["workspace_id"],
            "agent": agent["kind"],
            "agent_status": agent["status"],
            "state_change_seq": agent["seq"],
            "cwd": state["cwd"],
            "foreground_cwd": state["cwd"],
            "interactive_ready": agent["ready"],
        }
        if agent["name"]:
            info["name"] = agent["name"]
        if agent.get("session"):
            info["agent_session"] = {
                "source": "herdr:pi",
                "agent": "pi",
                "kind": "path",
                "value": agent["session"],
            }
        if agent["kind"] != "terminal":
            info["terminal_title_stripped"] = f"{agent['kind']} - work"
        return info

    def resolve(self, target):
        for pane, state in self.panes.items():
            agent = state["agent"]
            if agent and target in (pane, agent["name"]):
                return pane
        raise Fail("agent_not_found", f"agent target {target} not found")

    def pane(self, pane):
        if pane not in self.panes:
            raise Fail("pane_not_found", f"pane {pane} not found")
        return self.panes[pane]

    def change(self, pane, status):
        agent = self.panes[pane]["agent"]
        agent["status"], agent["seq"] = status, agent["seq"] + 1

    def later(self, pane, delay, action):
        state = self.panes[pane]
        if state["timer"]:
            state["timer"].cancel()
        state["timer"] = asyncio.get_running_loop().call_later(delay, action, pane)

    def record(self, pane, text, stop="stop"):
        """Append an assistant message to the pi session file, as pi does."""
        session = self.panes[pane]["agent"].get("session")
        if not session:
            return
        message = {
            "role": "assistant",
            "model": "fake-model",
            "stopReason": stop,
            "usage": {"cost": {"total": 0.01}},
            "content": [
                {"type": "toolCall", "name": "bash", "arguments": {"command": "ls"}},
                {"type": "text", "text": text},
            ],
        }
        if stop == "error":
            message["errorMessage"] = "model overloaded"
            message["content"] = []
        with open(session, "a", encoding="utf-8") as f:
            print(json.dumps({"type": "message", "message": message}), file=f)

    # ---- turns ----

    def begin(self, pane, text):
        state = self.panes[pane]
        state["task"] = text
        state["text"] += f"\n {text}\n"
        self.change(pane, "working")
        if "block" in text:
            self.later(pane, 0.05, self.block)
        elif "flap" in text:
            self.later(pane, 0.05, self.flap)
        else:
            self.later(pane, 60 if "slow" in text else self.turn_seconds, self.finish)

    def flap(self, pane):
        # Idle for a moment between two steps, as some agents report.
        self.change(pane, "idle")
        self.later(pane, 0.1, self.resume)

    def resume(self, pane):
        self.change(pane, "working")
        self.later(pane, 0.3, self.finish)

    def block(self, pane):
        self.panes[pane]["text"] += "\n Allow this command? (y/n)\n"
        self.change(pane, "blocked")

    def finish(self, pane):
        state = self.panes.get(pane)
        if not state:
            return
        text = f"Done: {state['task']}"
        if state["queue"]:
            text += " | steered: " + "; ".join(state["queue"])
            state["queue"] = []
        failed = "fail" in state["task"]
        self.record(pane, text, "error" if failed else "stop")
        state["text"] += f"\n {text}\n" + FOOTER
        state["timer"] = None
        self.change(pane, "idle")

    def command_done(self, pane):
        state = self.panes.get(pane)
        if state:
            state["text"] += f"out: {state['busy']}\nshell % "
            state["busy"], state["timer"] = None, None

    # ---- protocol ----

    async def serve(self, reader, writer):
        try:
            request = json.loads(await reader.readline())
            method, params = request["method"], request.get("params") or {}
            self.calls.append((method, params))
            handler = getattr(self, "on_" + method.replace(".", "_"))
            # A client that hangs up ends its request, as a long wait would
            # otherwise keep the server open.
            work = asyncio.ensure_future(handler(params))
            gone = asyncio.ensure_future(reader.read())
            self.open.update((work, gone))
            try:
                await asyncio.wait({work, gone}, return_when=asyncio.FIRST_COMPLETED)
                if not work.done():
                    return
                try:
                    reply = {"id": request["id"], "result": work.result()}
                except Fail as exc:
                    error = {"code": exc.code, "message": exc.message}
                    reply = {"id": request["id"], "error": error}
                writer.write(json.dumps(reply).encode() + b"\n")
                await writer.drain()
            finally:
                work.cancel()
                gone.cancel()
                self.open.difference_update((work, gone))
        except (ConnectionError, ValueError, asyncio.CancelledError):
            pass
        finally:
            writer.close()

    async def on_ping(self, _):
        return {"type": "pong", "version": "0.9.0"}

    async def on_integration_list(self, _):
        return {
            "integrations": [
                {"target": "pi", "state": self.pi_integration},
                {"target": "claude", "state": self.claude_integration},
                {"target": "codex", "state": "not_installed"},
            ]
        }

    async def on_workspace_list(self, _):
        return {
            "workspaces": [
                {"workspace_id": space, "label": label}
                for space, label in self.spaces.items()
            ]
        }

    async def on_workspace_create(self, params):
        space, pane = self.add_space(params.get("label"), params.get("cwd"))
        return {"workspace": {"workspace_id": space}, "root_pane": {"pane_id": pane}}

    async def on_workspace_close(self, params):
        space = params["workspace_id"]
        if space not in self.spaces:
            raise Fail("workspace_not_found", f"workspace {space} not found")
        for pane in [
            p for p, state in self.panes.items() if state["workspace_id"] == space
        ]:
            await self.on_pane_close({"pane_id": pane})
        return {"type": "ok"}

    async def on_pane_list(self, params):
        space = params.get("workspace_id")
        # Like herdr, in layout order and not in the order the panes were made.
        order = [p for tree in self.trees.values() for p in self.leaves(tree)]
        return {
            "panes": [
                {
                    "pane_id": pane,
                    "workspace_id": self.panes[pane]["workspace_id"],
                    "tab_id": f"{self.panes[pane]['workspace_id']}:t1",
                    "label": self.panes[pane]["label"],
                    "cwd": self.panes[pane]["cwd"],
                }
                for pane in order
                if space in (None, self.panes[pane]["workspace_id"])
            ]
        }

    async def on_pane_rename(self, params):
        self.pane(params["pane_id"])["label"] = params["label"]
        return {"type": "ok"}

    async def on_layout_export(self, params):
        space = params["tab_id"].split(":")[0]
        if space not in self.trees:
            raise Fail("tab_not_found", f"tab {params['tab_id']} not found")
        layout = {"workspace_id": space, "tab_id": params["tab_id"]}
        return {
            "type": "layout_export",
            "layout": {**layout, "root": self.trees[space]},
        }

    async def on_pane_split(self, params):
        target = self.pane(params["target_pane_id"])
        pane = self.add_pane(
            target["workspace_id"],
            params.get("cwd"),
            params["target_pane_id"],
            params.get("direction", "right"),
        )
        return {"pane": {"pane_id": pane}}

    async def on_pane_close(self, params):
        state = self.pane(params["pane_id"])
        if state["timer"]:
            state["timer"].cancel()
        del self.panes[params["pane_id"]]
        space = state["workspace_id"]
        self.remove(space, params["pane_id"])
        if not any(p["workspace_id"] == space for p in self.panes.values()):
            del self.spaces[space]  # closing the last pane closes the workspace
        return {"type": "ok"}

    async def on_pane_read(self, params):
        return {"read": {"text": self.pane(params["pane_id"])["text"]}}

    async def on_pane_get(self, params):
        state = self.pane(params["pane_id"])
        info = {"pane_id": params["pane_id"], "workspace_id": state["workspace_id"]}
        return {"pane": info | (self.info(params["pane_id"]) if state["agent"] else {})}

    def detect(self, pane):
        """herdr notices a pi that was started by hand: no name, never marked ready."""
        state = self.panes.get(pane)
        if state:
            agent = self.new_agent("pi")
            agent["ready"] = None
            agent["session"] = str(
                self.folder / f"typed-{pane.replace(':', '-')}.jsonl"
            )
            Path(agent["session"]).write_text('{"type": "session"}\n')
            state["agent"], state["busy"], state["timer"] = agent, None, None

    async def on_pane_send_input(self, params):
        state = self.pane(params["pane_id"])
        text = params.get("text", "")
        state["text"] += f"{text}\n"
        if text.split()[:1] == ["ipi"] and not state["agent"]:
            self.later(params["pane_id"], self.start_delay, self.detect)
            return {"type": "ok"}
        state["busy"] = text
        if "slow" not in text:
            self.later(params["pane_id"], 0.15, self.command_done)
        return {"type": "ok"}

    async def on_pane_process_info(self, params):
        state = self.pane(params["pane_id"])
        busy = state["busy"]
        return {
            "process_info": {
                "shell_pid": 100,
                "foreground_process_group_id": 200 if busy else 100,
                "foreground_processes": [{"cmdline": busy or "-zsh"}],
            }
        }

    async def on_pane_report_agent(self, params):
        state = self.pane(params["pane_id"])
        if not state["agent"]:
            state["agent"] = self.new_agent(params["agent"], status="unknown")
        self.change(params["pane_id"], params["state"])
        return {"type": "ok"}

    async def on_agent_list(self, _):
        return {"agents": [self.info(p) for p, s in self.panes.items() if s["agent"]]}

    async def on_agent_get(self, params):
        return {"agent": self.info(self.resolve(params["target"]))}

    async def on_agent_rename(self, params):
        pane = self.resolve(params["target"])
        self.claim(params["name"])
        self.panes[pane]["agent"]["name"] = params["name"]
        return {"agent": self.info(pane)}

    def claim(self, name):
        if any(s["agent"] and s["agent"]["name"] == name for s in self.panes.values()):
            raise Fail("agent_name_taken", f"agent name {name} is already used")

    async def on_agent_start(self, params):
        state = self.pane(params["pane_id"])
        if self.busy_starts:
            self.busy_starts -= 1
            raise Fail("agent_pane_busy", "pane is not an available shell")
        self.claim(params["name"])
        agent = self.new_agent(params["kind"], params["name"])
        agent["ready"] = False
        agent["session"] = str(self.folder / f"{params['name']}.jsonl")
        Path(agent["session"]).write_text('{"type": "session"}\n')
        state["agent"] = agent
        if "broken" not in params["name"]:
            loop = asyncio.get_running_loop()
            loop.call_later(self.start_delay, agent.update, {"ready": True})
        return {"agent": self.info(params["pane_id"]), "argv": params.get("args")}

    async def on_agent_prompt(self, params):
        pane = self.resolve(params["target"])
        state = self.panes[pane]
        agent = state["agent"]
        if agent["kind"] not in KNOWN:
            raise Fail("agent_not_ready", f"agent {pane} is not an active named agent")
        if agent["status"] == "blocked":
            raise Fail("agent_blocked", "agent is blocked")
        if agent["status"] == "working":
            state["queue"].append(params["text"])
        else:
            self.begin(pane, params["text"])
        return {"agent": self.info(pane)}

    async def on_agent_read(self, params):
        state = self.panes[self.resolve(params["target"])]
        working = state["agent"]["status"] == "working"
        if (
            working
            and state["agent"]["kind"] in KNOWN
            and params["source"] != "visible"
        ):
            # herdr refuses scrollback while a full-screen agent is working.
            raise Fail("agent_read_unavailable", "cannot read while working")
        return {"read": {"text": state["text"]}}

    async def on_pane_send_keys(self, params):
        pane = params["pane_id"]
        state = self.pane(pane)
        agent = state["agent"]
        for key in params["keys"]:
            if key not in KEYS:
                raise Fail("invalid_key", f"unsupported key {key}")
            if key == "esc" and agent["status"] == "working":
                state["timer"].cancel()
                state["timer"] = None
                state["text"] += "\n Operation aborted\n" + FOOTER
                self.change(pane, "idle")
            elif key == "ctrl+c" and state["busy"]:
                state["text"] += "^C\nshell % "
                state["busy"] = None
            elif agent["status"] == "blocked":
                self.change(pane, "working")
                self.later(pane, 0.1, self.finish)
        return {"type": "ok"}

    async def on_agent_wait(self, params):
        deadline = asyncio.get_running_loop().time() + params["timeout_ms"] / 1000
        while True:
            pane = self.resolve(params["target"])
            if self.panes[pane]["agent"]["status"] in params["until"]:
                return {"agent": self.info(pane)}
            if asyncio.get_running_loop().time() > deadline:
                raise Fail("timeout", "timed out waiting for agent status")
            await asyncio.sleep(0.01)
