"""Agent tools for the backend model. Two modes run them.

herdr (default): agents and terminals are panes in herdr. The tools read and
control them through herdr's socket API. See herdr_mode.py.

pi: each agent is a private `pi --mode rpc` process owned by this app. See
pi_mode.py.

Both mode modules export TOOLS, NAMES, check() and an Agents class with
call(name, args) and close().
"""

import importlib
import re
from pathlib import Path

import host

ROOT = Path(__file__).resolve().parents[2]
OPERATOR_PROMPT = (
    ROOT
    / "prompt_engineering"
    / "pi-operator"
    / ("system-prompt-windows.md" if host.WINDOWS else "system-prompt.md")
)
# What a pi agent can operate besides code, files and terminals: apps on macOS with the CLI in
# apps/steer, web pages on Windows with the one in apps/browser.
SKILL = ROOT / ".claude" / "skills" / ("browser" if host.WINDOWS else "steer")
SKILLS = ["--skill", str(SKILL)]
MODES = ("herdr", "pi")
LIMIT = 8  # agents started by voice and alive at once
FREE = ("idle", "done", "interrupted", "failed")  # statuses that can take new work


def limit_reached(agents):
    """What create_agent answers when every slot is in use: who can take the work
    instead, and that the others must be deleted first. agents is (name, status) pairs."""
    free = [name for name, status in agents if status in FREE]
    busy = [name for name, status in agents if status not in FREE]
    said = [
        f"Limit reached: all {LIMIT} voice-started agents are in use, so nothing was started."
    ]
    if free:
        said.append(f"Free for new work: {', '.join(free)}.")
    if busy:
        said.append(f"Busy: {', '.join(busy)}.")
    said.append(
        "Reuse a free agent with steer_agent, or delete agents with delete_agent first."
        if free
        else "None is free. Delete agents with delete_agent first, or wait for one to finish."
    )
    return " ".join(said)


def load(mode):
    """Return the module for a mode. Accepts herdr, herdr_mode, pi or pi_mode."""
    mode = str(mode).removesuffix("_mode")
    if mode not in MODES:
        raise ValueError(f"Unknown agent mode {mode!r}. Use herdr or pi.")
    return importlib.import_module(f"{mode}_mode")


def clip(text, size=300):
    text = " ".join(str(text or "").split())
    return text if len(text) <= size else text[: size - 3] + "..."


def slug(name):
    return re.sub(r"[^a-z0-9]+", "-", str(name or "").lower()).strip("-")[:24]


def tool(name, description, properties):
    return {
        "type": "function",
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        },
        "strict": True,
    }
