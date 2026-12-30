import asyncio
import json
import os
import time
import wave
from pathlib import Path

import av
import httpx
from aiortc import (
    RTCConfiguration,
    RTCPeerConnection,
    RTCRtpSender,
    RTCSessionDescription,
)
from aiortc.mediastreams import MediaStreamError

import host
from agents import clip, load
from console import Console
from media import FPS, RATE, Screen, Voice

# Prompts live in prompt_engineering/live-agent/ at the project root.
PROMPTS = Path(__file__).resolve().parents[2] / "prompt_engineering" / "live-agent"


def prompt(name):
    """A prompt file. The files name a Mac, so another computer's name replaces it."""
    text = (PROMPTS / f"{name}.md").read_text(encoding="utf-8").strip()
    return text.replace("this Mac", host.NAME)


def backend_prompt(mode):
    text = prompt(f"backend-prompt-{mode}-mode")
    return f"{text}\n{prompt('backend-windows')}" if host.WINDOWS else text


# Example tool. GPT-Live cannot call tools itself. It delegates to the backend
# model, the backend asks for the tool, and this app runs it (see Live.call).
NOTE_TOOL = {
    "type": "function",
    "name": "save_note",
    "description": (
        "Save a short note about what is on screen or what the person said. "
        "Use it when asked to note, record or remember something."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "text": {
                "type": "string",
                "description": "The note in one or two sentences.",
            }
        },
        "required": ["text"],
        "additionalProperties": False,
    },
    "strict": True,
}
NOTE_RETURNS = "{ saved: boolean; file: string }"
# Fields of a server event that say nothing to a reader.
PLUMBING = {
    "type",
    "event_id",
    "sequence_number",
    "output_index",
    "content_index",
    "item_id",
    "response_id",
    "delegation_id",
    "offset_ms",
}


def detail(event):
    """The part of a server event worth reading: what was added, said or asked for."""
    item, part = event.get("item"), event.get("part")
    if isinstance(item, dict):
        # function_call create_agent, or message assistant final_answer
        keys = ("type", "name", "role", "phase")
        return " ".join(str(item[k]) for k in keys if item.get(k))
    if isinstance(part, dict):
        return str(part.get("type") or "")
    if isinstance(event.get("response"), dict):
        response = event["response"]
        started = str(event.get("type")).endswith(".created")
        return str(response.get("model") or "") if started else ""
    plain = {
        key: value
        for key, value in event.items()
        if key not in PLUMBING and isinstance(value, (str, int, float)) and value != ""
    }
    return clip(", ".join(f"{k}={v}" for k, v in plain.items()), 400)


# The transcript events and who is speaking in each.
SPEAKERS = {
    "session.input_transcript.delta": "you",
    "session.output_transcript.delta": "gpt-live",
}


def session_config(mode="herdr", standby=0):
    """The session request. The agent mode picks the backend's prompt and tools.

    With standby set, GPT-Live waits for speech before it starts, and goes back to
    standby after that many seconds with no speech from either side. Standby is
    billed at $0.02 a minute instead of $0.07, and only microphone speech wakes it.
    """
    mode = mode.removesuffix("_mode")
    wake = (
        {"wake_policy": {"type": "speech"}, "idle_timeout_s": int(standby)}
        if standby
        else {}
    )
    return wake | {
        "model": "gpt-live-1.2",
        "instructions": prompt("system-prompt"),
        "delegation": {
            "type": "responses",
            "responses": {
                "model": "gpt-6.3-astra",
                "reasoning": {"effort": "low"},
                "instructions": backend_prompt(mode),
                # save_note plus the agent tools of the mode (see agents.py).
                "tools": [NOTE_TOOL, *load(mode).TOOLS],
                # One call at a time, so each result can be followed by response.create.
                "parallel_tool_calls": False,
            },
        },
    }


class Live:
    def __init__(self, grab, speaker=None, mode="herdr", info=None, standby=0, fps=FPS):
        self.mode = mode.removesuffix("_mode")
        self.config = session_config(self.mode, standby)
        self.standby, self.fps = standby, fps
        self.pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        self.events = self.pc.createDataChannel("oai-events")
        self.events.on("message", self.receive)
        self.ready = asyncio.Event()
        self.closing = False
        self.closed = asyncio.Event()
        self.failure = asyncio.get_running_loop().create_future()
        self.voice = Voice()
        self.screen = Screen(grab, self.fail)
        # Fewer frames fill GPT-Live's context window more slowly (see README).
        self.screen.interval = 1 / fps
        self.pc.addTrack(self.voice)
        video = self.pc.addTransceiver(self.screen, direction="sendonly")
        video.setCodecPreferences(
            [
                c
                for c in RTCRtpSender.getCapabilities("video").codecs
                if c.mimeType == "video/H264"
            ]
        )
        self.pc.on("track", self.track)
        self.pc.on("connectionstatechange", self.state)
        self.speaker = speaker
        self.output = ""
        self.last_word = 0
        self.audio_task = None
        self.start = time.monotonic()
        self.folder = Path(".data/runs") / time.strftime("%Y%m%d-%H%M%S")
        self.folder.mkdir(mode=0o700, parents=True)
        self.wav = wave.open(str(self.folder / "narration.wav"), "wb")
        self.wav.setparams((1, 2, RATE, 0, "NONE", ""))
        self.samples = 0
        agents = load(self.mode)
        self.agent_tools = agents.NAMES
        self.agents = agents.Agents(self.folder / "agents", self.agent_update)
        self.calls = set()
        # By delegation id: the text and tool names of the backend response in progress.
        self.wrote = {}
        self.updates = 0
        self.console = Console(RATE)
        self.console.tell(f"Recording {self.folder}", "setup")
        # First line of events.jsonl: what this session is, for the dashboard.
        backend = self.config["delegation"]["responses"]
        returns = {"save_note": NOTE_RETURNS} | agents.RETURNS
        self.note(
            "config",
            wall=time.time(),
            live_model=self.config["model"],
            backend_model=backend["model"],
            reasoning_effort=backend["reasoning"]["effort"],
            delegation=self.config["delegation"]["type"],
            agent_mode=self.mode,
            tools=[spec["name"] for spec in backend["tools"]],
            # Each backend tool with its parameters and what it returns, so the
            # dashboard can show the tools as function definitions.
            tool_specs=[
                {
                    "name": spec["name"],
                    "description": spec["description"],
                    "parameters": spec["parameters"],
                    "returns": returns.get(spec["name"]),
                }
                for spec in backend["tools"]
            ],
            types=agents.TYPES,
            rate=RATE,
            fps=self.fps,
            standby_seconds=self.standby or None,
            **{"target": None, "voice": False, "minutes": None} | (info or {}),
        )

    def note(self, event, **fields):
        """Write an event to events.jsonl without printing it."""
        record = dict(t=round(time.monotonic() - self.start, 3), event=event, **fields)
        with (self.folder / "events.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        return record

    def raw(self, kind, event):
        """Note a server event this app does not act on, with what it carried."""
        said = detail(event)
        self.note("raw", type=kind, **({"detail": said} if said else {}))

    def log(self, event, **fields):
        """Write the whole event to events.jsonl and a short line to the terminal."""
        record = self.note(event, **fields)
        if "delta" in fields:
            # Transcript text. The console collects it into sentences.
            self.console.speak(record["t"], SPEAKERS[event], fields["delta"])
        else:
            self.console.event(record)

    def fail(self, exc):
        if not self.failure.done():
            self.note("error", message=f"{type(exc).__name__}: {exc}")
            self.failure.set_result(exc)

    def state(self):
        if self.pc.connectionState == "failed":
            self.fail(RuntimeError("WebRTC failed"))

    def receive(self, msg):
        event = json.loads(msg)
        kind = event["type"]
        if kind == "session.started":
            self.log(kind, model=event["session"]["model"])
            self.ready.set()
        elif kind == "session.closed":
            self.log(kind, usage=event.get("usage"))
            self.closed.set()
            if not self.closing:
                self.fail(RuntimeError("The server ended the session"))
        elif kind == "error":
            self.fail(RuntimeError(str(event["error"])))
        elif kind in SPEAKERS:
            delta = event["delta"]
            if kind == "session.output_transcript.delta":
                self.output += delta
                self.last_word = time.monotonic()
            self.log(kind, delta=delta)
        elif kind in ("session.paused", "session.resumed"):
            # Standby started or ended. Standby is billed at the lower rate.
            self.log(kind)
            if kind == "session.resumed":
                self.ready.set()
        elif kind == "session.delegation.created":
            # GPT-Live handed a request to the backend model.
            self.log(kind, id=(event.get("delegation") or {}).get("id"))
        elif kind == "session.usage.updated":
            # Billed seconds and how full GPT-Live's context window is.
            ratio = (event.get("context_window") or {}).get("usage_ratio")
            self.note(kind, usage=event.get("usage"), context_ratio=ratio)
        elif kind == "response.event":
            inner = event["event"]
            source = event.get("delegation_id")
            if inner["type"] in ("response.done", "response.completed"):
                # The completed event carries no output. What the backend wrote and
                # which tools it asked for came in the items before it.
                wrote = self.wrote.pop(source, {})
                self.log(
                    inner["type"],
                    usage=inner["response"].get("usage"),
                    delegation=source,
                    text="\n".join(wrote.get("text", [])),
                    calls=wrote.get("calls", []),
                )
            elif (
                inner["type"] == "response.output_item.done"
                and inner["item"].get("type") == "function_call"
            ):
                wrote = self.wrote.setdefault(source, {"text": [], "calls": []})
                call = {k: inner["item"].get(k) for k in ("name", "arguments")}
                wrote["calls"].append(call)
                # Agent tools wait on herdr or a pi process, so run the call as a task.
                task = asyncio.create_task(self.call(inner["item"]))
                self.calls.add(task)
                task.add_done_callback(self.calls.discard)
            elif not inner["type"].endswith(".delta"):
                if inner["type"] == "response.output_item.done":
                    wrote = self.wrote.setdefault(source, {"text": [], "calls": []})
                    wrote["text"] += [
                        part["text"]
                        for part in inner["item"].get("content") or []
                        if part.get("type") == "output_text" and part.get("text")
                    ]
                self.raw(f"response.event:{inner['type']}", inner)
        else:
            # Every other server event, so the dashboard can count and show it.
            self.raw(kind, event)

    def save_note(self, text):
        stamp = round(time.monotonic() - self.start, 1)
        with (self.folder / "notes.md").open("a", encoding="utf-8") as f:
            print(f"- {stamp}s {text[:500]}", file=f)
        return {"saved": True, "file": "notes.md"}

    def agent_update(self, name, outcome, detail):
        # An agent finished, failed or needs input on its own. Tell GPT-Live so
        # it can say so without being asked. A null delegation_id marks general
        # context.
        detail = clip(detail, 600)
        content = f"Agent {name} {outcome}. {detail}".strip()
        self.log("agent_update", agent=name, status=outcome, text=detail)
        if self.closing or self.events.readyState != "open":
            return
        self.updates += 1
        self.events.send(
            json.dumps(
                {
                    "type": "session.commentary.append",
                    "event_id": f"agent_{self.updates}",
                    "delegation_id": None,
                    "content": content,
                }
            )
        )

    async def call(self, item):
        # The backend asked for a tool. Run it here, return the result, then
        # tell the backend to continue. To add a tool, register it in
        # delegation.responses.tools in SESSION and dispatch it below.
        name, call_id = item["name"], item["call_id"]
        began = time.monotonic()
        self.log("tool_call", call_id=call_id, name=name, arguments=item["arguments"])
        try:
            args = json.loads(item["arguments"] or "{}")
            if name == "save_note":
                result = self.save_note(**args)
            elif name in self.agent_tools:
                result = await self.agents.call(name, args)
            else:
                raise KeyError(name)
        except (LookupError, TypeError, ValueError, RuntimeError, OSError) as exc:
            result = {"error": f"{type(exc).__name__}: {exc}"}
        self.log(
            "tool",
            name=name,
            call_id=call_id,
            arguments=item["arguments"],
            result=result,
            ms=round((time.monotonic() - began) * 1000),
        )
        if self.closing or self.events.readyState != "open":
            return
        self.events.send(
            json.dumps(
                {
                    "type": "response.item.create",
                    "event_id": f"result_{call_id}",
                    "item": {
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": json.dumps(result),
                    },
                }
            )
        )
        self.events.send(
            json.dumps({"type": "response.create", "event_id": f"continue_{call_id}"})
        )

    def track(self, track):
        if track.kind == "audio":
            self.audio_task = asyncio.create_task(self.listen(track))

    async def listen(self, track):
        resampler = av.AudioResampler(format="s16", layout="mono", rate=RATE)
        try:
            while True:
                for frame in resampler.resample(await track.recv()):
                    pcm = bytes(frame.planes[0])[: frame.samples * 2]
                    self.wav.writeframesraw(pcm)
                    self.samples += frame.samples
                    if self.speaker:
                        await asyncio.to_thread(self.speaker.write, pcm)
        except MediaStreamError:
            if not self.closed.is_set():
                self.fail(RuntimeError("Audio ended"))
        except Exception as exc:
            self.fail(exc)

    async def connect(self):
        await self.pc.setLocalDescription(await self.pc.createOffer())
        body = {
            "session": self.config,
            "transport": {"type": "webrtc", "sdp": self.pc.localDescription.sdp},
        }
        async with httpx.AsyncClient(timeout=25) as client:
            response = await client.post(
                "https://api.openai.com/v1/live/sessions",
                headers={"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]},
                json=body,
            )
        if not response.is_success:
            error = response.json()["error"]
            raise RuntimeError(
                f"Live HTTP {response.status_code}: {error.get('code')} {error.get('param')}"
            )
        answer = response.json()["transport"]["sdp"]
        await self.pc.setRemoteDescription(
            RTCSessionDescription(sdp=answer, type="answer")
        )
        await asyncio.wait_for(self.ready.wait(), 20)
        if not any(
            t.kind == "video" and t.currentDirection == "sendonly"
            for t in self.pc.getTransceivers()
        ):
            raise RuntimeError("GPT-Live declined video")

    async def ask(self, name, audio=None):
        async with asyncio.timeout(90 if audio else 32):
            await asyncio.sleep(1.5)
            # Continuous narration can overlap a new question. Let it finish first.
            while time.monotonic() - self.last_word < 1.8:
                await asyncio.sleep(0.1)
            self.log("prompt", name=name, frames=self.screen.count)
            await self.voice.speak(audio or Path(".data/prompts") / f"{name}.mp3")
            # Exclude replies to a previous turn that arrived during playback.
            start = len(self.output)
            samples = self.samples
            sent = time.monotonic()
            while self.last_word < sent or time.monotonic() - self.last_word < 1.8:
                await asyncio.sleep(0.1)
            answer = self.output[start:].strip()
            if not answer or self.samples <= samples:
                raise RuntimeError("No spoken response")
            self.log("reply", text=answer, audio_samples=self.samples)
            return answer

    async def pulse(self):
        while True:
            await asyncio.sleep(5)
            self.note("stats", frames=self.screen.count, samples=self.samples)

    async def run(self, action):
        async def work():
            await self.connect()
            pulse = asyncio.create_task(self.pulse())
            try:
                await action(self)
            finally:
                pulse.cancel()

        task = asyncio.create_task(work())
        try:
            done, _ = await asyncio.wait(
                [task, self.failure], return_when=asyncio.FIRST_COMPLETED
            )
            if self.failure in done:
                raise self.failure.result()
            try:
                await task
            except Exception as exc:
                self.note("error", message=f"{type(exc).__name__}: {exc}")
                raise
        finally:
            self.closing = True
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            # Stop tool calls in flight. pi mode also stops its agents here.
            # herdr mode leaves its panes open and says which.
            for call in list(self.calls):
                call.cancel()
            await asyncio.gather(*self.calls, return_exceptions=True)
            if left := await self.agents.close():
                self.console.tell(left)
            try:
                if self.events.readyState == "open" and not self.closed.is_set():
                    self.events.send(json.dumps({"type": "session.close"}))
                    await asyncio.wait_for(self.closed.wait(), 15)
            finally:
                await self.pc.close()
                if self.audio_task:
                    self.audio_task.cancel()
                    await asyncio.gather(self.audio_task, return_exceptions=True)
                self.wav.close()
                self.log("stopped", frames=self.screen.count, samples=self.samples)
                self.console.close()
