"""Reconstruct both speakers from the event log without making any API calls."""

import argparse
import json
import re
from pathlib import Path

from console import utf8


def review(events):
    turns = []
    last = {}
    labels = {
        "session.input_transcript.delta": "User",
        "session.output_transcript.delta": "Live",
    }
    for e in events:
        kind, t = e["event"], e["t"]
        if kind in labels:
            who = labels[kind]
            # Both speakers can talk at once. Group each stream separately.
            if who not in last or t - last[who][0] > 1.8:
                turns.append([t, who, ""])
                last[who] = (t, turns[-1])
            line = last[who][1]
            if line[2].endswith((".", "!", "?")) and e["delta"][:1].isupper():
                line[2] += " "
            line[2] += e["delta"]
            last[who] = (t, line)
        elif kind == "problem":
            turns.append([t, "Test", e["expression"]])
        elif kind == "sending_enter" or kind == "verified":
            turns.append([t, "Test", kind.replace("_", " ")])
        elif kind == "session.closed":
            usage = e.get("usage") or {}
            turns.append(
                [t, "Usage", f"{usage.get('active_seconds', '?')} active seconds"]
            )
        elif kind == "stopped":
            turns.append([t, "End", f"{e['frames']} video frames"])
    return "\n".join(
        f"{t:7.2f}s  {who:5}  {msg.strip()}" for t, who, msg in turns if msg.strip()
    )


if __name__ == "__main__":
    utf8()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--local", action="store_true", help="Read sessions recorded on this computer"
    )
    parser.add_argument("run", nargs="?", default="latest")
    args = parser.parse_args()
    folder = Path(".data/runs" if args.local else ".data/mini")
    missing = (
        "No matching local session. Record one with just agent watch or just agent demo."
        if args.local
        else "Run just mini fetch to retrieve the session."
    )
    run = args.run
    if run == "latest":
        run = max((p.parent.name for p in folder.glob("*/events.jsonl")), default="")
        if not run:
            raise SystemExit(missing)
    if not re.fullmatch(r"[0-9]{8}-[0-9]{6}", run):
        raise SystemExit(
            "Use a session timestamp in YYYYMMDD-HHMMSS format, or latest."
        )
    log = folder / run / "events.jsonl"
    if not log.exists():
        raise SystemExit(missing)
    print(log)
    with log.open(encoding="utf-8") as f:
        print(review(json.loads(line) for line in f))
