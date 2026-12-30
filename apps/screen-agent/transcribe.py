import os
import sys
from pathlib import Path

import httpx


def transcribe(source: Path, output: Path):
    key = os.getenv("ELEVENLABS_API_KEY")
    if not key:
        raise SystemExit("ElevenLabs key missing")
    if source.resolve() == output.resolve():
        raise SystemExit("Choose a separate transcript file")
    with source.open("rb") as audio:
        response = httpx.post(
            "https://api.elevenlabs.io/v1/speech-to-text",
            headers={"xi-api-key": key},
            files={"file": (source.name, audio)},
            data={"model_id": "scribe_v2"},
            timeout=120,
        )
    response.raise_for_status()
    text = response.json()["text"].strip()
    if not text:
        raise SystemExit("No speech detected")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text + "\n", encoding="utf-8")
    print(output, text)


if __name__ == "__main__":
    transcribe(*map(Path, sys.argv[1:]))
