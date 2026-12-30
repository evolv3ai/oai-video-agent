set positional-arguments
# Windows has no sh of its own. This is the one Git for Windows installs.
set windows-shell := ['C:\Program Files\Git\bin\sh.exe', '-cu']
set working-directory := "../.."

# List speech commands
[default]
default:
    @just --list speech

# Generate MP3 with ElevenLabs (paid)
tts text output:
    @test -n "${ELEVENLABS_API_KEY:-}" || { echo "ElevenLabs key missing" >&2; exit 1; }
    uv run --project apps/screen-agent --locked apps/screen-agent/speak.py "$1" "$2"

# Transcribe audio to text with ElevenLabs (paid)
stt input output:
    uv run --project apps/screen-agent --locked apps/screen-agent/transcribe.py "$1" "$2"

# Generate Calculator voice prompts (paid)
prompts:
    just speech tts "What app am I in? Keep watching and briefly narrate as I type." apps/screen-agent/.data/prompts/open.mp3
    just speech tts "Read the expression on screen and tell me the answer before I press Enter." apps/screen-agent/.data/prompts/solve.mp3
    just speech tts "I pressed Enter. What result do you see now?" apps/screen-agent/.data/prompts/result.mp3
