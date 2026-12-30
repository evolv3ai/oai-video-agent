set dotenv-load := true
set dotenv-override := true
# Windows has no sh of its own. This is the one Git for Windows installs.
set windows-shell := ['C:\Program Files\Git\bin\sh.exe', '-cu']

# Run GPT-Live on this Mac
mod agent 'just/agent'

# Watch a session in the display-only dashboard
mod dash 'just/dash'

# Deploy and run on a second Mac over SSH (MINI_HOST)
mod mini 'just/mini'

# Save speech and transcripts with ElevenLabs
mod speech 'just/speech'

# List command groups
default:
    @just --list

# Open the architecture animation (presented in vview when it is installed)
arch:
    f="{{ justfile_directory() }}/app_docs/architecture/live-agent-architecture.svg"; v="$HOME/.claude/skills/vview/scripts/vview.sh"; if [ -x "$v" ]; then "$v" --present "$f"; else open "$f"; fi

# Install locked dependencies
[windows]
install:
    cd apps/screen-agent && uv sync --locked --python 3.12

# Install locked dependencies
[macos]
install: agent::build
    swift build -c release --package-path apps/steer
    cd apps/screen-agent && uv sync --locked --python 3.12

# Run offline checks
check: agent::check dash::check
