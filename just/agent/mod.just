set working-directory := "../../apps/screen-agent"
set positional-arguments
# Windows has no sh of its own. This is the one Git for Windows installs.
set windows-shell := ['C:\Program Files\Git\bin\sh.exe', '-cu']

# List commands for this computer
[default]
default:
    @just --list agent

# Build the macOS Calculator and screen stream helpers
[macos]
build:
    mkdir -p .data
    swiftc calculator.swift -o .data/calculator
    swiftc screen.swift -o .data/screen

# Test without connecting to paid services
check:
    uv run --locked python -m unittest discover -s tests -v

# Run paid Calculator demo
demo expression="37+58":
    uv run --locked python agent.py demo "$1"

# Share main display and microphone (paid)
talk seconds="300":
    uv run --locked python agent.py talk "$1"

# Speak or type about screen, run agents by voice in herdr or pi mode. Standby after 30 quiet seconds, --standby 0 turns it off (paid)
live target="display" minutes="120" agents="herdr" *options:
    t="$1"; m="$2"; a="$3"; shift 3; uv run --locked python agent.py live "$t" "$m" --agents "$a" "$@"

# Same as live, with voice-started agents booted by your ipi shell function (paid)
live-ipi target="display" minutes="120" *options:
    t="$1"; m="$2"; shift 2; uv run --locked python agent.py live "$t" "$m" --agents herdr --pi ipi "$@"

# Close voice-started agents in herdr and delete their scratch work, so names are free again
reset *options:
    uv run --locked python agent.py reset "$@"

# Ask typed questions about screen (paid)
watch target="display" agents="herdr":
    uv run --locked python agent.py watch "$1" --agents "$2"

# Explain one local window once (paid)
explain target="calculator":
    printf '%s\n' /explain /quit | uv run --locked python agent.py watch "$1"

# Read a local transcript offline
review run="latest":
    uv run --locked python review.py --local "$1"

# Open the Chrome that agents use, to sign in to sites for them (Windows)
browser url="about:blank":
    ../browser/browser --sign-in "$1"

# List connected monitors, such as display2, to pass to live, watch or explain (Windows)
monitors:
    uv run --locked python agent.py monitors

# List visible windows by application
windows:
    uv run --locked python agent.py windows
