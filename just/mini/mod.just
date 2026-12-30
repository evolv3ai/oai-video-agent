set positional-arguments
# Windows has no sh of its own. This is the one Git for Windows installs.
set windows-shell := ['C:\Program Files\Git\bin\sh.exe', '-cu']
set working-directory := "../.."

# List Mini commands
[default]
default:
    @just --list mini

# Sync code, install and test
deploy:
    bash just/mini/mini.sh deploy

# Transfer generated demo speech
prompts:
    bash just/mini/mini.sh prompts

# Run paid demo on the second Mac
demo expression="37+58":
    bash just/mini/mini.sh demo "$1"

# Retrieve Mini recordings and transcripts
fetch:
    bash just/mini/mini.sh fetch

# Ask about Mini screen via SSH (paid)
watch target="display":
    bash just/mini/mini.sh watch "$1"

# List visible Mini windows without titles
windows:
    bash just/mini/mini.sh windows

# Explain a Mini window once (paid)
explain target="calculator":
    printf '%s\n' /explain /quit | bash just/mini/mini.sh watch "$1"

# Read a fetched transcript offline
review run="latest":
    cd apps/screen-agent && uv run --locked python review.py "$1"
