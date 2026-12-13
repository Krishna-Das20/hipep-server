#!/usr/bin/env bash
# Start the server: OpenAI + Anthropic API at http://127.0.0.1:8091 (change with --port).
# Arguments go to server.py, e.g.  scripts/run.sh --port 8080   or   scripts/run.sh --engine genai
# Startup tunes the GPU kernels for every prompt chunk size (about 5-6 min); /health returns 503 until it is done.
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/env.sh"
exec "$HIPEP_HOME/venv/bin/python" "$HERE/../server.py" "$@"
