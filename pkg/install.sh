#!/usr/bin/env bash
# AsukaRVC Legacy installer for Linux and macOS.
# Dependencies live in pkg/requirements.txt, so you never have to pass -r yourself.
# Usage (from the project root):  ./install.sh   or   pkg/install.sh
set -euo pipefail

cd "$(dirname "$0")/.."
PYTHON_VERSION="3.13"
REQUIREMENTS="pkg/requirements.txt"

if ! command -v uv >/dev/null 2>&1; then
    echo "uv is not installed. Install it first:"
    echo "  curl -LsSf https://astral.sh/uv/install.sh | sh"
    echo "Then run this script again."
    exit 1
fi

# uv downloads Python 3.13 automatically if it is not on this machine.
uv venv --python "$PYTHON_VERSION" .venv
uv pip install --python .venv/bin/python -r "$REQUIREMENTS"

echo
echo "Done. Activate the environment with:  source .venv/bin/activate"
echo "Then start the web UI with:           python demo.py"
