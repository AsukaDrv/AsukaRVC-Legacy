#!/usr/bin/env bash
# Fast installer for Linux and macOS, using uv.
# Usage: ./install.sh
set -euo pipefail

cd "$(dirname "$0")"
PYTHON_VERSION="3.13"

if ! command -v uv >/dev/null 2>&1; then
    echo "uv is not installed. Install it first:"
    echo "  curl -LsSf https://astral.sh/uv/install.sh | sh"
    echo "Then run this script again."
    exit 1
fi

# uv downloads Python 3.13 automatically if it is not on this machine.
uv venv --python "$PYTHON_VERSION" .venv
uv pip install --python .venv/bin/python -r requirements.txt

echo
echo "Done. Activate the environment with:  source .venv/bin/activate"
