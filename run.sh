#!/usr/bin/env bash
# Start AsukaRVC Legacy with the preinstalled runtime in pkg/python.
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -x pkg/python/bin/python3 ]; then
    echo "The preinstalled runtime is missing."
    echo "Download the full package from the Releases page, not the source code."
    exit 1
fi
export PATH="$PWD/pkg/python/bin:$PATH"
export PYTHONNOUSERSITE=1
exec pkg/python/bin/python3 demo.py "$@"
