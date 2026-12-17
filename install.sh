#!/usr/bin/env bash
# Entry point for Linux and macOS. The real installer lives in pkg/.
exec "$(dirname "$0")/pkg/install.sh" "$@"
