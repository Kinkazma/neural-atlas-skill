#!/bin/sh
set -eu

: "${NEURAL_TOPOLOGY_LAB:?Neural Topology needs the configured local laboratory path}"
server_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
sdk_python="$NEURAL_TOPOLOGY_LAB/installation/mcp/.venv/bin/python"

if [ ! -x "$sdk_python" ]; then
    printf '%s\n' 'Neural Topology cannot find the configured local MCP runtime.' >&2
    exit 1
fi
exec "$sdk_python" -B "$server_dir/server.py"
