#!/usr/bin/env bash
# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT
# From the host: run the container post-start and verify the demo proxy.
# Usage: ./scripts/devcontainer_ready.sh [container-name]
set -euo pipefail

CONTAINER="${1:-${OMR_DEVCONTAINER_NAME:-omrchecker-devcontainer}}"
WORKDIR="${OMR_DEVCONTAINER_WORKDIR:-/workspaces/OMRChecker-v2-on-master}"

if ! command -v docker >/dev/null 2>&1; then
  echo "docker is required" >&2
  exit 1
fi
if ! docker inspect "$CONTAINER" >/dev/null 2>&1; then
  echo "Container '$CONTAINER' is not running" >&2
  exit 1
fi

echo "Running post-start in $CONTAINER ($WORKDIR)"
docker exec -u vscode -w "$WORKDIR" "$CONTAINER" bash .devcontainer/post-start.sh

echo "Checking host-forwarded ports"
curl -sf "http://127.0.0.1:8000/health" >/dev/null
content_type="$(
  curl -sf -D - -o /dev/null "http://127.0.0.1:5173/template/editor-options" |
    tr -d '\r' |
    grep -i '^Content-Type:' |
    head -n 1 |
    sed 's/^[Cc]ontent-[Tt]ype:[[:space:]]*//'
)"
if [[ "$content_type" != application/json* ]]; then
  echo "Editor proxy returned Content-Type='$content_type' (expected application/json)" >&2
  exit 1
fi

echo "Demo ready: API :8000, editor :5173 (proxy returns JSON)"
