#!/usr/bin/env bash
# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT
# Serve the Pyodide browser demo from the repo root (port 4173).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/pyodide"

BACKGROUND=0
if [[ "${1:-}" == "--background" ]]; then
  BACKGROUND=1
fi

if [[ ! -d node_modules ]]; then
  npm ci
fi

npm run demo:prepare

if [[ "$BACKGROUND" == "1" ]]; then
  nohup node serve_demo.mjs >/tmp/omr-pyodide-demo.log 2>&1 &
  echo $! >/tmp/omr-pyodide-demo.pid
  echo "Pyodide UI serving in background (pid $(cat /tmp/omr-pyodide-demo.pid))"
  echo "  → http://127.0.0.1:4173/pyodide/demo/"
  echo "  → runtime auto-loads; optional ?sample=<dir>&run=1"
else
  exec node serve_demo.mjs
fi
