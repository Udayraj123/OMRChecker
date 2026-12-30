#!/usr/bin/env bash
# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT
# Build + serve the factory3d React plant on :8765 (never :5173).
# Usage: ./scripts/run_factory3d_demo.sh [--background]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
APP="$ROOT/docs/v2/factory3d-app"
PORT=8765
LOG_DIR="${OMR_DEMO_LOG_DIR:-/tmp/omrchecker-demo}"
PID_FILE="${ROOT}/.factory3d-demo-server.txt"
LOG_FILE="$LOG_DIR/factory3d-8765.log"

BACKGROUND=0
if [[ "${1:-}" == "--background" ]]; then
  BACKGROUND=1
elif [[ -n "${1:-}" ]]; then
  echo "Usage: $0 [--background]" >&2
  exit 2
fi

port_listening() {
  local port="$1"
  if command -v ss >/dev/null 2>&1; then
    ss -ltn "sport = :${port}" 2>/dev/null | grep -q ":${port}"
  else
    (echo >/dev/tcp/127.0.0.1/"${port}") >/dev/null 2>&1
  fi
}

wait_for_url() {
  local url="$1"
  local seconds="${2:-90}"
  local i
  for ((i = 1; i <= seconds; i++)); do
    if curl -sf "$url" >/dev/null 2>&1; then
      return 0
    fi
    sleep 1
  done
  return 1
}

stop_pid_file() {
  local pid_file="$1"
  local pid
  if [[ ! -f "$pid_file" ]]; then
    return 0
  fi
  pid="$(tr -d '[:space:]' <"$pid_file" || true)"
  rm -f "$pid_file"
  if [[ -z "$pid" ]]; then
    return 0
  fi
  kill -- "-$pid" 2>/dev/null || kill "$pid" 2>/dev/null || true
  local i
  for ((i = 1; i <= 20; i++)); do
    if ! kill -0 "$pid" 2>/dev/null; then
      return 0
    fi
    sleep 0.1
  done
  kill -9 -- "-$pid" 2>/dev/null || kill -9 "$pid" 2>/dev/null || true
}

kill_port_listeners() {
  local port="$1"
  # Prefer matching vite preview on this port so we never touch :5173.
  pkill -f "vite preview --host 0.0.0.0 --port ${port}" 2>/dev/null || true
  pkill -f "npm run preview:${port}" 2>/dev/null || true
  if command -v fuser >/dev/null 2>&1; then
    fuser -k "${port}/tcp" >/dev/null 2>&1 || true
  elif command -v lsof >/dev/null 2>&1; then
    # shellcheck disable=SC2046
    kill $(lsof -ti ":${port}") 2>/dev/null || true
  fi
}

stop_factory3d() {
  stop_pid_file "$PID_FILE"
  if port_listening "$PORT"; then
    kill_port_listeners "$PORT"
  fi
  local i
  for ((i = 1; i <= 40; i++)); do
    if ! port_listening "$PORT"; then
      return 0
    fi
    sleep 0.25
  done
  echo "Could not free port :${PORT} for factory3d" >&2
  return 1
}

cd "$APP"
if [[ ! -d node_modules ]]; then
  npm ci
fi

# Fresh preview needs a dist/; reuse if present and recent enough is fine —
# always build so Codespaces get current tip sources.
npm run build

if port_listening "$PORT"; then
  if curl -sf "http://127.0.0.1:${PORT}/" >/dev/null 2>&1; then
    echo "factory3d already listening on :${PORT}"
    exit 0
  fi
  echo "Port :${PORT} is open but unhealthy; restarting factory3d"
  stop_factory3d
fi

mkdir -p "$LOG_DIR"

if [[ "$BACKGROUND" -eq 1 ]]; then
  if command -v setsid >/dev/null 2>&1; then
    nohup setsid npm run "preview:${PORT}" >"$LOG_FILE" 2>&1 </dev/null &
  else
    nohup npm run "preview:${PORT}" >"$LOG_FILE" 2>&1 </dev/null &
  fi
  echo $! >"$PID_FILE"
else
  exec npm run "preview:${PORT}"
fi

if ! wait_for_url "http://127.0.0.1:${PORT}/" 90; then
  echo "factory3d did not become ready on :${PORT} (see $LOG_FILE)" >&2
  exit 1
fi
echo "factory3d ready: http://127.0.0.1:${PORT}/"
echo "  (template editor stays on :5173; pyodide on :4173)"
echo "Logs: $LOG_FILE  pid $(tr -d '[:space:]' <"$PID_FILE")"
