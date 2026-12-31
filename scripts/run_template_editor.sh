#!/usr/bin/env bash
# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT
# Start the production HTTP API (:8000) and Vite template editor (:5173).
# Usage: ./scripts/run_template_editor.sh [--background]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

BACKGROUND=0
if [[ "${1:-}" == "--background" ]]; then
  BACKGROUND=1
elif [[ -n "${1:-}" ]]; then
  echo "Usage: $0 [--background]" >&2
  exit 2
fi

LOG_DIR="${OMR_DEMO_LOG_DIR:-/tmp/omrchecker-demo}"
mkdir -p "$LOG_DIR"
# Reload picks up Python edits without a manual API restart. Set 0 to disable.
RELOAD="${OMR_DEMO_RELOAD:-1}"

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
  local seconds="${2:-45}"
  local i
  for ((i = 1; i <= seconds; i++)); do
    if curl -sf "$url" >/dev/null 2>&1; then
      return 0
    fi
    sleep 1
  done
  return 1
}

# A listening Vite process can still serve SPA HTML for /template/* after a
# config reload. Require JSON so the editor proxy is actually forwarding.
url_returns_json() {
  local url="$1"
  local headers content_type
  headers="$(curl -sf -D - -o /dev/null "$url" 2>/dev/null || true)"
  # Prefer grep/sed over awk IGNORECASE — container images often ship mawk.
  content_type="$(
    printf '%s\n' "$headers" |
      tr -d '\r' |
      grep -i '^Content-Type:' |
      head -n 1 |
      sed 's/^[Cc]ontent-[Tt]ype:[[:space:]]*//'
  )"
  [[ "$content_type" == application/json* ]]
}

editor_proxy_healthy() {
  url_returns_json "http://127.0.0.1:5173/template/editor-options"
}

wait_for_json_url() {
  local url="$1"
  local seconds="${2:-45}"
  local i
  for ((i = 1; i <= seconds; i++)); do
    if url_returns_json "$url"; then
      return 0
    fi
    sleep 1
  done
  return 1
}

start_background() {
  local log_file="$1"
  local pid_file="$2"
  shift 2

  if command -v setsid >/dev/null 2>&1; then
    nohup setsid "$@" >"$log_file" 2>&1 </dev/null &
  else
    nohup "$@" >"$log_file" 2>&1 </dev/null &
  fi
  echo $! >"$pid_file"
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
  if command -v fuser >/dev/null 2>&1; then
    fuser -k "${port}/tcp" >/dev/null 2>&1 || true
  elif command -v lsof >/dev/null 2>&1; then
    # shellcheck disable=SC2046
    kill $(lsof -ti ":${port}") 2>/dev/null || true
  fi
}

stop_service() {
  local name="$1"
  local port="$2"
  stop_pid_file "$LOG_DIR/${name}.pid"
  if port_listening "$port"; then
    kill_port_listeners "$port"
  fi
  local i
  for ((i = 1; i <= 30; i++)); do
    if ! port_listening "$port"; then
      return 0
    fi
    sleep 0.1
  done
  echo "Could not free port :${port} for ${name}" >&2
  return 1
}

api_command=(uv run uvicorn src.server.app:app --host 0.0.0.0 --port 8000)
if [[ "$RELOAD" != "0" ]]; then
  api_command+=(--reload)
fi

if [[ ! -x src/frontend/node_modules/.bin/vite ]]; then
  (cd src/frontend && npm ci)
fi

if port_listening 8000; then
  if curl -sf "http://127.0.0.1:8000/health" >/dev/null 2>&1; then
    echo "API already listening on :8000"
  else
    echo "API port :8000 is open but unhealthy; restarting"
    stop_service api 8000
  fi
fi

if ! port_listening 8000; then
  if [[ "$BACKGROUND" -eq 1 ]]; then
    start_background "$LOG_DIR/api.log" "$LOG_DIR/api.pid" \
      "${api_command[@]}"
  else
    "${api_command[@]}" &
    API_PID=$!
    trap 'kill "$API_PID" 2>/dev/null || true' EXIT
  fi
fi

if ! wait_for_url "http://127.0.0.1:8000/health" 45; then
  echo "API did not become healthy on :8000 (see $LOG_DIR/api.log)" >&2
  exit 1
fi
echo "API ready: http://127.0.0.1:8000/health"

if port_listening 5173; then
  if editor_proxy_healthy; then
    echo "Editor already listening on :5173 with a healthy API proxy"
  else
    echo "Editor port :5173 is open but /template/* is not JSON; restarting"
    stop_service editor 5173
  fi
fi

if ! port_listening 5173; then
  if [[ "$BACKGROUND" -eq 1 ]]; then
    start_background "$LOG_DIR/editor.log" "$LOG_DIR/editor.pid" \
      npm --prefix src/frontend run dev -- --host 0.0.0.0 --port 5173
  else
    cd src/frontend
    npm run dev -- --host 0.0.0.0 --port 5173
    exit 0
  fi
fi

if ! wait_for_url "http://127.0.0.1:5173/" 60; then
  echo "Editor did not start on :5173 (see $LOG_DIR/editor.log)" >&2
  exit 1
fi
if ! wait_for_json_url "http://127.0.0.1:5173/template/editor-options" 30; then
  echo "Editor proxy did not return JSON for /template/editor-options" >&2
  echo "See $LOG_DIR/editor.log and confirm the API is on :8000" >&2
  exit 1
fi
echo "Editor ready: http://127.0.0.1:5173/ (Load demo uses the bundled sample)"
if [[ "$BACKGROUND" -eq 1 ]]; then
  echo "Logs: $LOG_DIR/api.log  $LOG_DIR/editor.log"
fi
