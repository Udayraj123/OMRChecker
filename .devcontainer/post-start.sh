#!/usr/bin/env bash
# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT
# Dev container / Codespaces post-start: hooks + hosted demo autostart.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  uv run pre-commit install --hook-type pre-commit --hook-type pre-push || true
else
  echo "Git metadata is outside the container mount; skipping hook installation."
fi

if [[ "${OMR_DEMO_AUTOSTART:-1}" == "0" ]]; then
  echo "OMR_DEMO_AUTOSTART=0 — skip demo. Run ./scripts/run_template_editor.sh when ready."
  exit 0
fi

if ./scripts/run_template_editor.sh --background; then
  echo ""
  echo "Hosted demo (this Codespace / container only; bundled Load demo, no public uploads):"
  echo "  → open forwarded port 5173 (browser should open automatically)"
  echo "  → click Load demo, or process sheets: uv run main.py -i samples/1-mobile-camera -o outputs/demo"
  echo "  → disable next time: OMR_DEMO_AUTOSTART=0 in containerEnv"
  echo "  → API reloads on Python edits by default (OMR_DEMO_RELOAD=0 to disable)"
  echo "  → from the host: ./scripts/devcontainer_ready.sh"
else
  echo "Demo autostart failed; container is still usable. Try: ./scripts/run_template_editor.sh" >&2
  exit 1
fi
