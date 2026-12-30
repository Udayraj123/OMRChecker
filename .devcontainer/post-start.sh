#!/usr/bin/env bash
# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT
# Dev container / Codespaces post-start: hooks + hosted demos.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  uv run pre-commit install --hook-type pre-commit --hook-type pre-push || true
else
  echo "Git metadata is outside the container mount; skipping hook installation."
fi

start_template_editor=0
start_pyodide=0
start_factory3d=0
if [[ "${OMR_DEMO_AUTOSTART:-1}" != "0" ]]; then
  start_template_editor=1
fi
if [[ "${OMR_PYODIDE_DEMO:-1}" != "0" ]]; then
  start_pyodide=1
fi
# factory3d is separate from OMR_DEMO_AUTOSTART so template :5173 can stay on
# while the plant is toggled alone (default on for Codespaces).
if [[ "${OMR_FACTORY3D_DEMO:-1}" != "0" ]]; then
  start_factory3d=1
fi

if [[ "$start_template_editor" == "0" && "$start_pyodide" == "0" && "$start_factory3d" == "0" ]]; then
  echo "OMR_DEMO_AUTOSTART=0, OMR_PYODIDE_DEMO=0, OMR_FACTORY3D_DEMO=0 — skip demos."
  exit 0
fi

status=0

if [[ "$start_template_editor" == "1" ]]; then
  if ./scripts/run_template_editor.sh --background; then
    echo ""
    echo "Template editor (Codespace / container; bundled Load demo):"
    echo "  → open forwarded port 5173 (editor only — not factory3d)"
    echo "  → process sheets: uv run main.py -i samples/1-mobile-camera -o outputs/demo"
  else
    echo "Template editor autostart failed; container is still usable." >&2
    status=1
  fi
fi

if [[ "$start_pyodide" == "1" ]]; then
  if bash ./scripts/run_pyodide_demo.sh --background; then
    echo ""
    echo "Pyodide in the browser (real Python entry_point):"
    echo "  → open forwarded port 4173 → /pyodide/demo/"
    echo "  → runtime loads automatically; pick a sample or Open local folder"
    echo "  → disable next time: OMR_PYODIDE_DEMO=0 in containerEnv"
  else
    echo "Pyodide demo autostart failed; container is still usable." >&2
    status=1
  fi
fi

if [[ "$start_factory3d" == "1" ]]; then
  if bash ./scripts/run_factory3d_demo.sh --background; then
    echo ""
    echo "factory3d React plant:"
    echo "  → open forwarded port 8765 (plant only — not :5173)"
    echo "  → disable next time: OMR_FACTORY3D_DEMO=0 in containerEnv"
  else
    echo "factory3d autostart failed; container is still usable." >&2
    echo "  Manual: ./scripts/run_factory3d_demo.sh --background" >&2
    status=1
  fi
fi

exit "$status"
