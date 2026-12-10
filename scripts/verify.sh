#!/bin/sh
# Checks to run before committing: tests with coverage, types, lint and format,
# and with a git ref argument, every sample's outputs and exit codes compared to that ref.
# Usage: scripts/verify.sh [baseline-ref]   (e.g. HEAD, or origin/master for the v1 baseline)
set -eu
cd "$(dirname "$0")/.."
baseline_ref="${1:-}"

uv run pytest --cov=src --cov-fail-under=70 -q
uv run pyright

uv run ruff check .
uv run ruff format --check .

if [ -n "$baseline_ref" ]; then
    work_dir=$(mktemp -d)
    trap 'git worktree remove --force "$work_dir/baseline"; rm -rf "$work_dir"' EXIT
    git worktree add -q --detach "$work_dir/baseline" "$baseline_ref"
    python_bin="$(pwd)/.venv/bin/python"
    # The comparison script comes from the working tree: older refs (such as origin/master) do not have it.
    compare_script="$(pwd)/scripts/compare_sample_outputs.py"
    (cd "$work_dir/baseline" && PYTHONPATH=. "$python_bin" "$compare_script" run "$work_dir/out-baseline" > "$work_dir/baseline.log" 2>&1) &
    PYTHONPATH=. "$python_bin" scripts/compare_sample_outputs.py run "$work_dir/out-working" > "$work_dir/working.log" 2>&1
    wait
    PYTHONPATH=. "$python_bin" scripts/compare_sample_outputs.py compare "$work_dir/out-baseline" "$work_dir/out-working"
fi
