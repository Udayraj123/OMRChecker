# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Charts the TS replay report written by ts/scripts/replay_report.mjs.

Usage:
    node ts/scripts/replay_report.mjs
    uv run python scripts/plot_ts_replay.py [report.json] [out.png]
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

mpl.use("Agg")

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT = REPO_ROOT / "outputs" / "ts-replay" / "replay_report.json"
DEFAULT_PNG = REPO_ROOT / "outputs" / "ts-replay" / "replay_report.png"


def plot_replay(report: dict, out_png: Path) -> None:
    outcomes = report["outcomes"]
    functions = sorted({item["function"] for item in outcomes})
    lane = {name: index for index, name in enumerate(functions)}

    totals: dict[str, int] = defaultdict(int)
    passes: dict[str, int] = defaultdict(int)
    latencies: dict[str, list[float]] = defaultdict(list)
    for item in outcomes:
        totals[item["function"]] += 1
        passes[item["function"]] += int(item["ok"])
        latencies[item["function"]].append(max(item["microseconds"], 1e-3))

    fig, (ax_bars, ax_time, ax_lat) = plt.subplots(
        3,
        1,
        figsize=(11, 4 + 0.55 * len(functions)),
        gridspec_kw={"height_ratios": [1.1, 1.6, 1.6]},
        constrained_layout=True,
    )
    fig.suptitle(
        f"TS replay vs CPython: {report['passed']}/{report['total']} exact "
        f"({report['failed']} mismatched), {report['generatedAt'][:19]}Z",
        fontsize=12,
    )

    y_positions = range(len(functions))
    ax_bars.barh(
        list(y_positions),
        [totals[name] for name in functions],
        color="#d9d9d9",
        label="recorded",
    )
    ax_bars.barh(
        list(y_positions),
        [passes[name] for name in functions],
        color="#2e9e4f",
        height=0.5,
        label="exact",
    )
    ax_bars.set_yticks(list(y_positions), functions, fontsize=8)
    ax_bars.set_xscale("log")
    ax_bars.set_xlabel("calls (log scale)")
    ax_bars.legend(loc="lower right", fontsize=8)
    ax_bars.set_title("Calls replayed per function", fontsize=10)

    for index, item in enumerate(outcomes):
        colour = "#2e9e4f" if item["ok"] else "#d62728"
        ax_time.scatter(
            index,
            lane[item["function"]],
            s=6,
            color=colour,
            marker="o" if item["ok"] else "x",
        )
    ax_time.set_yticks(list(y_positions), functions, fontsize=8)
    ax_time.set_xlabel("call index in replay order (fixtures concatenated)")
    ax_time.set_title("Replay timeline: green = exact, red = mismatch", fontsize=10)
    boundaries = []
    running = 0
    for fixture in dict.fromkeys(item["fixture"] for item in outcomes):
        running += sum(1 for item in outcomes if item["fixture"] == fixture)
        boundaries.append((running, fixture))
    for position, _fixture in boundaries[:-1]:
        ax_time.axvline(position, color="#888888", linewidth=0.6, linestyle="--")
    for position, fixture in boundaries:
        ax_time.annotate(
            fixture,
            (position, len(functions) - 0.4),
            fontsize=6,
            color="#555555",
            ha="right",
        )

    for index, name in enumerate(functions):
        values = latencies[name]
        ax_lat.scatter([index] * len(values), values, s=5, alpha=0.4, color="#1f77b4")
    ax_lat.set_yscale("log")
    ax_lat.set_xticks(list(y_positions), functions, rotation=20, ha="right", fontsize=8)
    ax_lat.set_ylabel("TS call time (us, log)")
    ax_lat.set_title("Per-call TS latency (includes timer overhead)", fontsize=10)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def main(argv: list[str]) -> int:
    report_path = Path(argv[1]) if len(argv) > 1 else DEFAULT_REPORT
    out_png = Path(argv[2]) if len(argv) > 2 else DEFAULT_PNG
    report = json.loads(report_path.read_text(encoding="utf-8"))
    plot_replay(report, out_png)
    print(out_png)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
