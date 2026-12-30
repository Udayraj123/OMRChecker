# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import json
import socket
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

import pytest

from src.core.directory_runner import _metrics_listener, write_run_summary
from src.core.metrics.listener import serve_metrics
from src.core.metrics.registry import CONTENT_TYPE, RunMetrics
from src.tests.core.test_field_type_metrics import run_sample_with_outputs
from src.utils.runtime_profile import (
    RuntimeKind,
    capabilities_for,
    use_runtime_capabilities,
)

if TYPE_CHECKING:
    from pathlib import Path

# Shared with ts/src/app/run_metrics.test.ts: the same events must give the same text.
GOLDEN_TEXT = """# HELP omr_run_sheets_planned Sheets planned for the current run.
# TYPE omr_run_sheets_planned gauge
omr_run_sheets_planned 4
# HELP omr_run_active 1 while a directory run is in progress.
# TYPE omr_run_active gauge
omr_run_active 1
# HELP omr_sheets_in_flight Sheets being processed now.
# TYPE omr_sheets_in_flight gauge
omr_sheets_in_flight 1
# HELP omr_sheets_processed_total Sheets finished, by destination.
# TYPE omr_sheets_processed_total counter
omr_sheets_processed_total{destination="Results"} 1
omr_sheets_processed_total{destination="MultiMarked"} 1
omr_sheets_processed_total{destination="Errors"} 1
# HELP omr_sheet_duration_seconds Wall time to process one sheet.
# TYPE omr_sheet_duration_seconds histogram
omr_sheet_duration_seconds_bucket{le="0.05"} 1
omr_sheet_duration_seconds_bucket{le="0.1"} 1
omr_sheet_duration_seconds_bucket{le="0.25"} 1
omr_sheet_duration_seconds_bucket{le="0.5"} 2
omr_sheet_duration_seconds_bucket{le="1"} 2
omr_sheet_duration_seconds_bucket{le="2.5"} 2
omr_sheet_duration_seconds_bucket{le="5"} 2
omr_sheet_duration_seconds_bucket{le="10"} 2
omr_sheet_duration_seconds_bucket{le="+Inf"} 3
omr_sheet_duration_seconds_sum 12.530000
omr_sheet_duration_seconds_count 3
"""


def scripted_run() -> RunMetrics:
    metrics = RunMetrics()
    metrics.reset_run(4)
    for destination, seconds in [
        ("Results", 0.03),
        ("MultiMarked", 0.5),
        ("Errors", 12.0),
    ]:
        metrics.update_sheet_started()
        metrics.update_sheet_finished(destination, seconds)
    metrics.update_sheet_started()
    return metrics


def test_render_matches_the_shared_golden_text() -> None:
    assert scripted_run().render_prometheus() == GOLDEN_TEXT


def test_snapshot_is_plain_data_for_the_run_summary() -> None:
    assert scripted_run().get_snapshot() == {
        "sheets_planned": 4,
        "sheets_processed": {"Results": 1, "MultiMarked": 1, "Errors": 1},
        "in_flight": 1,
        "duration_seconds": {"sum": 12.53, "count": 3},
    }


def test_start_run_resets_counts_but_not_the_planned_total_of_an_old_run() -> None:
    metrics = scripted_run()
    metrics.reset_run(2)
    text = metrics.render_prometheus()
    assert "omr_run_sheets_planned 2\n" in text
    assert 'omr_sheets_processed_total{destination="Results"} 0\n' in text
    assert "omr_sheet_duration_seconds_count 0\n" in text


def test_concurrent_workers_count_every_sheet_once() -> None:
    metrics = RunMetrics()
    metrics.reset_run(400)

    def work(_index: int) -> None:
        metrics.update_sheet_started()
        metrics.update_sheet_finished("Results", 0.2)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(work, range(400)))
    snapshot = metrics.get_snapshot()
    assert snapshot["sheets_processed"] == {
        "Results": 400,
        "MultiMarked": 0,
        "Errors": 0,
    }
    assert "omr_sheets_in_flight 0\n" in metrics.render_prometheus()


def test_listener_serves_metrics_and_refuses_other_paths() -> None:
    metrics = scripted_run()
    with serve_metrics(0, metrics) as server:
        port = server.server_address[1]
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics") as response:
            assert response.headers["Content-Type"] == CONTENT_TYPE
            assert response.read().decode("utf-8") == GOLDEN_TEXT
        with pytest.raises(urllib.error.HTTPError) as refused:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/other")
        assert refused.value.code == 404
        refused.value.close()


def free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def test_metrics_listener_is_live_only_on_native_hosts() -> None:
    port = free_loopback_port()
    with (
        use_runtime_capabilities(capabilities_for(RuntimeKind.NATIVE)),
        _metrics_listener(port),
        urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics") as response,
    ):
        assert response.status == 200
    with (
        use_runtime_capabilities(capabilities_for(RuntimeKind.PYODIDE)),
        _metrics_listener(port),
        pytest.raises(urllib.error.URLError),
    ):
        urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=1)


def test_metrics_listener_stays_off_when_the_port_is_zero() -> None:
    with (
        use_runtime_capabilities(capabilities_for(RuntimeKind.NATIVE)),
        _metrics_listener(0),
    ):
        pass


def test_run_summary_file_is_written_from_the_registry(tmp_path: Path) -> None:
    write_run_summary(tmp_path, scripted_run().get_snapshot())
    written = json.loads((tmp_path / "run_summary.json").read_text(encoding="utf-8"))
    assert written == {
        "sheets_planned": 4,
        "sheets_processed": {"Results": 1, "MultiMarked": 1, "Errors": 1},
        "in_flight": 1,
        "duration_seconds": {"sum": 12.53, "count": 3},
    }


def test_folder_run_writes_run_summary_when_enabled(tmp_path: Path) -> None:
    output_dir = run_sample_with_outputs(tmp_path, {"save_run_summary": True})

    (summary_path,) = output_dir.rglob("run_summary.json")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    processed = summary["sheets_processed"]
    assert summary["sheets_planned"] == sum(processed.values())
    assert summary["duration_seconds"]["count"] == sum(processed.values())


def test_folder_run_writes_no_run_summary_by_default(tmp_path: Path) -> None:
    output_dir = run_sample_with_outputs(tmp_path, {})

    assert list(output_dir.rglob("run_summary.json")) == []


def test_folder_run_emits_field_op_counts_when_enabled(tmp_path: Path) -> None:
    output_dir = run_sample_with_outputs(tmp_path, {"emit_field_op_counts": True})

    (summary_path,) = output_dir.rglob("run_summary.json")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    counts = summary["field_op_counts"]
    assert counts["detect"] > 0
    assert counts["interpret"] > 0
    assert counts["reduce"] >= 1
    assert counts["analytics"] == 0


def test_folder_run_emits_field_duration_histogram_when_enabled(tmp_path: Path) -> None:
    output_dir = run_sample_with_outputs(
        tmp_path, {"emit_field_duration_histogram": True}
    )

    (summary_path,) = output_dir.rglob("run_summary.json")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    hist = summary["field_duration_histogram"]
    assert hist["detect"]["count"] > 0
    assert hist["interpret"]["count"] > 0
    assert hist["reduce"]["count"] >= 1
    assert hist["detect"]["sum"] > 0
    assert hist["interpret"]["sum"] > 0
    assert sum(hist["detect"]["buckets"].values()) == hist["detect"]["count"]
    assert hist["analytics"]["count"] == 0
