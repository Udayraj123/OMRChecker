# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

import json
import shutil
import threading
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest

from src import entry as entry_module
from src.algorithm.evaluation.evaluation_config import EvaluationConfig
from src.algorithm.evaluation.evaluation_meta import evaluate_concatenated_response
from src.algorithm.template.template import Template
from src.tests.core.event_bay_stats import bay_occupancy_stats, load_ndjson_events
from src.tests.utils import run_entry_point
from src.utils.parsing import open_config_with_defaults

if TYPE_CHECKING:
    from src.core.processed_sheet import ProcessedSheet

SAMPLE_DIR = Path("samples/experimental/7-auto-rotate/conditional-sets")
EVALUATION_DIR = Path("samples/2-omr-marker")


def copy_sample_with_workers(destination: Path, worker_count: int) -> Path:
    shutil.copytree(SAMPLE_DIR, destination)
    config_path = destination / "config.json"
    config = json.loads(config_path.read_text())
    config["processing"] = {"max_parallel_workers": worker_count}
    config_path.write_text(json.dumps(config))
    return destination


def read_output_files(output_dir: Path, input_dir: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(output_dir)): path.read_bytes()
        .replace(str(output_dir).encode(), b"<out>")
        .replace(str(input_dir).encode(), b"<in>")
        for path in sorted(output_dir.rglob("*"))
        if path.is_file()
    }


def test_rendezvous_at_detect_overlaps_all_sheets(tmp_path) -> None:
    """Flag on: every sheet in the batch shares detect before any leaves for evaluate."""
    input_dir = copy_sample_with_workers(tmp_path / "rendezvous-detect", 4)
    config_path = input_dir / "config.json"
    config = json.loads(config_path.read_text())
    config.setdefault("outputs", {})
    config["outputs"]["save_run_events"] = True
    config["outputs"]["show_image_level"] = 0
    config["outputs"]["save_image_level"] = 0
    config.setdefault("processing", {})
    config["processing"]["rendezvous_at_detect"] = True
    config_path.write_text(json.dumps(config))
    output_root = tmp_path / "out-rendezvous"
    run_entry_point(input_dir, output_root)
    traces = list(output_root.rglob("run_events.ndjson"))
    assert traces, "expected run_events.ndjson"
    events = load_ndjson_events(traces[0])
    _detect_seq, _finished, _max_pp, max_detect, _max_inflight = bay_occupancy_stats(
        events
    )
    sheet_count = len(
        {
            str(event.get("sheet_id"))
            for event in events
            if event.get("kind") == "omr.file.process"
            and event.get("status") == "started"
            and event.get("sheet_id")
        }
    )
    assert sheet_count >= 2
    assert max_detect >= sheet_count


def test_parallel_run_events_interleave_sheet_progress(tmp_path) -> None:
    """All-live emit: sheets overlap on pp/detect before any file.process ends."""
    input_dir = copy_sample_with_workers(tmp_path / "parallel-events", 4)
    config_path = input_dir / "config.json"
    config = json.loads(config_path.read_text())
    config.setdefault("outputs", {})
    config["outputs"]["save_run_events"] = True
    config["outputs"]["show_image_level"] = 0
    config["outputs"]["save_image_level"] = 0
    config_path.write_text(json.dumps(config))
    output_root = tmp_path / "out-events"
    run_entry_point(input_dir, output_root)
    traces = list(output_root.rglob("run_events.ndjson"))
    assert traces, "expected run_events.ndjson"
    events = load_ndjson_events(traces[0])
    detect_seq, finished_seq, max_pp, max_detect, max_inflight = bay_occupancy_stats(
        events
    )
    assert len(detect_seq) >= 2
    assert any(
        detect_seq[sheet] < finished_seq[other]
        for sheet in detect_seq
        for other in finished_seq
        if sheet != other
    )
    assert max_inflight >= 2
    # Interpretation stays on detect; crop-heavy samples may overlap on pp.* first.
    assert max_detect >= 2 or max_pp >= 2


def test_parallel_run_matches_sequential_outputs(tmp_path, mocker) -> None:
    sequential_dir = copy_sample_with_workers(tmp_path / "sequential", 1)
    parallel_dir = copy_sample_with_workers(tmp_path / "parallel", 4)
    run_entry_point(sequential_dir, tmp_path / "out-sequential")

    worker_threads: set[int] = set()
    original_process = entry_module.process_sheet_with_template

    def record_thread(*args, **kwargs) -> ProcessedSheet:
        worker_threads.add(threading.get_ident())
        return original_process(*args, **kwargs)

    mocker.patch(
        "src.core.directory_runner.process_sheet_with_template",
        side_effect=record_thread,
    )
    run_entry_point(parallel_dir, tmp_path / "out-parallel")

    sequential_outputs = read_output_files(tmp_path / "out-sequential", sequential_dir)
    parallel_outputs = read_output_files(tmp_path / "out-parallel", parallel_dir)
    assert len(worker_threads) > 1
    assert threading.get_ident() not in worker_threads
    assert sorted(parallel_outputs) == sorted(sequential_outputs)
    assert parallel_outputs == sequential_outputs


def test_parallel_worker_error_propagates_in_input_order() -> None:
    first_result = cast("ProcessedSheet", object())

    def process_item(item_number: int, _path: Path) -> ProcessedSheet:
        if item_number == 2:
            msg = "worker failed"
            raise RuntimeError(msg)
        return first_result

    results = entry_module.process_in_input_order(
        process_item,
        [(1, Path("first.jpg")), (2, Path("second.jpg"))],
        worker_count=2,
    )

    assert next(results) is first_result
    with pytest.raises(RuntimeError, match="worker failed"):
        next(results)


def test_each_response_gets_its_own_evaluation_state() -> None:
    tuning_config = open_config_with_defaults(
        EVALUATION_DIR / "config.json", {"outputMode": "default", "debug": False}
    )
    template = Template(EVALUATION_DIR / "template.json", tuning_config)
    evaluation_config = EvaluationConfig(
        EVALUATION_DIR, EVALUATION_DIR / "evaluation.json", template, tuning_config
    )
    shared_set = evaluation_config.default_evaluation_config
    all_marked = dict.fromkeys(shared_set.questions_in_order, "C")
    all_unmarked = dict.fromkeys(shared_set.questions_in_order, "")

    first = evaluation_config.get_evaluation_config_for_response(all_marked, Path("a"))
    second = evaluation_config.get_evaluation_config_for_response(
        all_unmarked, Path("b")
    )
    evaluate_concatenated_response(all_marked, first)
    first_counts = dict(first.schema_verdict_counts)
    first_explanation = first.explanation
    evaluate_concatenated_response(all_unmarked, second)

    assert first is not second
    assert first.schema_verdict_counts == first_counts
    assert first.explanation is first_explanation
    assert first_counts["unmarked"] == 0
    assert second.schema_verdict_counts["unmarked"] == len(all_unmarked)
