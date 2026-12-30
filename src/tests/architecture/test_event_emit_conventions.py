# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Convention gates for run-event emission (all-live, no deferred flush policy)."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

from src.core.run_log.emit_flags import should_emit_run_events
from src.core.run_log.trace import EventTrace, optional_span
from src.schemas.defaults import CONFIG_DEFAULTS

REPO = Path(__file__).resolve().parents[3]
SRC = REPO / "src"

# Removed dual-path live flush; do not reintroduce.
BANNED_EMIT_SYMBOLS = frozenset(
    {
        "DEFAULT_LIVE_MOTION_KINDS",
        "flush_motion_live",
        "get_deferred_events",
        "include_field_leaves",
        "_flush_buffered_non_motion",
        "_live_published",
        "_live_kinds",
    }
)


def _iter_python_files(root: Path) -> list[Path]:
    return sorted(
        path
        for path in root.rglob("*.py")
        if path.is_file() and "src/tests" not in path.as_posix()
    )


def test_banned_deferred_flush_symbols_absent_from_src() -> None:
    violations: list[str] = []
    for path in _iter_python_files(SRC):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            name: str | None = None
            if isinstance(node, ast.Name):
                name = node.id
            elif isinstance(node, ast.Attribute):
                name = node.attr
            elif isinstance(node, ast.keyword):
                name = node.arg
            if name in BANNED_EMIT_SYMBOLS:
                violations.append(f"{path.relative_to(REPO)}: {name}")
    assert not violations, "reintroduced deferred/live-flush symbols:\n" + "\n".join(
        violations
    )


def test_event_trace_create_for_directory_always_accepts_live_sink() -> None:
    source = (SRC / "core" / "run_log" / "trace.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    found = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "create_for_directory":
            found = True
            args = [arg.arg for arg in node.args.args + node.args.kwonlyargs]
            assert "live_sink" in args
            assert "flush_motion_live" not in args
    assert found


def test_interpretation_located_uses_collector_bay() -> None:
    """Plant collector mirrors TemplateFileRunner; evaluate stays scoring."""
    source = (SRC / "algorithm/template/detection/template_file_runner.py").read_text(
        encoding="utf-8"
    )
    assert 'junction": "collector_assembled"' in source
    assert 'bay": "collector", "junction": "collector_assembled"' in source
    assert 'bay": "detect", "junction": "collector_assembled"' not in source
    assert 'bay": "evaluate", "junction": "collector_assembled"' not in source
    assert 'bay": "interpret", "junction": "interpretation"' not in source
    assert 'bay": "answers", "junction": "answers_assembled"' not in source
    assert 'bay": "fields", "junction": "fields_assembled"' not in source


def test_template_file_runner_emits_track_located() -> None:
    """Kind-track plant hops are explicit located bays, not FE kind parsing."""
    source = (SRC / "algorithm/template/detection/file_run_trace.py").read_text(
        encoding="utf-8"
    )
    assert "def emit_split_copies(" in source
    assert "def emit_copy_advances(" in source
    assert "SPLIT_COPY_JUNCTION" in source
    assert "track_for_kind" in source


def test_optional_span_helper_exists() -> None:
    published: list[str] = []
    with optional_span(None, "omr.file.read_image"):
        published.append("body")
    assert published == ["body"]
    trace = EventTrace(sheet_id="a.jpg")
    with optional_span(trace, "omr.file.read_image"):
        pass
    kinds = [event["kind"] for event in trace.get_events()]
    assert kinds == ["omr.file.read_image", "omr.file.read_image"]


def test_open_span_emits_matching_started_and_finished() -> None:
    trace = EventTrace(sheet_id="a.jpg")
    with trace.open_span("omr.file.detection") as span_id:
        trace.add_instant_event(
            "omr.file.detection.bubbles_threshold",
            parent_id=span_id,
            field_id="q1",
        )
    by_span: dict[str, list[str]] = {}
    for event in trace.get_events():
        by_span.setdefault(str(event["span_id"]), []).append(str(event["status"]))
    assert by_span[span_id] == ["started", "finished"]


def test_config_default_includes_rendezvous_at_detect() -> None:
    assert CONFIG_DEFAULTS.processing.rendezvous_at_detect is False


def test_config_default_emit_run_events_off() -> None:
    assert CONFIG_DEFAULTS.outputs.emit_run_events is False
    assert CONFIG_DEFAULTS.outputs.save_run_events is False


def test_disabled_event_trace_records_nothing() -> None:
    """Central gate: call sites keep calling; enabled=False drops all appends."""
    assert (
        should_emit_run_events(
            SimpleNamespace(emit_run_events=False, save_run_events=False)
        )
        is False
    )
    assert (
        should_emit_run_events(
            SimpleNamespace(emit_run_events=False, save_run_events=True)
        )
        is True
    )
    assert (
        should_emit_run_events(
            SimpleNamespace(emit_run_events=True, save_run_events=False)
        )
        is True
    )

    quiet = EventTrace(sheet_id="a.jpg", enabled=False)
    with quiet.open_span("omr.file.read_image"):
        quiet.add_instant_event("omr.file.process.located", attrs={"bay": "ingress"})
    assert quiet.get_events() == []
