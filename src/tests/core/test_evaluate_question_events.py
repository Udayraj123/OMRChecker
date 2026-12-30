# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Per-question evaluation events for the factory3d evaluate scoreboard."""

from __future__ import annotations

from pathlib import Path

from src.algorithm.evaluation.evaluation_config import EvaluationConfig
from src.algorithm.evaluation.evaluation_meta import (
    evaluate_concatenated_response,
    format_delta_label,
)
from src.algorithm.template.template import Template
from src.core.process_sheet import evaluate_sheet_response
from src.core.run_log.kinds import (
    KIND_FILE_EVALUATION_QUESTION_SCORED,
    KIND_FILE_EVALUATION_SCORE_CALCULATION,
)
from src.core.run_log.trace import EventTrace
from src.tests.typed_access import as_dict
from src.utils.parsing import open_config_with_defaults

EVALUATION_DIR = Path("samples/3-answer-key/bonus-marking")


def _template_and_evaluation() -> tuple[Template, EvaluationConfig]:
    tuning_config = open_config_with_defaults(
        EVALUATION_DIR / "config.json", {"outputMode": "default", "debug": False}
    )
    template = Template(EVALUATION_DIR / "template.json", tuning_config)
    evaluation = EvaluationConfig(
        EVALUATION_DIR, EVALUATION_DIR / "evaluation.json", template, tuning_config
    )
    return template, evaluation


def test_evaluate_emits_question_scored_with_delta_and_sections() -> None:
    _template, evaluation = _template_and_evaluation()
    config_for = evaluation.default_evaluation_config
    response = dict.fromkeys(config_for.questions_in_order, "")
    trace = EventTrace(sheet_id="sheet.jpg", enabled=True)
    score, meta = evaluate_concatenated_response(
        response, config_for, event_trace=trace, parent_id=None
    )
    assert meta is not None
    events = [
        event
        for event in trace.get_events()
        if event["kind"] == KIND_FILE_EVALUATION_QUESTION_SCORED
    ]
    assert len(events) == len(config_for.questions_in_order)
    first = as_dict(events[0]["attrs"])
    assert first["question"]
    assert "delta" in first
    assert "score" in first
    assert first["verdict"] == "unmarked"
    assert first["section"]
    assert first["index"] == 0
    assert first["delta_label"] == format_delta_label(
        question=str(first["question"]),
        marked_answer=str(first["marked"]),
        correct_answer=str(first["answer"]),
        delta=float(first["delta"]),
    )
    assert isinstance(first.get("verdict_counts"), dict)
    assert first["verdict_counts"].get("unmarked") == 1
    assert isinstance(score, (int, float))
    assert isinstance(meta["section_scores"], list)
    assert meta["section_scores"]


def test_evaluate_sheet_response_score_attrs_include_verdict_counts() -> None:
    _template, evaluation = _template_and_evaluation()
    config_for = evaluation.default_evaluation_config
    response = dict.fromkeys(config_for.questions_in_order, "")
    trace = EventTrace(sheet_id="sheet.jpg", enabled=True)
    score, meta, _cfg = evaluate_sheet_response(
        evaluation,
        response,
        EVALUATION_DIR / "sheet.jpg",
        event_trace=trace,
    )
    assert score is not None
    assert meta is not None
    scored = [
        event
        for event in trace.get_events()
        if event["kind"] == KIND_FILE_EVALUATION_QUESTION_SCORED
    ]
    assert scored
    finished_score = [
        event
        for event in trace.get_events()
        if event["kind"] == KIND_FILE_EVALUATION_SCORE_CALCULATION
        and event["status"] == "finished"
    ]
    assert finished_score
    attrs = as_dict(finished_score[0]["attrs"])
    assert attrs.get("question_count") == len(scored)
    assert isinstance(attrs.get("verdict_counts"), dict)
    assert attrs["verdict_counts"].get("unmarked") == len(scored)
    assert isinstance(attrs.get("section_scores"), list)
