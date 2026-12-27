import json
from types import SimpleNamespace

import numpy as np
import pytest

from src.algorithm.evaluation.evaluation_config import EvaluationConfig
from src.algorithm.evaluation.evaluation_meta import evaluate_concatenated_response
from src.algorithm.template.detection.bubbles_threshold.interpretation_drawing import (
    BubblesFieldInterpretationDrawing,
)
from src.algorithm.template.template import Template
from src.schemas.defaults import CONFIG_DEFAULTS
from src.tests.test_samples.sample1.boilerplate import TEMPLATE_BOILERPLATE
from src.utils.drawing import DrawingUtils


@pytest.mark.parametrize(
    ("response", "mode", "expected"),
    [
        ("AB", "standard", ("++", 1)),
        ("BA", "standard", ("--", -1)),
        ("A", "standard", ("-", -1)),
        ("", "standard", ("", 0)),
        # Both fields have five bubbles. A blank bonus answer earns points once.
        ("", "bonus", ("+" * 10, 3)),
        ("AB", "disabled", ("", 1)),
        ("AB", "ungraded", ("+", 1)),
    ],
)
def test_custom_label_verdicts(tmp_path, mocker, response, mode, expected) -> None:
    symbols, expected_score = expected
    template_path = tmp_path / "template.json"
    template_path.write_text(
        json.dumps(
            {
                **TEMPLATE_BOILERPLATE,
                "customLabels": {"pair": ["q1", "q2"]},
            }
        )
    )
    template = Template(template_path, CONFIG_DEFAULTS)
    evaluation_path = tmp_path / "evaluation.json"
    # Grade only the unrelated mark in q3 when the pair is absent from the key.
    question, answer = ("q3", "A") if mode == "ungraded" else ("pair", "AB")
    marking = {"correct": "1", "incorrect": "-1", "unmarked": "0"}
    if mode == "bonus":
        marking = {"correct": "3", "incorrect": "3", "unmarked": "3"}
    evaluation_path.write_text(
        json.dumps(
            {
                "source_type": "local",
                "options": {
                    "questions_in_order": [question],
                    "answers_in_order": [answer],
                },
                "marking_schemes": {"DEFAULT": marking},
                "outputs_configuration": {
                    "draw_question_verdicts": {"enabled": mode != "disabled"}
                },
            }
        )
    )
    config = EvaluationConfig(
        tmp_path, evaluation_path, template, CONFIG_DEFAULTS
    ).default_evaluation_config
    raw = dict.fromkeys(["q1", "q2", "q3", "q4", "q5"], "")
    raw.update(q1=response[:1], q2=response[1:], q3="A")
    score, meta = evaluate_concatenated_response(
        template.get_concatenated_omr_response(raw), config
    )

    draw_box = mocker.spy(DrawingUtils, "draw_box")
    draw_symbol = mocker.spy(DrawingUtils, "draw_symbol")
    image = np.full((400, 300, 3), 255, dtype=np.uint8)
    for field in template.all_fields:
        interpretation = SimpleNamespace(
            field=field,
            tuning_config=CONFIG_DEFAULTS,
            bubble_interpretations=[
                SimpleNamespace(
                    item_reference=bubble,
                    is_attempted=bubble.bubble_value == raw[field.field_label],
                )
                for bubble in field.scan_boxes
            ],
        )
        draw_box.reset_mock()
        BubblesFieldInterpretationDrawing(interpretation).draw_field_interpretation(
            image, "COLORED", meta, config
        )

        if field.custom_label == "pair":
            # An answer key for the pair cannot identify per-field outlines.
            boxes = [call.kwargs for call in draw_box.call_args_list]
            assert all(box["thickness_factor"] != 0 for box in boxes)
            if mode in {"disabled", "ungraded"}:
                assert sum(box["style"] == "BOX_FILLED" for box in boxes) == 1

    assert [call.args[1] for call in draw_symbol.call_args_list] == list(symbols)
    assert score == expected_score
    assert list(meta["questions_meta"]) == [question]
