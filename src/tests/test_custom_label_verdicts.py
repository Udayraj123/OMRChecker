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
    ("response", "symbols", "expected_score"),
    [("AB", "++", 1), ("BA", "--", -1), ("A", "-", -1), ("", "", 0)],
)
def test_custom_label_verdicts(
    tmp_path, mocker, response, symbols, expected_score
) -> None:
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
    evaluation_path.write_text(
        json.dumps(
            {
                "source_type": "local",
                "options": {"questions_in_order": ["pair"], "answers_in_order": ["AB"]},
                "marking_schemes": {
                    "DEFAULT": {"correct": "1", "incorrect": "-1", "unmarked": "0"}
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
        BubblesFieldInterpretationDrawing(interpretation).draw_field_interpretation(
            image, "COLORED", meta, config
        )

    assert [call.args[1] for call in draw_symbol.call_args_list] == list(symbols)
    # Matching a character anywhere in "AB" must not outline it in both fields.
    assert all(call.kwargs["thickness_factor"] != 0 for call in draw_box.call_args_list)
    assert score == expected_score
    assert list(meta["questions_meta"]) == ["pair"]
