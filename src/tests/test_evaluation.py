import pytest
from jsonschema import validate

from src.evaluation import AnswerMatcher, EvaluationConfig, SectionMarkingScheme
from src.schemas.evaluation_schema import EVALUATION_SCHEMA


def test_weighted_answer_matcher_accepts_float_scores():
    eval_json = {
        "source_type": "custom",
        "options": {
            "questions_in_order": ["q1"],
            "answers_in_order": [[["A", 0.5], ["B", 1.5], ["C", -0.25]]],
        },
        "marking_schemes": {
            "DEFAULT": {"correct": 1.0, "incorrect": -0.25, "unmarked": 0}
        },
    }
    validate(instance=eval_json, schema=EVALUATION_SCHEMA)

    scheme = SectionMarkingScheme(
        "DEFAULT", eval_json["marking_schemes"]["DEFAULT"], ""
    )
    matcher = AnswerMatcher(eval_json["options"]["answers_in_order"][0], scheme)

    assert matcher.answer_type == "multiple-correct-weighted"
    assert matcher.get_verdict_marking("A") == ("correct-A", 0.5)
    assert matcher.get_verdict_marking("B") == ("correct-B", 1.5)
    assert matcher.get_verdict_marking("C") == ("correct-C", -0.25)
    assert matcher.get_verdict_marking("D") == ("incorrect", -0.25)
    assert matcher.get_verdict_marking("") == ("unmarked", 0.0)


def test_weighted_answer_matcher_csv_float_scores():
    parsed = EvaluationConfig.parse_answer_column(
        "[['A', 0.5], ['B', 2], ['C', '3/2']]"
    )
    scheme = SectionMarkingScheme(
        "DEFAULT", {"correct": 1, "incorrect": 0, "unmarked": 0}, ""
    )
    matcher = AnswerMatcher(parsed, scheme)

    assert matcher.answer_type == "multiple-correct-weighted"
    assert matcher.get_verdict_marking("A") == ("correct-A", 0.5)
    assert matcher.get_verdict_marking("B") == ("correct-B", 2.0)
    assert matcher.get_verdict_marking("C") == ("correct-C", 1.5)


@pytest.mark.parametrize(
    "value,expected",
    [
        (1, True),
        (1.5, True),
        (-0.25, True),
        ("3/2", True),
        (True, False),
        (False, False),
        (None, False),
    ],
)
def test_is_a_marking_score(value, expected):
    assert AnswerMatcher.is_a_marking_score(value) is expected
