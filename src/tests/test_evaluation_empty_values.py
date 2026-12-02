import json

import cv2
import numpy as np
import pandas as pd
import pytest

from src.tests.utils import run_entry_point, setup_mocker_patches

# Made-up sheet: q1..3 are MCQs, q4 is a two digit integer (q4d1, q4d2)
MCQ_ORIGIN, INT_ORIGIN = (50, 50), (50, 250)
BUBBLE_SIZE, BUBBLES_GAP, LABELS_GAP = 20, 40, 50


def get_template(template_empty_val, mcq_empty_val, int_empty_val):
    common = {"bubblesGap": BUBBLES_GAP, "labelsGap": LABELS_GAP}
    template = {
        "pageDimensions": [500, 700],
        "bubbleDimensions": [BUBBLE_SIZE, BUBBLE_SIZE],
        "emptyValue": template_empty_val,
        "customLabels": {"q4": ["q4d1", "q4d2"]},
        "fieldBlocks": {
            "MCQ": {
                **common,
                "fieldType": "QTYPE_MCQ4",
                "origin": MCQ_ORIGIN,
                "fieldLabels": ["q1..3"],
            },
            "Integer": {
                **common,
                "fieldType": "QTYPE_INT",
                "origin": INT_ORIGIN,
                "fieldLabels": ["q4d1", "q4d2"],
            },
        },
    }
    if mcq_empty_val is not None:
        template["fieldBlocks"]["MCQ"]["emptyValue"] = mcq_empty_val
    if int_empty_val is not None:
        template["fieldBlocks"]["Integer"]["emptyValue"] = int_empty_val
    return template


def write_sheet(path, responses):
    image = np.full((700, 500), 255, dtype=np.uint8)

    def draw_bubble(x, y, is_marked):
        corners = (x, y), (x + BUBBLE_SIZE, y + BUBBLE_SIZE)
        cv2.rectangle(image, *corners, 0, -1 if is_marked else 1)

    for row, question in enumerate(["q1", "q2", "q3"]):
        for column, value in enumerate("ABCD"):
            draw_bubble(
                MCQ_ORIGIN[0] + column * BUBBLES_GAP,
                MCQ_ORIGIN[1] + row * LABELS_GAP,
                value in responses.get(question, ""),
            )
    digits = responses.get("q4", "  ")
    for column, digit in enumerate(digits):
        for value in range(10):
            draw_bubble(
                INT_ORIGIN[0] + column * LABELS_GAP,
                INT_ORIGIN[1] + value * BUBBLES_GAP,
                str(value) == digit,
            )
    cv2.imwrite(str(path), image)


def run_evaluation(mocker, tmp_path, template, evaluation, responses):
    setup_mocker_patches(mocker)
    input_dir, output_dir = tmp_path / "inputs", tmp_path / "outputs"
    input_dir.mkdir(exist_ok=True)
    (input_dir / "template.json").write_text(json.dumps(template))
    (input_dir / "evaluation.json").write_text(json.dumps(evaluation))
    write_sheet(input_dir / "sheet.png", responses)
    run_entry_point(str(input_dir), str(output_dir))

    (results_path,) = output_dir.rglob("Results_*.csv")
    results = pd.read_csv(results_path, dtype=str, keep_default_na=False)
    return results.set_index("file_id").loc["sheet.png"]


def get_evaluation(source_type, options):
    marking = {"correct": "1", "incorrect": "-0.25", "unmarked": "0"}
    return {
        "source_type": source_type,
        "options": options,
        "marking_schemes": {"DEFAULT": marking},
    }


@pytest.mark.parametrize(
    "template_empty_val, mcq_empty_val, int_empty_val, blank_mcq, blank_int",
    [
        ("", None, None, "", ""),
        ("-", None, None, "-", "--"),
        ("-", "", "", "", ""),
        ("", "NR", "X", "NR", "XX"),
    ],
)
@pytest.mark.parametrize(
    "q2_answer",
    ["B", ["B", "C"], [["B", 1], ["C", 2]]],
    ids=["standard", "multiple-correct", "multiple-correct-weighted"],
)
def test_blank_answers_are_unmarked(
    mocker,
    tmp_path,
    template_empty_val,
    mcq_empty_val,
    int_empty_val,
    blank_mcq,
    blank_int,
    q2_answer,
):
    result = run_evaluation(
        mocker,
        tmp_path,
        get_template(template_empty_val, mcq_empty_val, int_empty_val),
        get_evaluation(
            "custom",
            {
                "questions_in_order": ["q1..4"],
                "answers_in_order": ["A", q2_answer, "C", "12"],
            },
        ),
        # q1 is correct, q3 is incorrect, q2 and q4 are left blank
        {"q1": "A", "q3": "D"},
    )

    assert result[["q1", "q2", "q3", "q4"]].to_list() == [
        "A",
        blank_mcq,
        "D",
        blank_int,
    ]
    assert float(result["score"]) == 0.75


def test_blank_answers_in_answer_key_image_are_rejected(mocker, tmp_path):
    input_dir = tmp_path / "inputs"
    input_dir.mkdir()
    # q2 and q4 are left blank in the answer key
    write_sheet(input_dir / "key.png", {"q1": "A", "q3": "C"})

    with pytest.raises(Exception, match="Found empty answers in file"):
        run_evaluation(
            mocker,
            tmp_path,
            get_template("", "NR", "X"),
            get_evaluation(
                "csv",
                {
                    "answer_key_csv_path": "missing.csv",
                    "answer_key_image_path": "key.png",
                    "questions_in_order": ["q1..4"],
                },
            ),
            {"q1": "A"},
        )


def get_two_block_template(first_empty_val, second_empty_val):
    # Q1 is made up of q1 and q2, which belong to different field blocks
    blocks = [("First", "q1", first_empty_val), ("Second", "q2", second_empty_val)]
    return {
        "pageDimensions": [500, 700],
        "bubbleDimensions": [BUBBLE_SIZE, BUBBLE_SIZE],
        "customLabels": {"Q1": ["q1", "q2"]},
        "fieldBlocks": {
            name: {
                "fieldType": "QTYPE_MCQ4",
                "bubblesGap": BUBBLES_GAP,
                "labelsGap": LABELS_GAP,
                "origin": [MCQ_ORIGIN[0], MCQ_ORIGIN[1] + row * LABELS_GAP],
                "fieldLabels": [label],
                "emptyValue": empty_val,
            }
            for row, (name, label, empty_val) in enumerate(blocks)
        },
    }


@pytest.mark.parametrize(
    "answer_item",
    ["ABC", ["ABC", "D"], [["ABC", 1], ["D", 2]]],
    ids=["standard", "multiple-correct", "multiple-correct-weighted"],
)
def test_marked_fields_matching_joined_empty_values_are_scored(
    mocker, tmp_path, answer_item
):
    # "A" + "BC" is marked, the empty values are "AB" + "C"
    result = run_evaluation(
        mocker,
        tmp_path,
        get_two_block_template("AB", "C"),
        get_evaluation(
            "custom",
            {"questions_in_order": ["Q1"], "answers_in_order": [answer_item]},
        ),
        {"q1": "A", "q2": "BC"},
    )

    assert result["Q1"] == "ABC"
    assert float(result["score"]) == 1


def run_with_answer_key_image(mocker, tmp_path, template, responses):
    (tmp_path / "inputs").mkdir()
    write_sheet(tmp_path / "inputs" / "key.png", responses)
    options = {
        "answer_key_csv_path": "missing.csv",
        "answer_key_image_path": "key.png",
        "questions_in_order": ["Q1"],
    }
    evaluation = get_evaluation("csv", options)
    return run_evaluation(mocker, tmp_path, template, evaluation, responses)


@pytest.mark.parametrize(
    "empty_values, responses, answer",
    [
        # The empty value of q1 is marked in q2
        (("D", ""), {"q1": "A", "q2": "D"}, "AD"),
        # The empty value of q1 is part of a multi-marked answer in q1
        (("D", ""), {"q1": "AD", "q2": "B"}, "ADB"),
        # A field with "" as its empty value may be left blank, e.g. leading digits
        (("", ""), {"q2": "B"}, "B"),
    ],
)
def test_answer_key_image_with_marked_answers_is_accepted(
    mocker, tmp_path, empty_values, responses, answer
):
    result = run_with_answer_key_image(
        mocker, tmp_path, get_two_block_template(*empty_values), responses
    )

    assert result["Q1"] == answer
    assert float(result["score"]) == 1


@pytest.mark.parametrize(
    "empty_values, responses",
    [(("", "NR"), {"q1": "A"}), (("", ""), {})],
    ids=["one-field-blank", "all-fields-blank"],
)
def test_answer_key_image_with_blank_fields_is_rejected(
    mocker, tmp_path, empty_values, responses
):
    with pytest.raises(Exception, match="Found empty answers in file"):
        run_with_answer_key_image(
            mocker, tmp_path, get_two_block_template(*empty_values), responses
        )
