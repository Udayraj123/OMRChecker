import os
from pathlib import Path
from time import localtime, strftime

import pandas as pd
from freezegun import freeze_time

from src.evaluation import QuestionResponse
from src.logger import logger
from src.tests.test_samples.sample2.boilerplate import (
    CONFIG_BOILERPLATE,
    EVALUATION_BOILERPLATE,
    TEMPLATE_BOILERPLATE,
)
from src.tests.utils import (
    FROZEN_TIMESTAMP,
    generate_write_jsons_and_run,
    remove_file,
    run_entry_point,
    setup_mocker_patches,
)

with freeze_time(FROZEN_TIMESTAMP):
    TIME_NOW_HRS = strftime("%I%p", localtime())

CURRENT_DIR = Path("src/tests")
BASE_SAMPLE_PATH = CURRENT_DIR.joinpath("test_samples", "sample2")
BASE_RESULTS_CSV_PATH = os.path.join(
    "outputs", BASE_SAMPLE_PATH, "Results", f"Results_{TIME_NOW_HRS}.csv"
)
BASE_MULTIMARKED_CSV_PATH = os.path.join(
    "outputs", BASE_SAMPLE_PATH, "Manual", "MultiMarkedFiles.csv"
)


def run_sample(mocker, input_path):
    setup_mocker_patches(mocker)
    output_dir = os.path.join("outputs", input_path)
    run_entry_point(input_path, output_dir)


def extract_output_data(path):
    output_data = pd.read_csv(path, keep_default_na=False)
    return output_data


write_jsons_and_run = generate_write_jsons_and_run(
    run_sample,
    sample_path=BASE_SAMPLE_PATH,
    template_boilerplate=TEMPLATE_BOILERPLATE,
    config_boilerplate=CONFIG_BOILERPLATE,
)


def test_config_low_dimensions(mocker):
    def modify_config(config):
        config["dimensions"]["processing_height"] = 1000
        config["dimensions"]["processing_width"] = 1000

    exception = write_jsons_and_run(mocker, modify_config=modify_config)

    assert str(exception) == "No Error"


def test_different_bubble_dimensions(mocker):
    # Prevent appending to output csv:
    remove_file(BASE_RESULTS_CSV_PATH)
    remove_file(BASE_MULTIMARKED_CSV_PATH)

    exception = write_jsons_and_run(mocker)
    assert str(exception) == "No Error"
    original_output_data = extract_output_data(BASE_RESULTS_CSV_PATH)

    def modify_template(template):
        # Incorrect global bubble size
        template["bubbleDimensions"] = [5, 5]
        # Correct bubble size for MCQBlock1a1
        template["fieldBlocks"]["MCQBlock1a1"]["bubbleDimensions"] = [32, 32]
        # Incorrect bubble size for MCQBlock1a11
        template["fieldBlocks"]["MCQBlock1a11"]["bubbleDimensions"] = [10, 10]

    remove_file(BASE_RESULTS_CSV_PATH)
    remove_file(BASE_MULTIMARKED_CSV_PATH)
    exception = write_jsons_and_run(mocker, modify_template=modify_template)
    assert str(exception) == "No Error"

    results_output_data = extract_output_data(BASE_RESULTS_CSV_PATH)

    assert results_output_data.empty

    output_data = extract_output_data(BASE_MULTIMARKED_CSV_PATH)

    equal_columns = [f"q{i}" for i in range(1, 18)]
    assert (
        output_data[equal_columns].iloc[0].to_list()
        == original_output_data[equal_columns].iloc[0].to_list()
    )

    unequal_columns = [f"q{i}" for i in range(168, 185)]
    assert not (
        output_data[unequal_columns].iloc[0].to_list()
        == original_output_data[unequal_columns].iloc[0].to_list()
    )


write_jsons_and_run_evaluation = generate_write_jsons_and_run(
    run_sample,
    sample_path=BASE_SAMPLE_PATH,
    template_boilerplate=TEMPLATE_BOILERPLATE,
    config_boilerplate=CONFIG_BOILERPLATE,
    evaluation_boilerplate=EVALUATION_BOILERPLATE,
)


def run_with_field_block_empty_value(mocker, modify_evaluation):
    def modify_template(template):
        # The second block gets its own empty value and three questions of two fields.
        # On the sample sheet these read as "D-" (one field blank), "DB" and "--" (blank)
        template["fieldBlocks"]["MCQBlock1a11"]["emptyValue"] = "-"
        template["customLabels"] = {
            "q168_169": ["q168", "q169"],
            "q170_171": ["q170", "q171"],
            "q172_173": ["q172", "q173"],
        }

    def modify_config(config):
        # An answer key with answers like "DB" is rejected otherwise
        config["outputs"]["filter_out_multimarked_files"] = False

    remove_file(BASE_RESULTS_CSV_PATH)
    exception = write_jsons_and_run_evaluation(
        mocker,
        modify_template=modify_template,
        modify_config=modify_config,
        modify_evaluation=modify_evaluation,
    )
    return str(exception)


def get_score():
    return extract_output_data(BASE_RESULTS_CSV_PATH)["score"].iloc[0]


def test_field_block_empty_value_in_concatenated_answers(mocker):
    def modify_evaluation(evaluation):
        evaluation["options"] = {
            "questions_in_order": ["q168_169", "q170_171", "q172_173", "q174", "q175"],
            "answers_in_order": ["DB", "DB", "DB", "D", "D"],
        }

    assert run_with_field_block_empty_value(mocker, modify_evaluation) == "No Error"
    # "D-" is incorrect, "DB" and "D" are correct, the blank "--" and "-" are unmarked
    assert get_score() == -1 + 1 + 0 + 0 + 1


BONUS_FOR_ALL_MARKING = {"correct": "3", "incorrect": "3", "unmarked": "3"}
BONUS_ON_ATTEMPT_MARKING = {"correct": "3", "incorrect": "3", "unmarked": "0"}


def test_field_block_empty_value_in_bonus_sections(mocker):
    def run_with_bonus_marking(marking):
        def modify_evaluation(evaluation):
            evaluation["options"] = {
                "questions_in_order": ["q170_171", "q172_173", "q174"],
                "answers_in_order": ["DB", "DB", "D"],
            }
            evaluation["marking_schemes"]["BONUS_SECTION"] = {
                "questions": ["q172_173", "q174"],
                "marking": marking,
            }

        exception = run_with_field_block_empty_value(mocker, modify_evaluation)
        assert exception == "No Error"
        return get_score()

    # "DB" is correct. The blank "--" and "-" are unmarked, which gets the bonus
    # when it is for all, and nothing when it is only for an attempt
    assert run_with_bonus_marking(BONUS_FOR_ALL_MARKING) == 1 + 3 + 3
    assert run_with_bonus_marking(BONUS_ON_ATTEMPT_MARKING) == 1 + 0 + 0


def run_with_answer_key_image(mocker, questions_in_order, bonus_questions=None):
    def modify_evaluation(evaluation):
        # The sheet is its own answer key
        evaluation["source_type"] = "csv"
        evaluation["options"] = {
            "answer_key_csv_path": "answer_key.csv",
            "answer_key_image_path": "sample.jpg",
            "questions_in_order": questions_in_order,
        }
        if bonus_questions is not None:
            evaluation["marking_schemes"]["BONUS_SECTION"] = {
                "questions": bonus_questions,
                "marking": BONUS_FOR_ALL_MARKING,
            }

    return run_with_field_block_empty_value(mocker, modify_evaluation)


def test_field_block_empty_value_in_answer_key_image(mocker):
    assert run_with_answer_key_image(mocker, ["q170_171", "q175"]) == "No Error"
    assert get_score() == 2

    # Neither a blank answer nor an answer with a blank field can be an answer key
    log_error = mocker.spy(logger, "error")
    for question in ["q172_173", "q174", "q168_169"]:
        exception = run_with_answer_key_image(mocker, ["q170_171", question])
        assert exception.startswith("Found empty answers in file")
        log_error.assert_called_with(
            f"Found empty answers for questions: ['{question}'], empty values used: ['-']"
        )


def test_bonus_question_in_answer_key_image(mocker):
    # A marked answer is scored by the marking of its bonus section
    exception = run_with_answer_key_image(
        mocker, ["q170_171", "q175"], bonus_questions=["q175"]
    )
    assert exception == "No Error"
    assert get_score() == 1 + 3

    # A bonus for all does not make a blank answer an answer key
    exception = run_with_answer_key_image(
        mocker, ["q170_171", "q174"], bonus_questions=["q174"]
    )
    assert exception.startswith("Found empty answers in file")


def test_question_response_empty_values():
    def get_emptiness(marked_answer, field_empty_vals):
        question_response = QuestionResponse("q1_2", marked_answer, field_empty_vals)
        return question_response.is_empty, question_response.has_empty_field

    # A blank answer reads as the empty values of its fields, concatenated
    assert get_emptiness("--", ["-", "-"]) == (True, True)
    assert get_emptiness("D-", ["-", "-"]) == (False, True)
    assert get_emptiness("DB", ["-", "-"]) == (False, False)

    # Fields from blocks with different empty values
    assert get_emptiness("-_", ["-", "_"]) == (True, True)
    assert get_emptiness("D_", ["-", "_"]) == (False, True)

    # A blank field cannot be seen in an answer when its empty value is ""
    assert get_emptiness("", ["", ""]) == (True, True)
    assert get_emptiness("D", ["", ""]) == (False, False)
    assert get_emptiness("-", ["", "-"]) == (True, True)
