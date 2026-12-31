# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

import json
import re

import pandas as pd

from src.utils.exceptions import InputConfigurationError
from src.utils.image import ImageUtils
from src.utils.logger import logger
from src.utils.parsing import parse_fields
from src.utils.sheet_context import SheetContext


def parse_questions_in_order(questions_in_order):
    return parse_fields("questions_in_order", questions_in_order)


def parse_answer_column(answer_column):
    # Remove all whitespaces
    answer_column = answer_column.replace(" ", "")
    if answer_column[0] == "[":
        # multiple-correct-weighted or multiple-correct; JSON, so the TypeScript port parses it too
        return json.loads(answer_column)
    if "," in answer_column:
        # multiple-correct
        return answer_column.split(",")
    # single-correct
    return answer_column


def read_local_answer_key(options) -> tuple[list, list]:
    questions_in_order = parse_questions_in_order(options["questions_in_order"])
    return questions_in_order, options["answers_in_order"]


def build_local_evaluation_mapping(
    *,
    questions_in_order: list[str],
    answers_in_order: list,
    marking_schemes: dict,
    outputs_configuration: dict | None = None,
) -> dict:
    """Build a canonical local evaluation mapping from a resolved answer key."""
    return {
        "source_type": "local",
        "options": {
            "questions_in_order": list(questions_in_order),
            "answers_in_order": list(answers_in_order),
        },
        "marking_schemes": marking_schemes,
        "outputs_configuration": (
            {} if outputs_configuration is None else outputs_configuration
        ),
    }


def local_answers_from_omr_response(
    concatenated_omr_response: dict,
    questions_in_order: list[str] | None,
    *,
    empty_value: str,
    source_label: str = "response",
) -> tuple[list[str], list]:
    """Normalize a sheet response into local questions_in_order / answers_in_order."""
    empty_answer_regex = rf"{re.escape(empty_value)}+" if empty_value != "" else r"^$"

    if questions_in_order is not None:
        empty_answered_questions = [
            question
            for question in questions_in_order
            if re.search(empty_answer_regex, concatenated_omr_response[question])
        ]
        if len(empty_answered_questions) > 0:
            logger.error(
                f"Found empty answers for the questions: {empty_answered_questions}, empty value used: '{empty_value}'"
            )
            msg = (
                f"Found empty answers in {source_label}. "
                "Please check your template again in the --setLayout mode."
            )
            raise InputConfigurationError(msg)
        ordered_questions = list(questions_in_order)
    else:
        logger.warning(
            "questions_in_order not provided, proceeding to use non-empty values as answer key"
        )
        ordered_questions = sorted(
            question
            for (question, answer) in concatenated_omr_response.items()
            if not re.search(empty_answer_regex, answer)
        )
    answers_in_order = [
        concatenated_omr_response[question] for question in ordered_questions
    ]
    return ordered_questions, answers_in_order


def read_csv_answer_key(csv_path) -> tuple[list, list]:
    # TODO: validate each (question, answer) row
    answer_key = pd.read_csv(
        csv_path,
        header=None,
        names=["question", "answer"],
        converters={
            "question": lambda question: question.strip(),
            "answer": parse_answer_column,
        },
    )
    return answer_key["question"].to_list(), answer_key["answer"].to_list()


def read_image_answer_key(
    image_path, options, template, tuning_config
) -> tuple[list, list]:
    logger.info(f"Attempting to generate answer key from image: '{image_path}'")
    gray_image, colored_image = ImageUtils.read_image_util(image_path, tuning_config)
    (
        gray_image,
        colored_image,
        template,
    ) = template.apply_preprocessors(
        SheetContext.create_for_file(image_path, tuning_config),
        gray_image,
        colored_image,
    )
    if gray_image is None:
        msg = f"Could not read answer key from image {image_path}"
        raise InputConfigurationError(msg)

    _, concatenated_omr_response = template.read_omr_response(
        gray_image, colored_image, image_path
    )

    questions_in_order = None
    if "questions_in_order" in options:
        questions_in_order = parse_questions_in_order(options["questions_in_order"])
    # TODO: save the CSV
    return local_answers_from_omr_response(
        concatenated_omr_response,
        questions_in_order,
        empty_value=template.global_empty_val,
        source_label=f"file '{image_path}'",
    )


def read_csv_or_image_answer_key(curr_dir, options, tuning_config, template):
    """Returns (questions, answers, answer key image path or None if the csv was used)."""
    csv_path = curr_dir.joinpath(options["answer_key_csv_path"])
    if csv_path.exists():
        return (*read_csv_answer_key(csv_path), None)

    logger.warning(f"Answer key csv does not exist at: '{csv_path}'.")
    answer_key_image_path = options.get("answer_key_image_path", None)
    if not answer_key_image_path:
        msg = f"Answer key csv not found at '{csv_path}' and answer key image not provided to generate the csv"
        raise FileNotFoundError(msg)

    image_path = curr_dir.joinpath(answer_key_image_path)
    if not image_path.exists():
        msg = f"Answer key image not found at '{image_path}'"
        raise FileNotFoundError(msg)
    questions_in_order, answers_in_order = read_image_answer_key(
        image_path, options, template, tuning_config
    )
    return questions_in_order, answers_in_order, image_path
