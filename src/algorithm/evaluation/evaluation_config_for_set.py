# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from copy import copy, deepcopy

from src.algorithm.evaluation.answer_key_sources import (
    read_csv_or_image_answer_key,
    read_local_answer_key,
)
from src.algorithm.evaluation.answer_matcher import AnswerMatcher
from src.algorithm.evaluation.scoring_explanation import ScoringExplanation
from src.algorithm.evaluation.section_marking_scheme import SectionMarkingScheme
from src.algorithm.evaluation.verdict_style import (
    get_verdict_symbol_and_colors,
    parse_verdict_colors,
)
from src.schemas.constants import (
    DEFAULT_SECTION_KEY,
    SCHEMA_VERDICTS_IN_ORDER,
    AnswerType,
    MarkingSchemeType,
)
from src.utils.exceptions import InputConfigurationError
from src.utils.logger import logger

FORMAT_STRING_ERRORS = (KeyError, IndexError, ValueError, AttributeError, TypeError)


class _FormatFieldMap(dict):
    """Missing format keys become empty strings (response fields optional)."""

    def __missing__(self, key: str) -> str:
        return ""


class EvaluationConfigForSet:
    """Parsed once per directory; each sheet is scored on get_copy_for_response()."""

    def __init__(  # noqa: PLR0913
        self,
        set_name,
        curr_dir,
        merged_evaluation_json,
        template,
        tuning_config,
        parent_evaluation_config=None,
    ) -> None:
        self.set_name = set_name
        (
            options,
            outputs_configuration,
            marking_schemes,
            source_type,
        ) = map(
            merged_evaluation_json.get,
            [
                "options",
                "outputs_configuration",
                "marking_schemes",
                "source_type",
            ],
        )
        self.get_evaluations_dir = template.get_evaluations_dir

        (
            self.draw_answers_summary,
            self.draw_detected_bubble_texts,
            self.draw_question_verdicts,
            self.draw_score,
            self.should_explain_scoring,
            self.should_export_explanation_csv,
        ) = map(
            outputs_configuration.get,
            [
                "draw_answers_summary",
                "draw_detected_bubble_texts",
                "draw_question_verdicts",
                "draw_score",
                "should_explain_scoring",
                "should_export_explanation_csv",
            ],
        )
        if self.draw_question_verdicts["enabled"]:
            (
                self.verdict_colors,
                self.verdict_symbol_colors,
                self.draw_answer_groups,
            ) = parse_verdict_colors(self.draw_question_verdicts)

        self.exclude_files = []

        self.has_custom_marking = False
        self.has_streak_marking = False
        self.allow_streak = False
        self.has_conditional_sets = parent_evaluation_config is not None

        # TODO: separate handlers for these two type
        if source_type == "local":
            # Assign self answers_in_order so that child configs can refer for merging
            local_questions_in_order, local_answers_in_order = read_local_answer_key(
                options
            )
        elif source_type in {"image_and_csv", "csv"}:
            (
                local_questions_in_order,
                local_answers_in_order,
                answer_key_image_path,
            ) = read_csv_or_image_answer_key(curr_dir, options, tuning_config, template)
            if answer_key_image_path is not None:
                self.exclude_files.append(answer_key_image_path)

        # Merge set's questions with parent questions(if any)
        (
            self.questions_in_order,
            self.answers_in_order,
        ) = self.merge_parsed_questions_and_schemes_with_parent(
            parent_evaluation_config, local_questions_in_order, local_answers_in_order
        )

        self.validate_questions()

        self.set_parsed_marking_schemes(
            marking_schemes, parent_evaluation_config, template
        )

        self.validate_marking_schemes()

        self.question_to_answer_matcher = self.parse_answers_and_map_questions()
        self.validate_answers(tuning_config)
        self.reset_evaluation()
        self.format_response_fields: dict[str, str] = {}
        self.validate_format_strings()

    def get_exclude_files(self):
        return self.exclude_files

    def get_copy_for_response(self) -> "EvaluationConfigForSet":
        response_config = copy(self)
        # One deepcopy call keeps answer matchers pointing at the copied schemes
        (
            response_config.default_marking_scheme,
            response_config.section_marking_schemes,
            response_config.question_to_scheme,
            response_config.question_to_answer_matcher,
        ) = deepcopy(
            (
                self.default_marking_scheme,
                self.section_marking_schemes,
                self.question_to_scheme,
                self.question_to_answer_matcher,
            )
        )
        response_config.reset_evaluation()
        response_config.format_response_fields = {}
        return response_config

    @staticmethod
    def merge_parsed_questions_and_schemes_with_parent(
        parent_evaluation_config, local_questions_in_order, local_answers_in_order
    ):
        if parent_evaluation_config is None:
            return local_questions_in_order, local_answers_in_order
        parent_questions_in_order, parent_answers_in_order = (
            parent_evaluation_config.questions_in_order,
            parent_evaluation_config.answers_in_order,
        )
        local_question_to_answer_item = dict(
            zip(local_questions_in_order, local_answers_in_order, strict=False)
        )

        merged_questions_in_order, merged_answers_in_order = [], []
        # Append existing questions from parent
        for parent_question, parent_answer_item in zip(
            parent_questions_in_order, parent_answers_in_order, strict=False
        ):
            merged_questions_in_order.append(parent_question)
            # override from child set if present
            if parent_question in local_question_to_answer_item:
                merged_answers_in_order.append(
                    local_question_to_answer_item[parent_question]
                )
            else:
                merged_answers_in_order.append(parent_answer_item)

        parent_questions_set = set(parent_questions_in_order)

        # Append new questions from child set at the end
        for question, answer_item in zip(
            local_questions_in_order, local_answers_in_order, strict=False
        ):
            if question not in parent_questions_set:
                merged_questions_in_order.append(question)
                merged_answers_in_order.append(answer_item)

        return merged_questions_in_order, merged_answers_in_order

    def validate_questions(self) -> None:
        questions_in_order, answers_in_order = (
            self.questions_in_order,
            self.answers_in_order,
        )

        len_questions_in_order, len_answers_in_order = (
            len(questions_in_order),
            len(answers_in_order),
        )
        if len_questions_in_order != len_answers_in_order:
            logger.critical(
                f"questions_in_order({len_questions_in_order}): {questions_in_order}\nanswers_in_order({len_answers_in_order}): {answers_in_order}"
            )
            msg = f"Unequal lengths for questions_in_order and answers_in_order ({len_questions_in_order} != {len_answers_in_order})"
            raise InputConfigurationError(msg)

    def set_parsed_marking_schemes(
        self, marking_schemes, parent_evaluation_config, template
    ) -> None:
        self.section_marking_schemes, self.question_to_scheme = {}, {}

        # Precedence to local marking schemes (Note: default scheme is compulsory)
        for section_key, section_scheme in marking_schemes.items():
            section_marking_scheme = SectionMarkingScheme(
                section_key, section_scheme, self.set_name, template.global_empty_val
            )
            if section_key == DEFAULT_SECTION_KEY:
                self.default_marking_scheme = section_marking_scheme
            else:
                self.section_marking_schemes[section_key] = section_marking_scheme
                for q in section_marking_scheme.questions:  # pyright: ignore[reportOptionalIterable]
                    self.question_to_scheme[q] = section_marking_scheme
                self.has_custom_marking = True

                if (
                    section_marking_scheme.marking_type
                    == MarkingSchemeType.VERDICT_LEVEL_STREAK
                ):
                    self.has_streak_marking = True

        if parent_evaluation_config is not None:
            self.update_marking_schemes_from_parent(parent_evaluation_config)

    def update_marking_schemes_from_parent(self, parent_evaluation_config) -> None:
        # Parse parents schemes to inject the question_to_scheme map
        parent_marking_schemes = parent_evaluation_config.section_marking_schemes
        # Loop over parent's custom marking schemes to map remaining questions if any
        for (
            parent_section_key,
            parent_section_marking_scheme,
        ) in parent_marking_schemes.items():
            # Skip the default marking scheme (as it won't have any questions)
            if parent_section_key == DEFAULT_SECTION_KEY:
                continue

            section_key = f"parent-{parent_section_key}"
            questions_subset = [
                question
                for question in parent_section_marking_scheme.questions
                if question not in self.question_to_scheme
            ]

            if len(questions_subset) == 0:
                continue

            # Override the custom marking flag
            self.has_custom_marking = True

            # Make a deepclone with updated questions array
            subset_marking_scheme = (
                # TODO: does deepcopy affect streak of SectionScheme
                parent_section_marking_scheme.copy_with_questions(questions_subset)
            )
            self.section_marking_schemes[section_key] = subset_marking_scheme

            if (
                subset_marking_scheme.marking_type
                == MarkingSchemeType.VERDICT_LEVEL_STREAK
            ):
                self.has_streak_marking = True

            for q in parent_section_marking_scheme.questions:
                self.question_to_scheme[q] = subset_marking_scheme

    def validate_marking_schemes(self) -> None:
        section_marking_schemes = self.section_marking_schemes
        section_questions = set()
        for section_key, section_scheme in section_marking_schemes.items():
            if section_key == DEFAULT_SECTION_KEY:
                continue
            current_set = set(section_scheme.questions)
            if not section_questions.isdisjoint(current_set):
                msg = f"Section '{section_key}' has overlapping question(s) with other sections locally"
                raise InputConfigurationError(msg)
            section_questions = section_questions.union(current_set)

        all_questions = set(self.questions_in_order)
        missing_questions = sorted(section_questions.difference(all_questions))
        if len(missing_questions) > 0:
            logger.critical(f"Missing answer key for: {missing_questions}")
            msg = "Some questions are missing in the answer key for the given marking scheme(s)"
            raise InputConfigurationError(msg)

    def parse_answers_and_map_questions(self):
        answers_in_order = self.answers_in_order
        question_to_answer_matcher = {}
        for question, answer_item in zip(
            self.questions_in_order, answers_in_order, strict=False
        ):
            section_marking_scheme = self.get_marking_scheme_for_question(question)
            answer_matcher = AnswerMatcher(answer_item, section_marking_scheme)
            question_to_answer_matcher[question] = answer_matcher
            if answer_matcher.answer_type == AnswerType.MULTIPLE_CORRECT_WEIGHTED:
                self.has_custom_marking = True
                if section_marking_scheme.section_key != DEFAULT_SECTION_KEY:
                    logger.warning(
                        f"The custom scheme '{section_marking_scheme}' contains the question '{question}' but the given answer weights will be used instead: f{answer_item}"
                    )
        return question_to_answer_matcher

    def get_marking_scheme_for_question(self, question):
        return self.question_to_scheme.get(question, self.default_marking_scheme)

    def validate_answers(self, tuning_config) -> None:  # noqa: C901
        answer_matcher_map, answers_in_order = (
            self.question_to_answer_matcher,
            self.answers_in_order,
        )
        if not tuning_config.outputs.filter_out_multimarked_files:
            return
        contains_multi_marked_answer = False
        for question, answer_item in zip(
            self.questions_in_order, answers_in_order, strict=False
        ):
            answer_type = answer_matcher_map[question].answer_type
            match answer_type:
                case AnswerType.STANDARD:
                    if len(answer_item) > 1:
                        contains_multi_marked_answer = True
                case AnswerType.MULTIPLE_CORRECT:
                    for single_answer in answer_item:
                        if len(single_answer) > 1:
                            contains_multi_marked_answer = True
                            break
                case AnswerType.MULTIPLE_CORRECT_WEIGHTED:
                    for single_answer, _answer_score in answer_item:
                        if len(single_answer) > 1:
                            contains_multi_marked_answer = True

            if contains_multi_marked_answer:
                msg = "Provided answer key contains multiple correct answer(s), but config.filter_out_multimarked_files is True. Scoring will get skipped."
                raise InputConfigurationError(msg)

    def validate_format_strings(self) -> None:
        # Response field names are sheet-dependent; missing keys format as "".
        answers_summary_format_string = self.draw_answers_summary[
            "answers_summary_format_string"
        ]
        try:
            answers_summary_format_string.format_map(
                _FormatFieldMap(self.schema_verdict_counts)
            )
        except FORMAT_STRING_ERRORS:
            msg = (
                "Invalid answers_summary_format_string="
                f"{answers_summary_format_string!r} "
                f"(verdicts {SCHEMA_VERDICTS_IN_ORDER} plus sheet response fields)"
            )
            raise InputConfigurationError(msg) from None

        score_format_string = self.draw_score["score_format_string"]
        try:
            score_format_string.format_map(_FormatFieldMap(score=0))
        except FORMAT_STRING_ERRORS:
            msg = (
                f"Invalid score_format_string={score_format_string!r} "
                "(use {score} and/or sheet response field names)"
            )
            raise InputConfigurationError(msg) from None

    # Public function: Externally called methods with higher abstraction level.
    def prepare_and_validate_omr_response(
        self, concatenated_omr_response, allow_streak=False
    ) -> None:
        self.allow_streak = allow_streak
        self.reset_evaluation()
        self.format_response_fields = {
            str(key): "" if value is None else str(value)
            for key, value in concatenated_omr_response.items()
        }

        omr_response_keys = set(concatenated_omr_response.keys())
        all_questions = set(self.questions_in_order)
        missing_questions = sorted(all_questions.difference(omr_response_keys))
        if len(missing_questions) > 0:
            logger.critical(
                f"Missing OMR response for: {missing_questions} in omr response keys: {omr_response_keys}"
            )
            msg = "Some question keys are missing in the OMR response for the given answer key"
            raise InputConfigurationError(msg)

        prefixed_omr_response_questions = {
            k for k in concatenated_omr_response if k.startswith("q")
        }
        missing_prefixed_questions = sorted(
            prefixed_omr_response_questions.difference(all_questions)
        )
        if len(missing_prefixed_questions) > 0:
            logger.warning(
                f"No answer given for potential questions in OMR response: {missing_prefixed_questions} ('q' prefix). You may rename the field in evaluation.json to avoid this warning."
            )

    # Public function
    def match_answer_for_question(
        self,
        current_score,
        question,
        marked_answer,
    ):
        answer_matcher = self.question_to_answer_matcher[question]
        (
            question_verdict,
            delta,
            current_streak,
            updated_streak,
        ) = answer_matcher.get_verdict_marking(marked_answer, self.allow_streak)
        question_schema_verdict = AnswerMatcher.get_schema_verdict(
            answer_matcher.answer_type, question_verdict, delta
        )
        self.schema_verdict_counts[question_schema_verdict] += 1

        if self.explanation is not None:
            self.explanation.append_question_row(
                answer_matcher,
                question,
                marked_answer,
                question_schema_verdict,
                question_verdict,
                delta,
                current_score,
                current_streak,
                updated_streak,
            )
        return delta, question_verdict, answer_matcher, question_schema_verdict

    def show_explanation(self) -> None:
        if self.should_explain_scoring and self.explanation is not None:
            self.explanation.show_table()

    def export_explanation_csv(self, file_path) -> None:
        if self.should_export_explanation_csv and self.explanation is not None:
            self.explanation.export_csv(
                self.get_evaluations_dir().joinpath(file_path.stem + ".csv")
            )

    def get_evaluation_meta_for_question(
        self, question_meta, is_field_marked, image_type
    ):
        return get_verdict_symbol_and_colors(
            question_meta,
            is_field_marked,
            image_type,
            self.verdict_colors,
            self.verdict_symbol_colors,
        )

    def get_formatted_answers_summary(self, answers_summary_format_string=None):
        if answers_summary_format_string is None:
            answers_summary_format_string = self.draw_answers_summary[
                "answers_summary_format_string"
            ]
        answers_format = answers_summary_format_string.format_map(
            _FormatFieldMap(
                {
                    **self.schema_verdict_counts,
                    **self.format_response_fields,
                }
            )
        )
        position = self.draw_answers_summary["position"]
        size = self.draw_answers_summary["size"]
        thickness = int(self.draw_answers_summary["size"] * 2)
        return answers_format, position, size, thickness

    def get_formatted_score(self, score):
        score_format = self.draw_score["score_format_string"].format_map(
            _FormatFieldMap(
                {
                    "score": round(score, 2),
                    **self.format_response_fields,
                }
            )
        )
        position = self.draw_score["position"]
        size = self.draw_score["size"]
        thickness = int(self.draw_score["size"] * 2)
        return score_format, position, size, thickness

    def reset_evaluation(self) -> None:
        for section_scheme in self.section_marking_schemes.values():
            section_scheme.reset_all_streaks()

        self.schema_verdict_counts = dict.fromkeys(SCHEMA_VERDICTS_IN_ORDER, 0)
        self.explanation = (
            ScoringExplanation(
                has_custom_marking=self.has_custom_marking,
                has_conditional_sets=self.has_conditional_sets,
                show_streak=self.has_streak_marking and self.allow_streak,
            )
            if self.should_explain_scoring or self.should_export_explanation_csv
            else None
        )
