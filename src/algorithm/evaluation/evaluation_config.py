# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import re
from copy import deepcopy
from typing import TYPE_CHECKING, Any, Self, override

from src.algorithm.evaluation.evaluation_config_for_set import (
    FORMAT_STRING_ERRORS,
    EvaluationConfigForSet,
)
from src.schemas.constants import DEFAULT_SET_NAME
from src.utils.exceptions import InputConfigurationError
from src.utils.logger import logger
from src.utils.parsing import (
    OVERRIDE_MERGER,
    evaluation_mapping_with_defaults,
    open_evaluation_with_defaults,
)

if TYPE_CHECKING:
    from pathlib import Path


class EvaluationConfig:
    def __init__(
        self, curr_dir, local_evaluation_path, template, tuning_config
    ) -> None:
        self.path = local_evaluation_path
        self._load_from_mapping(
            open_evaluation_with_defaults(local_evaluation_path),
            template,
            tuning_config,
            curr_dir=curr_dir,
        )

    @classmethod
    def create_from_mapping(
        cls,
        evaluation_json: dict[str, Any],
        template,
        tuning_config,
        *,
        curr_dir: Path | None = None,
        source_label: str = "<memory>",
    ) -> Self:
        """Build from an in-memory evaluation mapping (browser / PWA local keys)."""
        instance = object.__new__(cls)
        instance.path = source_label
        instance._load_from_mapping(
            evaluation_mapping_with_defaults(evaluation_json, label=source_label),
            template,
            tuning_config,
            curr_dir=curr_dir,
        )
        return instance

    def _load_from_mapping(
        self,
        default_evaluation_json: dict[str, Any],
        template,
        tuning_config,
        *,
        curr_dir,
    ) -> None:
        evaluation_json = deepcopy(default_evaluation_json)
        # .pop() will delete the conditional_sets key from the default json if it exists
        conditional_sets = evaluation_json.pop("conditional_sets", [])

        source_type = evaluation_json.get("source_type")
        if source_type in {"csv", "image_and_csv"} and curr_dir is None:
            msg = (
                f"evaluation source_type '{source_type}' needs curr_dir "
                "to resolve answer-key files"
            )
            raise InputConfigurationError(msg)

        self.conditional_sets = []
        for conditional_set in conditional_sets:
            name, matcher = conditional_set["name"], conditional_set["matcher"]
            self.conditional_sets.append([name, matcher])
        self.validate_conditional_sets()

        # TODO: allow default evaluation to not contain any question/answer/config
        self.default_evaluation_config = EvaluationConfigForSet(
            DEFAULT_SET_NAME, curr_dir, evaluation_json, template, tuning_config
        )
        # Currently source_type + options + marking_schemes need to be completely parsed before merging
        # This is due to:
        # 1. multiple ways to denote same questions i.e. field strings
        # 2. The child marking_schemes may want to override parent's questions partially over different schemes.
        # 3. merging schemas in the case of different source_type in child can result in an unexpected state in child schema.
        partial_default_evaluation_json = {
            "outputs_configuration": evaluation_json["outputs_configuration"],
        }
        self.exclude_files = self.default_evaluation_config.get_exclude_files()
        self.set_name_to_config = {}
        for conditional_set in conditional_sets:
            set_name, evaluation_json_for_set = map(
                conditional_set.get, ["name", "evaluation"]
            )

            logger.debug("evaluation_json_for_set", set_name, evaluation_json_for_set)
            # Merge two jsons, override the arrays(if any) instead of appending
            merged_evaluation_json = OVERRIDE_MERGER.merge(
                deepcopy(partial_default_evaluation_json), evaluation_json_for_set
            )
            logger.debug("merged_evaluation_json", merged_evaluation_json)
            evaluation_config_for_set = EvaluationConfigForSet(
                set_name,
                curr_dir,
                merged_evaluation_json,
                template,
                tuning_config,
                self.default_evaluation_config,
            )
            self.set_name_to_config[set_name] = evaluation_config_for_set
            self.exclude_files += evaluation_config_for_set.get_exclude_files()

    @override
    def __str__(self) -> str:
        return str(self.path)

    def get_exclude_files(self):
        return self.exclude_files

    def validate_conditional_sets(self) -> None:
        all_names = set()
        for name, _ in self.conditional_sets:
            if name in all_names:
                msg = f"Repeated set name {name} in conditional_sets in the given evaluation.json: {self.path}"
                raise InputConfigurationError(msg)
            all_names.add(name)

    # Public function
    def get_evaluation_config_for_response(self, concatenated_response, file_path):
        matched_set_name = self.get_matching_set(concatenated_response, file_path)
        if matched_set_name is None:
            return self.default_evaluation_config.get_copy_for_response()
        return self.set_name_to_config[matched_set_name].get_copy_for_response()

    def get_matching_set(self, concatenated_response, file_path):
        formatting_fields = {
            **concatenated_response,
            "file_path": str(file_path),
            "file_name": str(file_path.name),
        }
        # loop on all sets and return first matched set
        for name, matcher in self.conditional_sets:
            format_string, match_regex = matcher["formatString"], matcher["matchRegex"]
            try:
                formatted_string = format_string.format(**formatting_fields)
                if re.search(match_regex, formatted_string) is not None:
                    return name
            except (*FORMAT_STRING_ERRORS, re.error) as error:
                msg = f"Invalid matcher for conditional set '{name}': {error!r}"
                raise InputConfigurationError(msg) from error
        return None
