# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

import json
from copy import copy as shallowcopy
from pathlib import Path
from typing import TYPE_CHECKING, override

from src.algorithm.template.detection.template_file_runner import TemplateFileRunner
from src.algorithm.template.directory_handler import TemplateDirectoryHandler
from src.algorithm.template.layout.template_layout import TemplateLayout
from src.utils.debug_images import DebugImages
from src.utils.file import PathUtils
from src.utils.image import ImageUtils
from src.utils.logger import logger

if TYPE_CHECKING:
    from src.utils.sheet_context import SheetContext

"""
The main interface for interacting with all template json related operations
"""


class Template:
    def __init__(self, template_path, tuning_config) -> None:
        # TODO: load template json file at this level?
        self.tuning_config = tuning_config
        # template_json =
        self.debug_images = DebugImages(tuning_config)
        self.template_layout = TemplateLayout(self, template_path, tuning_config)
        # TODO: find a better way to couple these
        self.path = self.template_layout.path
        self.alignment = self.template_layout.alignment
        self.all_fields = self.template_layout.all_fields
        self.global_empty_val = self.template_layout.global_empty_val
        self.output_columns = self.template_layout.output_columns
        self.all_parsed_labels = self.template_layout.all_parsed_labels
        self.all_field_detection_types = self.template_layout.all_field_detection_types

        # re-export references for external use
        self.field_blocks = self.template_layout.field_blocks
        # TODO: see if get_concatenated_omr_response should move to template_file_runner instead
        self.get_concatenated_omr_response = (
            self.template_layout.get_concatenated_omr_response
        )
        self.template_dimensions = self.template_layout.template_dimensions
        # TODO: check Traits pattern?

        self.template_file_runner = TemplateFileRunner(self)
        self.directory_handler = TemplateDirectoryHandler(self)

    # TODO: move some other functions here
    def apply_preprocessors(
        self, sheet_context: SheetContext, gray_image, colored_image
    ):
        (
            gray_image,
            colored_image,
            next_template_layout,
        ) = self.template_layout.apply_preprocessors(
            sheet_context, gray_image, colored_image
        )
        file_template = self.get_copy_for_file(next_template_layout, sheet_context)
        return gray_image, colored_image, file_template

    def get_copy_for_file(
        self, template_layout: TemplateLayout, sheet_context: SheetContext
    ) -> Template:
        file_template = shallowcopy(self)
        file_template.debug_images = sheet_context.debug_images
        file_template.template_layout = template_layout
        file_template.field_blocks = template_layout.field_blocks
        file_template.all_fields = template_layout.all_fields
        file_template.template_file_runner = TemplateFileRunner(file_template)
        return file_template

    @override
    def __str__(self) -> str:
        return str(self.path)

    def reset_and_setup_for_directory(self, output_dir: Path) -> None:
        """Reset all mutations to the template and setup output directories."""
        self.template_layout.reset_all_shifts()
        self.reset_and_setup_outputs(output_dir)

    def reset_and_setup_outputs(self, output_dir: Path) -> None:
        output_mode = self.tuning_config.outputs.output_mode
        self.directory_handler.reset_path_utils(output_dir, output_mode)

    def get_exclude_files(self):
        excluded_files = self.template_layout.get_exclude_files()

        for pre_processor in self.get_pre_processors():
            excluded_files.extend(
                exclude_path for exclude_path in pre_processor.exclude_files()
            )

        return excluded_files

    # TODO: move consumers of this function inside
    def get_pre_processors(self):
        return self.template_layout.pre_processors

    def get_pre_processor_names(self):
        return [
            pre_processor.__class__.__name__
            for pre_processor in self.get_pre_processors()
        ]

    # TODO: reduce the number of these getter
    def get_processing_image_shape(self):
        return self.template_layout.processing_image_shape

    def get_empty_response_array(self):
        return self.directory_handler.get_empty_response_array()

    def get_response_array(self, omr_response) -> list:
        return [
            omr_response[field] for field in self.directory_handler.omr_response_columns
        ]

    def get_save_marked_dir(self):
        return self.directory_handler.path_utils.save_marked_dir

    def get_multi_marked_dir(self):
        return self.directory_handler.path_utils.multi_marked_dir

    def get_errors_dir(self):
        return self.directory_handler.path_utils.errors_dir

    def get_evaluations_dir(self):
        return self.directory_handler.path_utils.evaluations_dir

    def read_omr_response(
        self,
        input_gray_image,
        colored_image,
        file_path,
        event_trace=None,
    ):
        # Convert posix path to string
        file_path = str(file_path)

        # Note: resize also creates a copy
        gray_image, colored_image = ImageUtils.resize_to_dimensions(
            self.template_dimensions, input_gray_image, colored_image
        )
        # Resize to template dimensions for saved outputs
        self.debug_images.append_save_image(
            "Resized Image", range(3, 7), gray_image, colored_image
        )

        gray_image, colored_image = ImageUtils.normalize(gray_image, colored_image)

        raw_omr_response = self.template_file_runner.read_omr_and_update_metrics(
            file_path, gray_image, colored_image, event_trace=event_trace
        )

        concatenated_omr_response = self.get_concatenated_omr_response(raw_omr_response)

        return concatenated_omr_response, raw_omr_response

    # TODO: move inside template runner
    def get_omr_metrics_for_file(self, file_path):
        # This can be used for drawing the bubbles etc
        directory_level_interpretation_aggregates = (
            self.template_file_runner.get_directory_level_interpretation_aggregates()
        )

        template_file_level_interpretation_aggregates = (
            directory_level_interpretation_aggregates["file_wise_aggregates"][file_path]
        )

        read_response_flags = template_file_level_interpretation_aggregates[
            "read_response_flags"
        ]
        is_multi_marked = read_response_flags["is_multi_marked"]
        is_identifier_multi_marked = read_response_flags["is_identifier_multi_marked"]

        field_id_to_interpretation = template_file_level_interpretation_aggregates[
            "field_id_to_interpretation"
        ]
        return is_multi_marked, is_identifier_multi_marked, field_id_to_interpretation

    def export_omr_metrics_for_file(
        self, file_path: str, evaluation_meta, field_id_to_interpretation
    ) -> None:
        file_name = PathUtils.remove_non_utf_characters(Path(file_path).name)
        image_metrics_path = (
            self.directory_handler.path_utils.image_metrics_dir.joinpath(
                f"metrics-{file_name}.js"
            )
        )
        image_metrics = {
            "template_meta": self.template_file_runner.get_image_metrics_for_file(
                file_path, field_id_to_interpretation
            ),
            "evaluation_meta": (evaluation_meta if evaluation_meta is not None else {}),
        }
        with Path.open(
            image_metrics_path,
            "w",
        ) as f:
            json_string = json.dumps(
                image_metrics,
                default=lambda x: x.to_json(),
                indent=4,
            )
            f.write(f"export default {json_string}")
            logger.info(f"Exported image metrics to: {image_metrics_path}")
