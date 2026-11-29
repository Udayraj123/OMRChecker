# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from src.schemas.constants import load_common_defs
from src.utils.constants import OUTPUT_MODES, SUPPORTED_PROCESSOR_NAMES

CONFIG_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "https://github.com/Udayraj123/OMRChecker/tree/master/src/schemas/config-schema.json",
    "$defs": {
        # The common definitions go here
        **load_common_defs(["two_positive_integers"]),
    },
    "title": "Config Schema",
    "description": "OMRChecker config schema for custom tuning",
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "path": {
            "description": "The path to the config file",
            "type": "string",
        },
        "thresholding": {
            "description": "The values used in the core algorithm of OMRChecker",
            "type": "object",
            "additionalProperties": False,
            "properties": {
                # TODO: rename all of these variables for better usability
                "MIN_GAP_TWO_BUBBLES": {
                    "description": "Minimum difference between all mean values of the bubbles. Used for local thresholding of 2 or 1 bubbles",
                    "type": "integer",
                    "minimum": 10,
                    "maximum": 100,
                },
                "MIN_JUMP": {
                    "description": "Minimum difference between consecutive elements to be consider as a jump in a sorted array of mean values of the bubbles",
                    "type": "integer",
                    "minimum": 10,
                    "maximum": 100,
                },
                "MIN_JUMP_STD": {
                    "description": "The MIN_JUMP for the standard deviation plot",
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 50,
                },
                "MIN_JUMP_SURPLUS_FOR_GLOBAL_FALLBACK": {
                    "description": "This value is added to jump value, only under-confident bubbles will use a fallback threshold",
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 20,
                },
                "GLOBAL_THRESHOLD_MARGIN": {
                    "description": 'This value determines if the calculated global threshold is "too close" to lower bubbles in confidence metrics ',
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 20,
                },
                "JUMP_DELTA": {
                    "description": "Note: JUMP_DELTA is deprecated, used only in plots currently to determine a stricter threshold",
                    "type": "integer",
                    "minimum": 10,
                    "maximum": 100,
                },
                "JUMP_DELTA_STD": {
                    "description": "JUMP_DELTA_STD is the minimum delta to be considered as a jump in the std plot",
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 50,
                },
                "CONFIDENT_JUMP_SURPLUS_FOR_DISPARITY": {
                    "description": "This value is added to jump value to distinguish safe detections vs underconfident detections",
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 100,
                },
                "GLOBAL_PAGE_THRESHOLD": {
                    "description": "This option decides the starting value to use before applying local outlier threshold",
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 255,
                },
                "GLOBAL_PAGE_THRESHOLD_STD": {
                    "description": "This option decides the starting value to use for standard deviation threshold which determines outliers",
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 60,
                },
                "GAMMA_LOW": {
                    "description": "Used in the CropOnDotLines processor to create a darker image for enhanced line detection (darker boxes)",
                    "type": "number",
                    "minimum": 0,
                    "maximum": 1,
                },
            },
        },
        "processing": {
            "description": "The configuration related to how sheets are processed",
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "max_parallel_workers": {
                    "description": "Number of sheets processed at once within a directory. Rows and outputs keep input order. Falls back to 1 when debug image windows would open",
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 64,
                },
            },
        },
        "pdf_params": {
            "description": "How PDF inputs are rendered into sheet images before processing",
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "pdf_dpi": {
                    "description": 'Rendering DPI, or "auto" to match embedded image resolution',
                    "anyOf": [
                        {"type": "integer", "minimum": 72, "maximum": 600},
                        {"type": "string", "enum": ["auto"]},
                    ],
                },
                "pdf_page": {
                    "description": "Pages to process: 1-based int, null for all, range string like 1-5 or 3-, or a list of those",
                    "anyOf": [
                        {"type": "integer", "minimum": 1},
                        {"type": "null"},
                        {"type": "string", "pattern": r"^\d+(?:-\d*)?$"},
                        {
                            "type": "array",
                            "items": {
                                "anyOf": [
                                    {"type": "integer", "minimum": 1},
                                    {
                                        "type": "string",
                                        "pattern": r"^\d+(?:-\d*)?$",
                                    },
                                ]
                            },
                            "minItems": 1,
                        },
                    ],
                },
            },
        },
        "outputs": {
            "description": "The configuration related to the outputs generated by OMRChecker",
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "output_mode": {
                    "type": "string",
                    "enum": [*list(OUTPUT_MODES.values())],
                    "description": "The output mode for the OMRChecker. Supported: default, moderation, setLayout",
                },
                "display_image_dimensions": {
                    "$ref": "#/$defs/two_positive_integers",
                    "description": "The dimensions (width, height) for images displayed during the execution",
                },
                "show_logs_by_type": {
                    "description": "The toggles for enabling logs per level",
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "critical": {"type": "boolean"},
                        "error": {"type": "boolean"},
                        "warning": {"type": "boolean"},
                        "info": {"type": "boolean"},
                        "debug": {"type": "boolean"},
                    },
                },
                "show_image_level": {
                    "description": "The toggle level for showing debug images, cumulative: 1 results and failures, 2 alignment, 3 feature matches, 4 per-step previews, 5 intermediate stacks, 6 everything including plots",
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 6,
                },
                "save_image_level": {
                    "description": "The toggle level for saving debug image stacks, using the same levels as show_image_level",
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 6,
                },
                "colored_outputs_enabled": {
                    "description": "This option shows colored outputs while taking a small toll on the processing speeds",
                    "type": "boolean",
                },
                "save_detections": {
                    "description": "This option saves the detection outputs while taking a small toll on the processing speeds",
                    "type": "boolean",
                },
                # TODO: merge into one object
                "save_image_metrics": {
                    "description": "This option exports the confidence metrics etc related to the images. These can be later used for deeper analysis/visualizations",
                    "type": "boolean",
                },
                "show_confidence_metrics": {
                    "description": "The toggle for enabling confidence metrics calculation",
                    "type": "boolean",
                },
                "filter_out_multimarked_files": {
                    "description": "This option records sheets having multi-marked responses in the MultiMarked CSV instead of the Results CSV, for manual checking. Input files are never moved",
                    "type": "boolean",
                },
                "show_run_estimate": {
                    "description": "Print a rough time estimate, compute device and missing optional modules for each directory before processing it",
                    "type": "boolean",
                },
                "watermark": {
                    "description": "Translucent text stamp on CheckedOMRs (safe {field} substitution from the sheet response)",
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "enabled": {"type": "boolean"},
                        "text": {"type": "string"},
                        "position": {
                            "oneOf": [
                                {
                                    "type": "string",
                                    "enum": [
                                        "bottom-right",
                                        "top-left",
                                        "top-right",
                                        "bottom-left",
                                        "center",
                                    ],
                                },
                                {
                                    "type": "array",
                                    "items": {"type": "integer", "minimum": 0},
                                    "minItems": 2,
                                    "maxItems": 2,
                                },
                            ],
                        },
                        "margin": {"type": "integer", "minimum": 0},
                        "opacity": {
                            "type": "number",
                            "minimum": 0.0,
                            "maximum": 1.0,
                        },
                        "font_scale": {
                            "type": "number",
                            "minimum": 0.1,
                            "maximum": 10.0,
                        },
                        "color": {
                            "type": "array",
                            "items": {
                                "type": "integer",
                                "minimum": 0,
                                "maximum": 255,
                            },
                            "minItems": 3,
                            "maxItems": 3,
                        },
                    },
                },
                "share_gif": {
                    "description": "After a directory run, sample CheckedOMRs into a compressed social GIF with watermark end cards",
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "enabled": {"type": "boolean"},
                        "sample_count": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 100,
                        },
                        "max_width": {
                            "type": "integer",
                            "minimum": 120,
                            "maximum": 2000,
                        },
                        "duration_ms": {
                            "type": "integer",
                            "minimum": 50,
                            "maximum": 5000,
                        },
                        "end_card_count": {
                            "type": "integer",
                            "minimum": 0,
                            "maximum": 30,
                            "description": "How many trailing watermark frames to append",
                        },
                    },
                },
                "show_preprocessors_diff": {
                    "description": "This option shows a preview of the processed image for every preprocessor. Also granular at preprocessor level using a map",
                    "oneOf": [
                        {
                            "type": "object",
                            "patternProperties": {
                                f"^({'|'.join(SUPPORTED_PROCESSOR_NAMES)})$": {
                                    "type": "boolean"
                                }
                            },
                        },
                        {"type": "boolean"},
                    ],
                },
            },
        },
    },
}
