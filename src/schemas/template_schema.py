# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from src.processors.constants import (
    DOT_LINE_LAYOUT_ZONE_PRESETS,
    FIELD_DETECTION_TYPES_IN_ORDER,
    MARKER_ZONE_TYPES_IN_ORDER,
    SCANNER_TYPES_IN_ORDER,
    SELECTOR_TYPES_IN_ORDER,
    FieldDetectionType,
    WarpMethod,
    WarpMethodFlags,
    ZonePreset,
)
from src.schemas.constants import load_common_defs
from src.utils.constants import (
    BUILTIN_BUBBLE_FIELD_TYPES,
    CUSTOM_BUBBLE_FIELD_TYPE_PATTERN,
    SUPPORTED_PROCESSOR_NAMES,
)

margins_schema_def = {
    "description": "The margins to use around a box",
    "type": "object",
    "required": ["top", "right", "bottom", "left"],
    "additionalProperties": False,
    "properties": {
        "top": {
            "$ref": "#/$defs/positive_integer",
        },
        "right": {
            "$ref": "#/$defs/positive_integer",
        },
        "bottom": {
            "$ref": "#/$defs/positive_integer",
        },
        "left": {
            "$ref": "#/$defs/positive_integer",
        },
    },
}
# TODO: deprecate in favor of scan_zone_description (support barcode as scannerType)
_box_zone_description = {
    "description": "The description of a box zone on the image",
    "type": "object",
    "required": ["origin", "dimensions", "margins"],
    "additionalProperties": False,
    "properties": {
        "origin": {
            "$ref": "#/$defs/two_positive_integers",
        },
        "dimensions": {
            "$ref": "#/$defs/two_positive_integers",
        },
        "margins": {"$ref": "#/$defs/margins_schema"},
    },
}

scan_zone_preset = {
    "description": "The ready-made template to use to prefill description of a scanZone",
    "type": "string",
    "enum": ["CUSTOM", *ZonePreset.values()],
}

_custom_marker_options = {
    "markerDimensions": {
        "$ref": "#/$defs/two_positive_numbers",
        "description": "The dimensions of the omr marker",
    },
    "referenceImage": {
        "description": "The relative path to reference image of the omr marker",
        "type": "string",
    },
}

_crop_on_marker_custom_options_schema = {
    "description": "Custom options for the scannerType TEMPLATE_MATCH",
    "type": "object",
    "additionalProperties": False,
    "properties": {
        **_custom_marker_options,
        "markerBlurKernel": {
            "$ref": "#/$defs/two_odd_integers",
            "description": "The size of the kernel to use for blurring the extracted marker",
        },
    },
}

# TODO: actually this one needs to be specific to processor.type
common_custom_options_schema = {
    "description": "Custom options based on the scannerType",
    "type": "object",
    # TODO: add conditional properties here like maxPoints and excludeFromCropping here based on scannerType
    # expand conditionally: _crop_on_marker_custom_options_schema
}


point_selector_patch_zone_def = {
    **_box_zone_description,
    "description": "The detailed description of a patch zone with an optional point selector",
    "additionalProperties": False,
    "properties": {
        **_box_zone_description["properties"],
        "selector": {
            "type": "string",
            "enum": [*SELECTOR_TYPES_IN_ORDER],
        },
    },
}


marker_zone_description_def = {
    **point_selector_patch_zone_def,
    "required": ["origin", "margins"],
    "description": "The detailed description of a patch zone for a custom marker",
    "additionalProperties": False,
    "properties": {
        **point_selector_patch_zone_def["properties"],
        "selector": {
            "type": "string",
            "enum": [*SELECTOR_TYPES_IN_ORDER],
        },
        "customOptions": _crop_on_marker_custom_options_schema,
    },
}


scan_zone_description = {
    **point_selector_patch_zone_def,
    "description": "The detailed description of a scanZone's coordinates and purpose",
    # TODO: "required": [...],
    "additionalProperties": False,
    "properties": {
        **point_selector_patch_zone_def["properties"],
        "label": {
            "description": "The label to use for the scanZone",
            "type": "string",
        },
        "selectorMargins": {
            "$ref": "#/$defs/margins_schema",
            "description": "The margins around the scanZone's box at provided origin",
        },
        "scannerType": {
            "description": "The scanner type to use in the given scan zone",
            "type": "string",
            "enum": SCANNER_TYPES_IN_ORDER,
        },
        "maxPoints": {
            "$ref": "#/$defs/positive_integer",
            "description": "The maximum points to pick from the given scanZone",
        },
    },
}
scan_zones_array_def = {
    "description": "The schema of a scanZone",
    "type": "array",
    "items": {
        "type": "object",
        "required": ["zonePreset"],
        "additionalProperties": False,
        "properties": {
            "zonePreset": scan_zone_preset,
            "zoneDescription": scan_zone_description,
            "customOptions": common_custom_options_schema,
        },
    },
}

default_points_selector_types = [
    "CENTERS",
    "INNER_WIDTHS",
    "INNER_HEIGHTS",
    "INNER_CORNERS",
    "OUTER_CORNERS",
]

crop_on_marker_types = ["FOUR_MARKERS", *DOT_LINE_LAYOUT_ZONE_PRESETS.keys()]

# if_required_attrs help in suppressing redundant errors from 'allOf'
pre_processor_if_required_attrs = {
    "required": ["name", "options"],
}
crop_on_markers_options_if_required_attrs = {
    "required": ["type"],
}
field_block_if_required_attrs = {
    "required": ["fieldDetectionType"],
}
pre_processor_options_available_keys = {"processingImageShape": True}

crop_on_markers_options_available_keys = {
    **pre_processor_options_available_keys,
    "enableCropping": True,
    "scanZones": True,
    "defaultSelector": True,
    "tuningOptions": True,
    "type": True,
}

crop_on_markers_tuning_options_def = {
    "description": "Custom tuning options for the CropOnMarkers pre-processor",
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "warpMethod": {
            "type": "string",
            "enum": [*WarpMethod.values()],
        },
        "warpMethodFlag": {
            "type": "string",
            "enum": [*WarpMethodFlags.values()],
        },
        "dotBlurKernel": {
            "$ref": "#/$defs/two_odd_integers",
            "description": "The size of the kernel to use for blurring in each dot's scanZone",
        },
        "lineBlurKernel": {
            "$ref": "#/$defs/two_odd_integers",
            "description": "The size of the kernel to use for blurring in each line's scanZone",
        },
        "dotKernel": {
            "$ref": "#/$defs/two_positive_integers",
            "description": "The size of the morph kernel to use for smudging each dot",
        },
        "lineKernel": {
            "$ref": "#/$defs/two_positive_integers",
            "description": "The size of the morph kernel to use for smudging each line",
        },
        "dotThreshold": {
            "$ref": "#/$defs/positive_number",
            "description": "The threshold to apply for clearing out the noise near a dot after smudging",
        },
        "lineThreshold": {
            "$ref": "#/$defs/positive_number",
            "description": "The threshold to apply for clearing out the noise near a line after smudging",
        },
        "apply_erode_subtract": {
            "description": "A boolean to enable erosion for (sometimes) better marker detection",
            "type": "boolean",
        },
        "marker_rescale_range": {
            "$ref": "#/$defs/two_positive_numbers",
            "description": "The range of rescaling in percentage",
        },
        "marker_rescale_steps": {
            "$ref": "#/$defs/positive_integer",
            "description": "The number of rescaling steps",
        },
        "min_matching_threshold": {
            "description": "The threshold for template matching",
            "type": "number",
        },
    },
}

_common_field_block_properties = {
    # Common properties here
    "emptyValue": {
        "description": "The custom empty bubble value to use in this field block",
        "type": "string",
    },
    "allowMultiMarked": {
        "description": "When false, a multi-marked field in this block is treated as an identifier validation error (e.g. roll number). Default true.",
        "type": "boolean",
    },
    "fieldDetectionType": {
        "description": "The detection type to use for reading the fields in the block",
        "enum": FIELD_DETECTION_TYPES_IN_ORDER,
    },
    "alignment": {
        "type": "object",
        # TODO: description and colocation etc
        "additionalProperties": False,
        "properties": {
            "margins": {"$ref": "#/$defs/margins_schema"},
            "maxDisplacement": {"$ref": "#/$defs/positive_integer"},
            "minConfidence": {
                "description": "NCC gate for ML block-shift on this field block (overrides template alignment.minConfidence)",
                "type": "number",
                "minimum": 0,
                "maximum": 1,
            },
        },
    },
    "fieldLabels": {
        "description": "The ordered array of labels to use for given fields in this field block",
        "type": "array",
        "items": {
            "$ref": "#/$defs/field_string_type",
        },
    },
    "labelsGap": {
        "$ref": "#/$defs/positive_number",
        "description": "The gap between two labels(top-left to top-left) in the current field block",
    },
    "origin": {
        "$ref": "#/$defs/two_positive_numbers",
        "description": "The top left point of the first bubble in this field block",
    },
}

_bubble_field_type_properties = {
    "bubbleValues": {
        "$ref": "#/$defs/array_of_strings",
        "description": "The ordered array of values to use for given bubbles per field in this field block",
    },
    "direction": {
        "description": "The direction of expanding the bubbles layout in this field block",
        "type": "string",
        "enum": ["horizontal", "vertical"],
    },
}

# bubbleValues and direction come only from the bubbleFieldType
_bubbles_field_block_properties = {
    **_common_field_block_properties,
    "bubbleFieldType": {
        "description": "The bubble field type to use from a list of ready-made types as well as the custom type",
        "oneOf": [
            {"enum": [*BUILTIN_BUBBLE_FIELD_TYPES.keys()]},
            {"type": "string", "pattern": CUSTOM_BUBBLE_FIELD_TYPE_PATTERN},
        ],
    },
    "bubbleDimensions": {
        "$ref": "#/$defs/two_positive_numbers",
        "description": "The custom dimensions for the bubbles in the current field block: [width, height]",
    },
    "bubblesGap": {
        "$ref": "#/$defs/positive_number",
        "description": "The gap between two bubbles(top-left to top-left) in the current field block",
    },
}

many_field_blocks_description_def = {
    "description": "Each fieldBlock denotes a small group of adjacent fields",
    "type": "object",
    "patternProperties": {
        "^.*$": {
            "description": "The key is a unique name for the field block",
            "type": "object",
            "required": [
                "fieldDetectionType",
            ],
            "properties": {**_common_field_block_properties},
            "allOf": [
                {
                    "if": {
                        **field_block_if_required_attrs,
                        "properties": {
                            "fieldDetectionType": {
                                "const": FieldDetectionType.BUBBLES_THRESHOLD
                            },
                        },
                    },
                    "then": {
                        "required": [
                            "origin",
                            "bubbleFieldType",
                            "bubblesGap",
                            "labelsGap",
                            "fieldLabels",
                        ],
                        "additionalProperties": False,
                        "properties": _bubbles_field_block_properties,
                    },
                },
                {
                    "if": {
                        **field_block_if_required_attrs,
                        "properties": {
                            "fieldDetectionType": {
                                "enum": [
                                    FieldDetectionType.OCR,
                                    FieldDetectionType.BARCODE_QR,
                                ]
                            }
                        },
                    },
                    "then": {
                        "required": ["origin", "scanZone", "fieldLabels"],
                        "additionalProperties": False,
                        "properties": {
                            **_common_field_block_properties,
                            "scanZone": {
                                **_box_zone_description,
                                # The origin comes from the field's grid position
                                "required": ["dimensions", "margins"],
                            },
                            "useOtsu": {
                                "description": "Override config.ocr.useOtsu",
                                "type": "boolean",
                            },
                            "upscale": {
                                "description": "Override config.ocr.upscale",
                                "type": "number",
                                "minimum": 1,
                                "maximum": 8,
                            },
                            "allowlist": {
                                "description": "Override config.ocr.allowlist",
                                "type": "string",
                            },
                            "confidenceThreshold": {
                                "description": "Override config.ocr.confidenceThreshold",
                                "type": "number",
                                "minimum": 0,
                                "maximum": 1,
                            },
                        },
                    },
                },
            ],
        }
    },
}


def build_dot_line_layout_condition(layout_type: str, zone_presets: list[str]) -> dict:
    return {
        "if": {
            **crop_on_markers_options_if_required_attrs,
            "properties": {"type": {"const": layout_type}},
        },
        "then": {
            "anyOf": [{"required": ["scanZones"]}, {"required": [*zone_presets]}],
            "additionalProperties": False,
            "properties": {
                **crop_on_markers_options_available_keys,
                "tuningOptions": {"$ref": "#/$defs/crop_on_markers_tuning_options"},
                **{
                    zone_preset: {"$ref": "#/$defs/point_selector_patch_zone"}
                    for zone_preset in zone_presets
                },
            },
        },
    }


TEMPLATE_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "https://github.com/Udayraj123/OMRChecker/tree/master/src/schemas/template-schema.json",
    "$defs": {
        # The common definitions go here
        **load_common_defs(
            [
                "array_of_strings",
                "field_string_type",
                "positive_integer",
                "positive_number",
                "two_integers",
                "two_positive_integers",
                "two_positive_numbers",
                "two_odd_integers",
                "zero_to_one_number",
            ]
        ),
        "marker_zone_description": marker_zone_description_def,
        "crop_on_markers_tuning_options": crop_on_markers_tuning_options_def,
        "scan_zones_array": scan_zones_array_def,
        "margins_schema": margins_schema_def,
        "point_selector_patch_zone": point_selector_patch_zone_def,
        "many_field_blocks_description": many_field_blocks_description_def,
    },
    "title": "Template Validation Schema",
    "description": "OMRChecker input template schema",
    "type": "object",
    "required": [
        "bubbleDimensions",
        "templateDimensions",
        "processingImageShape",
        "preProcessors",
        "fieldBlocks",
    ],
    "additionalProperties": False,
    "properties": {
        "output": {"type": "boolean"},
        # TODO: figure out if alignment needs to be nested somewhere
        "alignment": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "referenceImage": {
                    "description": "The relative path to reference image",
                    "type": "string",
                },
                # TODO: add "method" and move below items to "options"
                "margins": {"$ref": "#/$defs/margins_schema"},
                "maxDisplacement": {"$ref": "#/$defs/positive_integer"},
                "minConfidence": {
                    "description": "Default NCC gate for ML block-shift (overrides config; fieldBlocks.*.alignment.minConfidence overrides this)",
                    "type": "number",
                    "minimum": 0,
                    "maximum": 1,
                },
            },
        },
        "bubbleDimensions": {
            "$ref": "#/$defs/two_positive_numbers",
            "description": "The default dimensions for the bubbles in the template overlay: [width, height]",
        },
        "customLabels": {
            "description": "The customLabels contain fields that need to be joined together before generating the results sheet",
            "type": "object",
            "patternProperties": {
                "^.*$": {
                    "type": "array",
                    "items": {
                        "$ref": "#/$defs/field_string_type",
                    },
                }
            },
        },
        "emptyValue": {
            "description": "The value to be used in case of empty bubble detected at global level.",
            "type": "string",
        },
        "outputColumns": {
            "type": "object",
            "properties": {
                "customOrder": {
                    "description": "The ordered list of columns to be contained in the output csv",
                    "type": "array",
                    "items": {
                        "$ref": "#/$defs/field_string_type",
                    },
                },
                "sortType": {
                    "description": "The type of sorting to apply to the output columns",
                    "type": "string",
                    "enum": ["ALPHABETICAL", "ALPHANUMERIC", "CUSTOM"],
                },
                "sortOrder": {
                    "description": "The order of sorting to apply to the output columns",
                    "type": "string",
                    "enum": ["ASC", "DESC"],
                },
            },
        },
        "templateDimensions": {
            "$ref": "#/$defs/two_positive_numbers",
            "description": "The dimensions(width, height) to which the page will be resized to before applying template",
        },
        "processingImageShape": {
            "$ref": "#/$defs/two_positive_numbers",
            "description": "Shape of the processing image after all the pre-processors are applied: [height, width]",
        },
        "outputImageShape": {
            "$ref": "#/$defs/two_positive_numbers",
            "description": "Shape of the final output image: [height, width]",
        },
        "preProcessors": {
            "description": "Custom configuration values to use in the template's directory",
            "type": "array",
            "items": {
                "type": "object",
                **pre_processor_if_required_attrs,
                "additionalProperties": False,
                "properties": {
                    # Common properties to be used here
                    "name": {
                        "description": "The name of the pre-processor to use",
                        "type": "string",
                        "enum": SUPPORTED_PROCESSOR_NAMES,
                    },
                    "options": {
                        "description": "The options to pass to the pre-processor",
                        "type": "object",
                        "additionalProperties": True,
                        "properties": {
                            # Note: common properties across all preprocessors items can stay here
                            "processingImageShape": {
                                "$ref": "#/$defs/two_positive_numbers",
                                "description": "Shape of the processing image for the current pre-processors: [height, width]",
                            },
                        },
                    },
                },
                "allOf": [
                    {
                        "if": {
                            "properties": {"name": {"const": "CropPage"}},
                            **pre_processor_if_required_attrs,
                        },
                        "then": {
                            "properties": {
                                "options": {
                                    "description": "Options for the CropPage pre-processor",
                                    "type": "object",
                                    "additionalProperties": False,
                                    "properties": {
                                        **pre_processor_options_available_keys,
                                        # TODO: support DOC_REFINE warpMethod
                                        "tuningOptions": True,
                                        "morphKernel": {
                                            "$ref": "#/$defs/two_positive_numbers",
                                            "description": "The size of the morph kernel used for smudging the page",
                                        },
                                        "useColoredCanny": {
                                            "description": "Whether to separate 'white' from other colors during page detection. Requires config.colored_outputs_enabled == True",
                                            "type": "boolean",
                                        },
                                        "shouldFailIfPageNotFound": {
                                            "description": "When false, CropPage returns the input image unchanged if the page boundary is not found (default true).",
                                            "type": "boolean",
                                        },
                                        # TODO: support for maxPointsPerEdge
                                        "maxPointsPerEdge": {
                                            "$ref": "#/$defs/two_positive_numbers",
                                            "description": "Max number of control points to use in one edge",
                                        },
                                    },
                                },
                            }
                        },
                    },
                    {
                        "if": {
                            "properties": {"name": {"const": "FeatureBasedAlignment"}},
                            **pre_processor_if_required_attrs,
                        },
                        "then": {
                            "properties": {
                                "options": {
                                    "description": "Options for the FeatureBasedAlignment pre-processor",
                                    "type": "object",
                                    "additionalProperties": False,
                                    "properties": {
                                        **pre_processor_options_available_keys,
                                        "2d": {
                                            "description": "Uses warpAffine if True, otherwise uses warpPerspective",
                                            "type": "boolean",
                                        },
                                        "goodMatchPercent": {
                                            "description": "Threshold for the match percentage",
                                            "type": "number",
                                        },
                                        "maxFeatures": {
                                            "description": "Maximum number of matched features to consider",
                                            "type": "integer",
                                        },
                                        "reference": {
                                            "description": "Relative path to the reference image",
                                            "type": "string",
                                        },
                                        "matcherType": {
                                            "description": "Type of the matcher to use",
                                            "type": "string",
                                            "enum": [
                                                "BRUTEFORCE_HAMMING",
                                                "NORM_HAMMING",
                                            ],
                                        },
                                    },
                                    "required": ["reference"],
                                }
                            }
                        },
                    },
                    {
                        "if": {
                            "properties": {"name": {"const": "GaussianBlur"}},
                            **pre_processor_if_required_attrs,
                        },
                        "then": {
                            "properties": {
                                "options": {
                                    "description": "Options for the GaussianBlur pre-processor",
                                    "type": "object",
                                    "additionalProperties": False,
                                    "properties": {
                                        **pre_processor_options_available_keys,
                                        "kSize": {
                                            "$ref": "#/$defs/two_positive_numbers",
                                            "description": "Size of the kernel",
                                        },
                                        "sigmaX": {
                                            "description": "Value of sigmaX in fraction",
                                            "type": "number",
                                        },
                                    },
                                }
                            }
                        },
                    },
                    {
                        "if": {
                            "properties": {"name": {"const": "Levels"}},
                            **pre_processor_if_required_attrs,
                        },
                        "then": {
                            "properties": {
                                "options": {
                                    "type": "object",
                                    "additionalProperties": False,
                                    "properties": {
                                        **pre_processor_options_available_keys,
                                        "gamma": {
                                            "$ref": "#/$defs/zero_to_one_number",
                                            "description": "The value for gamma parameter",
                                        },
                                        "high": {
                                            "$ref": "#/$defs/zero_to_one_number",
                                            "description": "The value for high parameter",
                                        },
                                        "low": {
                                            "$ref": "#/$defs/zero_to_one_number",
                                            "description": "The value for low parameter",
                                        },
                                    },
                                }
                            }
                        },
                    },
                    {
                        "if": {
                            "properties": {"name": {"const": "MedianBlur"}},
                            **pre_processor_if_required_attrs,
                        },
                        "then": {
                            "properties": {
                                "options": {
                                    "description": "Options for the MedianBlur pre-processor",
                                    "type": "object",
                                    "additionalProperties": False,
                                    "properties": {
                                        **pre_processor_options_available_keys,
                                        "kSize": {"type": "integer"},
                                    },
                                }
                            }
                        },
                    },
                    {
                        "if": {
                            "properties": {"name": {"const": "AutoRotate"}},
                            **pre_processor_if_required_attrs,
                        },
                        "then": {
                            "properties": {
                                "options": {
                                    "description": "Options for the AutoRotate pre-processor",
                                    "type": "object",
                                    "additionalProperties": False,
                                    "required": [
                                        "referenceImage",
                                        # "markerDimensions",
                                        # "threshold",
                                    ],
                                    "properties": {
                                        "referenceImage": {
                                            "description": "The relative path to reference image",
                                            "type": "string",
                                        },
                                        "markerDimensions": {
                                            "description": "Dimensions of the reference image",
                                            "$ref": "#/$defs/two_positive_numbers",
                                        },
                                        "threshold": {
                                            "description": "Threshold for the match score below it will throw error/warning",
                                            "type": "object",
                                            "additionalProperties": False,
                                            "required": ["value", "passthrough"],
                                            "properties": {
                                                "value": {"type": "number"},
                                                "passthrough": {"type": "boolean"},
                                            },
                                        },
                                    },
                                }
                            }
                        },
                    },
                    {
                        "if": {
                            "properties": {"name": {"const": "Contrast"}},
                            **pre_processor_if_required_attrs,
                        },
                        "then": {
                            "properties": {
                                "options": {
                                    "description": "Options for the Contrast pre-processor",
                                    "type": "object",
                                    "additionalProperties": False,
                                    "properties": {
                                        **pre_processor_options_available_keys,
                                        # Python reads these from tuningOptions only (Processor.__init__).
                                        "tuningOptions": {
                                            "type": "object",
                                            "additionalProperties": False,
                                            "properties": {
                                                "mode": {
                                                    "type": "string",
                                                    "enum": ["manual", "auto"],
                                                },
                                                "alpha": {"type": "number"},
                                                "beta": {"type": "number"},
                                                "clipPercentage": {"type": "number"},
                                            },
                                        },
                                    },
                                }
                            }
                        },
                    },
                    {
                        "if": {
                            "properties": {"name": {"const": "CropOnMarkers"}},
                            **pre_processor_if_required_attrs,
                        },
                        "then": {
                            "properties": {
                                "options": {
                                    "description": "Options for the CropOnMarkers pre-processor",
                                    "type": "object",
                                    # Note: "required" key is retrieved from crop_on_markers_options_if_required_attrs
                                    **crop_on_markers_options_if_required_attrs,
                                    "additionalProperties": True,
                                    "properties": {
                                        # Note: the keys need to match with crop_on_markers_options_available_keys
                                        **crop_on_markers_options_available_keys,
                                        "enableCropping": {
                                            "description": "Whether to crop the image to a bounding box of the given anchor points",
                                            "type": "boolean",
                                        },
                                        "scanZones": {
                                            "$ref": "#/$defs/scan_zones_array"
                                        },
                                        "defaultSelector": {
                                            "description": "The default points selector for the given scanZones",
                                            "type": "string",
                                            "enum": default_points_selector_types,
                                        },
                                        "type": {
                                            "description": "The type of the Cropping instance to use",
                                            "type": "string",
                                            "enum": crop_on_marker_types,
                                        },
                                    },
                                    "allOf": [
                                        {
                                            "if": {
                                                **crop_on_markers_options_if_required_attrs,
                                                "properties": {
                                                    "type": {"const": "FOUR_MARKERS"}
                                                },
                                            },
                                            "then": {
                                                "required": [
                                                    "referenceImage",
                                                    "markerDimensions",
                                                    # *MARKER_ZONE_TYPES_IN_ORDER,
                                                ],
                                                "additionalProperties": False,
                                                "properties": {
                                                    **crop_on_markers_options_available_keys,
                                                    **_custom_marker_options,
                                                    **{
                                                        zone_preset: {
                                                            "$ref": "#/$defs/marker_zone_description"
                                                        }
                                                        for zone_preset in MARKER_ZONE_TYPES_IN_ORDER
                                                    },
                                                    "tuningOptions": {
                                                        "$ref": "#/$defs/crop_on_markers_tuning_options"
                                                    },
                                                },
                                            },
                                        },
                                        *[
                                            build_dot_line_layout_condition(
                                                layout_type, zone_presets
                                            )
                                            for layout_type, zone_presets in DOT_LINE_LAYOUT_ZONE_PRESETS.items()
                                        ],
                                    ],
                                }
                            }
                        },
                    },
                ],
            },
        },
        "customBubbleFieldTypes": {
            "type": "object",
            "patternProperties": {
                CUSTOM_BUBBLE_FIELD_TYPE_PATTERN: {
                    "description": "The key is a unique name for the custom bubble field type. It can override built-in field types as well.",
                    "type": "object",
                    "required": [
                        "bubbleValues",
                        "direction",
                    ],
                    "additionalProperties": False,
                    "properties": _bubble_field_type_properties,
                },
            },
        },
        "fieldBlocksOffset": {
            "$ref": "#/$defs/two_integers",
            "description": "The offset to apply for each field block. This makes changing pointsSelectors convenient on a ready template",
        },
        "fieldBlocks": {
            "$ref": "#/$defs/many_field_blocks_description",
            "description": "The default field block to apply and read before applying any matcher on the fields response.",
        },
    },
}
