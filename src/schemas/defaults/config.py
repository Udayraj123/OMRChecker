# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from dotmap import DotMap

from src.utils.constants import SUPPORTED_PROCESSOR_NAMES

CONFIG_DEFAULTS = DotMap(
    {
        "path": "config.json",
        "thresholding": {
            "GAMMA_LOW": 0.7,
            "MIN_GAP_TWO_BUBBLES": 30,
            "MIN_JUMP": 25,
            "CONFIDENT_JUMP_SURPLUS_FOR_DISPARITY": 25,
            "MIN_JUMP_SURPLUS_FOR_GLOBAL_FALLBACK": 5,
            "GLOBAL_THRESHOLD_MARGIN": 10,
            "JUMP_DELTA": 30,
            # Note: tune this value to avoid empty bubble detections
            "GLOBAL_PAGE_THRESHOLD": 200,
            "GLOBAL_PAGE_THRESHOLD_STD": 10,
            "MIN_JUMP_STD": 15,
            "JUMP_DELTA_STD": 5,
        },
        "outputs": {
            "output_mode": "default",
            "display_image_dimensions": [720, 1080],
            "show_image_level": 0,
            "show_preprocessors_diff": {
                **dict.fromkeys(SUPPORTED_PROCESSOR_NAMES, False)
            },
            "save_image_level": 1,
            "show_logs_by_type": {
                "critical": True,
                "error": True,
                "warning": True,
                "info": True,
                "debug": False,
            },
            "save_detections": True,
            "colored_outputs_enabled": False,
            "save_image_metrics": False,
            "show_confidence_metrics": False,
            "filter_out_multimarked_files": False,
            "show_run_estimate": False,
            "watermark": {
                "enabled": True,
                "text": "Processed using OMRChecker",
                "position": "bottom-right",
                "margin": 20,
                "opacity": 0.55,
                "font_scale": 1.0,
                "color": [0, 180, 0],
            },
            "share_gif": {
                "enabled": True,
                "sample_count": 25,
                "max_width": 640,
                "duration_ms": 400,
                "end_card_count": 3,
            },
        },
        "processing": {
            "max_parallel_workers": 1,
        },
        "pdf_params": {
            "pdf_dpi": "auto",
            "pdf_page": 1,
        },
    },
    _dynamic=False,
)
