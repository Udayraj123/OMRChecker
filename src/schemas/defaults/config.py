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
            # Opt into factory3d mid-step JPEGs per processor without raising
            # show_image_level (keys: class names or "*"). Empty = off.
            "factory_preview_steps": {},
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
            "save_run_summary": False,
            "emit_run_events": False,
            "save_run_events": False,
            "emit_field_op_counts": False,
            "emit_field_duration_histogram": False,
            "emit_confusion_counts": False,
            "bay_activity": {
                # Factory detect panel tints when mean field confidence is below this.
                "low_confidence_below": 0.55,
            },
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
            "max_parallel_fields": 1,
            "metrics_port": 0,
            "rendezvous_at_detect": False,
        },
        "pdf_params": {
            "pdf_dpi": "auto",
            "pdf_page": 1,
        },
        "ocr": {
            "confidenceThreshold": 0.8,
            "useOtsu": True,
            "upscale": 3,
            "allowlist": "",
        },
        "extensions": {
            "training": {
                "geometry_corrector": {
                    "enabled": False,
                    "weights": "",
                    "refinement_steps": 1,
                },
                "block_shift_corrector": {
                    "enabled": False,
                    "weights": "",
                    "input_size": 64,
                    "minConfidence": 0.0,
                    "siftVeto": {
                        "enabled": False,
                        "maxAgreePx": 2,
                    },
                },
            }
        },
    },
    _dynamic=False,
)
