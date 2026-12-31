# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Shared defaults for block-shift training and inference (single source of truth)."""

DEFAULT_INPUT_SIZE = 64
DEFAULT_MAX_SHIFT_PX = 15.0
DEFAULT_MIN_CONFIDENCE = 0.0
DEFAULT_SIFT_VETO_MAX_AGREE_PX = 2
DEFAULT_BUBBLE_SIZE_PX = 15

# Metadata label must match build_block_shift_model channel layout.
BLOCK_SHIFT_ARCHITECTURE_NAME = "conv32-64-64"

# Match outputs.show_image_level: plot loss when level is above STEPS (4).
LOSS_CURVE_SHOW_IMAGE_LEVEL = 4
