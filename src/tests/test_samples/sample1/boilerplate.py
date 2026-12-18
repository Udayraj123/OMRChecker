# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

TEMPLATE_BOILERPLATE = {
    "templateDimensions": [300, 400],
    "bubbleDimensions": [25, 25],
    "preProcessors": [{"name": "CropPage", "options": {"morphKernel": [10, 10]}}],
    "fieldBlocks": {
        "MCQ_Block_1": {
            "fieldDetectionType": "BUBBLES_THRESHOLD",
            "bubbleFieldType": "QTYPE_MCQ5",
            "origin": [65, 60],
            "fieldLabels": ["q1..5"],
            "labelsGap": 52,
            "bubblesGap": 41,
        }
    },
}
