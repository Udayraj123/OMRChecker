# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from src.schemas.constants import Verdict
from src.utils.constants import CLR_BLACK, CLR_WHITE
from src.utils.math import MathUtils

SYMBOL_POSITIVE, SYMBOL_NEGATIVE, SYMBOL_NEUTRAL, SYMBOL_BONUS, SYMBOL_UNMARKED = (
    "+",
    "-",
    "o",
    "*",
    "",
)
SYMBOL_THICKNESS_FACTOR = 1 / 12


def parse_verdict_colors(draw_question_verdicts) -> tuple[dict, dict, dict]:
    """Returns BGR (verdict_colors, verdict_symbol_colors, draw_answer_groups)."""
    verdict_colors, verdict_symbol_colors, draw_answer_groups = map(
        draw_question_verdicts.get,
        ["verdict_colors", "verdict_symbol_colors", "draw_answer_groups"],
    )
    parsed_verdict_colors = {
        "correct": MathUtils.convert_to_bgr(verdict_colors["correct"]),
        # Note: neutral value will default to incorrect value
        "neutral": MathUtils.convert_to_bgr(
            verdict_colors["neutral"]
            if verdict_colors["neutral"] is not None
            else verdict_colors["incorrect"]
        ),
        "incorrect": MathUtils.convert_to_bgr(verdict_colors["incorrect"]),
        "bonus": MathUtils.convert_to_bgr(verdict_colors["bonus"]),
    }
    parsed_symbol_colors = {
        key: MathUtils.convert_to_bgr(verdict_symbol_colors[key])
        for key in ["positive", "neutral", "negative", "bonus"]
    }
    parsed_answer_groups = {
        **draw_answer_groups,
        "color_sequence": list(
            map(MathUtils.convert_to_bgr, draw_answer_groups["color_sequence"])
        ),
    }
    return parsed_verdict_colors, parsed_symbol_colors, parsed_answer_groups


def select_symbol_for_delta(delta) -> str:
    if delta > 0:
        return SYMBOL_POSITIVE
    if delta < 0:
        return SYMBOL_NEGATIVE
    return SYMBOL_NEUTRAL


def select_colors_for_delta(question_meta, verdict_colors, verdict_symbol_colors):
    delta = question_meta["delta"]
    if delta > 0:
        colors = verdict_colors["correct"], verdict_symbol_colors["positive"]
    elif delta < 0:
        colors = verdict_colors["incorrect"], verdict_symbol_colors["negative"]
    else:
        colors = verdict_colors["neutral"], verdict_symbol_colors["neutral"]

    # Bonus colors when the bubble was marked but the verdict was not correct
    if question_meta.get("bonus_type") is not None and question_meta.get(
        "question_verdict"
    ) in {Verdict.UNMARKED, Verdict.NO_ANSWER_MATCH}:
        colors = verdict_colors["bonus"], verdict_symbol_colors["bonus"]
    return colors


def select_unmarked_symbol(question_meta) -> str:
    bonus_type = question_meta.get("bonus_type")
    if bonus_type == "BONUS_FOR_ALL":
        return SYMBOL_POSITIVE
    if bonus_type == "BONUS_ON_ATTEMPT":
        # Blank question: neutral on all bubbles; attempted: bonus on the rest
        if question_meta.get("question_schema_verdict") == Verdict.UNMARKED:
            return SYMBOL_NEUTRAL
        return SYMBOL_BONUS
    return SYMBOL_UNMARKED


def get_verdict_symbol_and_colors(
    question_meta, is_field_marked, image_type, verdict_colors, verdict_symbol_colors
):
    """Returns (symbol, color, symbol_color, thickness_factor); colors are None when undrawn."""
    # TODO: take config for CROSS_TICKS vs BUBBLE_BOUNDARY and call appropriate util
    color, symbol_color = None, None
    if is_field_marked:
        # Always render symbol as per delta (regardless of bonus) for marked bubbles
        symbol = select_symbol_for_delta(question_meta["delta"])
        if image_type == "GRAYSCALE":
            color, symbol_color = CLR_WHITE, CLR_BLACK
        else:
            color, symbol_color = select_colors_for_delta(
                question_meta, verdict_colors, verdict_symbol_colors
            )
    else:
        symbol = select_unmarked_symbol(question_meta)
        if question_meta.get("bonus_type") is not None:
            color, symbol_color = (
                verdict_colors["bonus"],
                verdict_symbol_colors["bonus"],
            )

    return symbol, color, symbol_color, SYMBOL_THICKNESS_FACTOR
