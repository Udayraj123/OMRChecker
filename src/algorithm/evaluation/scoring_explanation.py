# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from csv import QUOTE_NONNUMERIC

from rich.table import Table

from src.utils.logger import console
from src.utils.parsing import table_to_df


class ScoringExplanation:
    """Question-wise verdict table for one sheet; optional columns follow the marking in use."""

    def __init__(
        self, *, has_custom_marking: bool, has_conditional_sets: bool, show_streak: bool
    ) -> None:
        self.has_custom_marking = has_custom_marking
        self.has_conditional_sets = has_conditional_sets
        self.show_streak = show_streak

        table = Table(title="Evaluation Explanation Table", show_lines=True)
        if has_custom_marking:
            table.add_column("Marking Scheme")
        for column in ["Question", "Marked", "Answer(s)", "Verdict", "Delta", "Score"]:
            table.add_column(column)
        # TODO: Add max and min score in explanation (row-wise and total)
        if has_conditional_sets:
            table.add_column("Set Mapping")
        if show_streak:
            table.add_column("Streak")
        self.table = table

    def append_question_row(  # noqa: PLR0913
        self,
        answer_matcher,
        question,
        marked_answer,
        question_schema_verdict,
        question_verdict,
        delta,
        current_score,
        current_streak,
        updated_streak,
    ) -> None:
        row = [
            answer_matcher.get_section_explanation()
            if self.has_custom_marking
            else None,
            question,
            marked_answer,
            str(answer_matcher),
            f"{question_schema_verdict.title()} ({question_verdict})",
            str(round(delta, 2)),
            str(round(current_score + delta, 2)),
            answer_matcher.get_matched_set_name()
            if self.has_conditional_sets
            else None,
            f"{current_streak} -> {updated_streak}" if self.show_streak else None,
        ]
        self.table.add_row(*[item for item in row if item is not None])

    def show_table(self) -> None:
        console.print(self.table, justify="center")

    def export_csv(self, csv_path) -> None:
        table_to_df(self.table).to_csv(csv_path, quoting=QUOTE_NONNUMERIC, index=False)
