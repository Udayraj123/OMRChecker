# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from csv import QUOTE_NONNUMERIC

import pandas as pd
from rich.table import Table

from src.utils.logger import console


class ScoringExplanation:
    """Question-wise verdict rows for one sheet; Rich and CSV are display adapters."""

    def __init__(
        self, *, has_custom_marking: bool, has_conditional_sets: bool, show_streak: bool
    ) -> None:
        self.has_custom_marking = has_custom_marking
        self.has_conditional_sets = has_conditional_sets
        self.show_streak = show_streak

        header: list[str] = []
        if has_custom_marking:
            header.append("Marking Scheme")
        header.extend(["Question", "Marked", "Answer(s)", "Verdict", "Delta", "Score"])
        if has_conditional_sets:
            header.append("Set Mapping")
        if show_streak:
            header.append("Streak")
        self._header = header
        self._rows: list[list[str]] = []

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
        row: list[str] = []
        if self.has_custom_marking:
            row.append(answer_matcher.get_section_explanation())
        row.extend(
            [
                question,
                marked_answer,
                str(answer_matcher),
                f"{question_schema_verdict.title()} ({question_verdict})",
                str(round(delta, 2)),
                str(round(current_score + delta, 2)),
            ]
        )
        if self.has_conditional_sets:
            row.append(answer_matcher.get_matched_set_name())
        if self.show_streak:
            row.append(f"{current_streak} -> {updated_streak}")
        self._rows.append(row)

    def build_rows(self) -> list[list[str]]:
        return [list(self._header), *[list(row) for row in self._rows]]

    def show_table(self) -> None:
        table = Table(title="Evaluation Explanation Table", show_lines=True)
        for column in self._header:
            table.add_column(column)
        for row in self._rows:
            table.add_row(*row)
        console.print(table, justify="center")

    def export_csv(self, csv_path) -> None:
        dataframe = pd.DataFrame(self._rows, columns=self._header)
        dataframe.to_csv(csv_path, quoting=QUOTE_NONNUMERIC, index=False)
