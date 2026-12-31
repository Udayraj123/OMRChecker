# Past judgements

Kept so that later rubric or grader changes can be compared with earlier results. The gate does not
read these files; it reads `../verdicts.jsonl`.

| Path | Contents |
|---|---|
| `calibration_rubric_v1/` | Three graders on the 52 names of `../calibration.md`, rubric 1 |
| `calibration_rubric_v2/` | Nine graders on the same names, rubric 2 with usage lines (`run1`-`run3` are calibration run 2) |
| `detection_base_grades.jsonl` | First grade of each of the 228 names before rename pass 3, and two more for the 28 under 80 |
| `bubbles_threshold_grades.jsonl` | First grade of each of the 374 names before rename pass 2, and two more for those that failed |

Keys and names in `bubbles_threshold_grades.jsonl` are the ones from before the renames. Levels are
for `meaning`, `distinctness`, `vocabulary` and `shape`.
