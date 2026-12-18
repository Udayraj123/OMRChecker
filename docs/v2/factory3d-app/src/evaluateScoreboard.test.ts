import { describe, expect, it } from "vitest";
import {
  collectEvaluateWorkerPanels,
  countVerdicts,
} from "../../factory3d/evaluate_scoreboard.js";

function scored(seq: number, sheetId: string, extras: Record<string, unknown> = {}) {
  return {
    seq,
    status: "finished",
    sheet_id: sheetId,
    kind: "omr.file.evaluation.question_scored",
    attrs: {
      question: `q${seq}`,
      index: seq,
      marked: "A",
      answer: "A",
      verdict: "correct",
      delta: 2,
      score: seq * 2,
      section: "DEFAULT",
      delta_label: `q${seq}: A == A | +2`,
      verdict_counts: { correct: 1, incorrect: 0, unmarked: 0 },
      ...extras,
    },
  };
}

function finished(seq: number, sheetId: string) {
  return {
    seq,
    status: "finished",
    sheet_id: sheetId,
    kind: "omr.file.evaluation.score_calculation",
    attrs: {
      score: 4,
      question_count: 2,
      verdict_counts: { correct: 2, incorrect: 0, unmarked: 0 },
    },
  };
}

describe("collectEvaluateWorkerPanels", () => {
  it("keeps finished boards when sticky (inFlightOnly false)", () => {
    const events = [
      scored(1, "a.jpg"),
      scored(2, "a.jpg", {
        verdict_counts: { correct: 2, incorrect: 0, unmarked: 0 },
      }),
      finished(3, "a.jpg"),
      scored(4, "b.jpg"),
    ];
    const sticky = collectEvaluateWorkerPanels(events, {
      maxWorkers: 2,
      inFlightOnly: false,
    });
    expect(sticky.boards.map((b) => (b as { sheetId: string }).sheetId)).toEqual([
      "a.jpg",
      "b.jpg",
    ]);
    expect(sticky.finishedCount).toBe(1);
    expect(sticky.activeCount).toBe(1);

    const flightOnly = collectEvaluateWorkerPanels(events, {
      maxWorkers: 2,
      inFlightOnly: true,
    });
    expect(flightOnly.boards.map((b) => (b as { sheetId: string }).sheetId)).toEqual([
      "b.jpg",
    ]);
  });

  it("prefers Python delta_label and live verdict_counts", () => {
    const events = [scored(1, "sheet.jpg")];
    const { boards } = collectEvaluateWorkerPanels(events, { maxWorkers: 1 });
    const board = boards[0] as {
      lastDeltaLabel: string;
      verdictCounts: Record<string, number>;
      rows: Array<{ verdict?: string }>;
    };
    expect(board.lastDeltaLabel).toBe("q1: A == A | +2");
    expect(board.verdictCounts).toEqual({
      correct: 1,
      incorrect: 0,
      unmarked: 0,
    });
    expect(countVerdicts(board.rows)).toEqual({
      correct: 1,
      incorrect: 0,
      unmarked: 0,
    });
  });
});
