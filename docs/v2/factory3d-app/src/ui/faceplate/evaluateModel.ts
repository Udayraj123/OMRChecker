/** Evaluate bay faceplate: sheet tabs, score lines and the sheet table. */
import type { EvaluateHudSummary } from "../../domain/bayActivity.ts";
import {
  collectEvaluateScoreboard,
  collectEvaluateWorkerPanels,
  countVerdicts,
  evaluateSheetTable,
  type EvaluateBoard,
  type EvaluateSheetTable,
} from "../../paint/evaluateScoreboard.ts";
import type { FactoryEvent } from "../../types/index.ts";

export interface EvaluateModel {
  tabs: { sheetId: string; rowCount: number; active: boolean }[] | null;
  score: {
    score: string;
    correct: number;
    incorrect: number;
    unmarked: number;
    panels: string;
    rows: number;
    explanation: string;
    confidence: string;
  };
  last: { delta: string; rest: string } | null;
  table: EvaluateSheetTable | null;
}

/** Pick a stable eval focus sheet among boards; prefers current when still present. */
function resolveEvalFocusSheetId(
  currentId: string | null,
  boards: readonly { sheetId: string | null }[],
): string | null {
  if (currentId && boards.some((board) => board.sheetId === currentId)) {
    return currentId;
  }
  return boards[boards.length - 1]?.sheetId || null;
}

/** Cycle eval focus among board sheet ids; returns next id or null. */
export function cycleEvalFocusSheetId(
  currentId: string | null,
  boardIds: readonly (string | null)[] | null | undefined,
  delta: number,
): string | null {
  const ids = (boardIds || []).filter((id): id is string => Boolean(id));
  if (ids.length < 2) return null;
  let index = Math.max(
    0,
    ids.findIndex((id) => id === currentId),
  );
  index = (index + Number(delta) + ids.length) % ids.length;
  return ids[index]!;
}

export function workerPanelsAt(events: FactoryEvent[], workers: number) {
  return collectEvaluateWorkerPanels(events, {
    maxWorkers: Math.max(1, Math.min(8, workers)),
    inFlightOnly: false,
  });
}

function scoreLines(
  evalHud: EvaluateHudSummary,
  board: EvaluateBoard,
  panels: { boards: readonly unknown[]; maxWorkers: number },
) {
  const counts =
    board.verdictCounts && typeof board.verdictCounts === "object"
      ? board.verdictCounts
      : countVerdicts(board.rows);
  const last = board.rows[board.rows.length - 1];
  const sections =
    board.finished && board.sectionScores
      ? ` · sections ${board.sectionScores.length}`
      : "";
  return {
    score: {
      score: String(evalHud.score ?? "—"),
      correct: Number(counts.correct || 0),
      incorrect: Number(counts.incorrect || 0),
      unmarked: Number(counts.unmarked || 0),
      panels: `${panels.boards.length}/${panels.maxWorkers}`,
      rows: board.rows.length,
      explanation: String(evalHud.explanation || "—"),
      confidence:
        evalHud.confidence == null ? "—" : Number(evalHud.confidence).toFixed(2),
    },
    last: last
      ? {
          delta: `${last.delta >= 0 ? "+" : ""}${last.delta}`,
          rest: ` · ${last.question} · ${last.verdict} · sheet ${board.sheetId || "—"}${sections}`,
        }
      : null,
  };
}

export function evaluateModel({
  events,
  evalHud,
  workers,
  focusSheetId,
}: {
  events: FactoryEvent[];
  evalHud: EvaluateHudSummary;
  workers: number;
  focusSheetId: string | null;
}): { model: EvaluateModel; focusSheetId: string | null } {
  const panels = workerPanelsAt(events, workers);
  // Faceplate falls back to latest scoreboard when no sheet is mid-evaluate.
  const boards = panels.boards.length
    ? panels.boards
    : [collectEvaluateScoreboard(events)];
  const focus = resolveEvalFocusSheetId(focusSheetId, boards);
  const board =
    boards.find((row) => row.sheetId === focus) || boards[boards.length - 1]!;
  return {
    focusSheetId: focus,
    model: {
      tabs:
        boards.length <= 1
          ? null
          : boards.map((row) => ({
              sheetId: row.sheetId || "sheet",
              rowCount: row.rows.length,
              active: row.sheetId === focus,
            })),
      ...scoreLines(evalHud, board, panels),
      table: evaluateSheetTable(board),
    },
  };
}
