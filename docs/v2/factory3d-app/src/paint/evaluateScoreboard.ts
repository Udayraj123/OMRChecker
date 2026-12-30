/**
 * Evaluate bay outside scoreboard: live question rows, combo delta, end graphs.
 * Parallel sheet panels: one column per in-flight (or recent) sheet; **seq** orders
 * events and lane assignment (workers may finish out of wall-clock order).
 */

import type { FactoryEvent, FactoryEventAttrs } from "../types/index.ts";

const VERDICT_KEYS = ["correct", "incorrect", "unmarked"] as const;

export type Verdict = (typeof VERDICT_KEYS)[number];

type VerdictCounts = NonNullable<FactoryEventAttrs["verdict_counts"]>;

interface EvaluateRow {
  seq: number;
  sheetId: string;
  question: string;
  index: unknown;
  marked: string;
  answer: string;
  verdict: string;
  questionVerdict: unknown;
  delta: number;
  score: number;
  section: unknown;
  bonusType: unknown;
  deltaLabel: string | null;
}

interface SectionScore {
  section?: string;
  name?: string;
  score?: unknown;
  question_count?: number;
}

export interface EvaluateBoard {
  rows: EvaluateRow[];
  score: number | null;
  questionCount: number;
  sectionScores: SectionScore[] | null;
  verdictCounts: VerdictCounts | null;
  answersSummary: string | null;
  sheetId: string | null;
  finished: boolean;
  lastDelta: number | null;
  lastDeltaLabel: string | null;
  lastDeltaSeq: number;
  firstSeq: number | null;
  lastSeq: number | null;
}

export interface EvaluateWorkerPanels {
  boards: EvaluateBoard[];
  maxWorkers: number;
  runWorkers: number;
  activeCount: number;
  finishedCount: number;
}

export interface ScoreboardPaintOptions {
  scoreboard?: EvaluateBoard | null;
  workerPanels?: Omit<EvaluateWorkerPanels, "finishedCount"> | null;
  comboBirth?: number;
  comboDelta?: number | null;
  comboLabel?: string | null;
  now?: number;
  maxWorkers?: number;
}

interface Box {
  x: number;
  y: number;
  w: number;
  h: number;
}

interface PanelPaintSpec extends Box {
  board: EvaluateBoard;
  compact: boolean;
  comboBirth: number;
  comboDelta: number | null;
  comboLabel: string | null;
  now: number;
  lane: number;
}

const VERDICT_COLORS: Readonly<Record<string, string> & Record<Verdict, string>> =
  Object.freeze({
    correct: "#4ade80",
    incorrect: "#f87171",
    unmarked: "#94a3b8",
  });

function emptyBoard(sheetId: string | null = null): EvaluateBoard {
  return {
    rows: [],
    score: null,
    questionCount: 0,
    sectionScores: null,
    verdictCounts: null,
    answersSummary: null,
    sheetId,
    finished: false,
    lastDelta: null,
    lastDeltaLabel: null,
    lastDeltaSeq: 0,
    firstSeq: null,
    lastSeq: null,
  };
}

function applyEvalEvent(board: EvaluateBoard, event: FactoryEvent): void {
  const kind = event.kind || "";
  const attrs = event.attrs || {};
  const seq = event.seq || 0;
  if (board.firstSeq == null) board.firstSeq = seq;
  board.lastSeq = seq;
  if (kind === "omr.file.evaluation.question_scored") {
    const row = {
      seq,
      sheetId: board.sheetId || event.sheet_id || "",
      question: attrs.question || "?",
      index: attrs.index ?? board.rows.length,
      marked: attrs.marked ?? "",
      answer: attrs.answer ?? "",
      verdict: attrs.verdict || "unmarked",
      questionVerdict: attrs.question_verdict || "",
      delta: Number(attrs.delta ?? 0),
      score: Number(attrs.score ?? 0),
      section: attrs.section || "DEFAULT",
      bonusType: attrs.bonus_type || null,
      deltaLabel: typeof attrs.delta_label === "string" ? attrs.delta_label : null,
    };
    board.rows.push(row);
    board.score = row.score;
    board.lastDelta = row.delta;
    board.lastDeltaLabel =
      row.deltaLabel ||
      `${row.question}: ${row.marked || "∅"} == ${row.answer || "∅"} | ${formatSigned(row.delta)}`;
    board.lastDeltaSeq = row.seq;
    board.questionCount = Math.max(board.questionCount, board.rows.length);
    if (attrs.verdict_counts && typeof attrs.verdict_counts === "object") {
      board.verdictCounts = attrs.verdict_counts;
    } else {
      board.verdictCounts = countVerdicts(board.rows);
    }
    return;
  }
  if (kind === "omr.file.evaluation.score_calculation") {
    if (attrs.score != null) board.score = Number(attrs.score);
    if (attrs.question_count != null)
      board.questionCount = Number(attrs.question_count);
    if (Array.isArray(attrs.section_scores)) board.sectionScores = attrs.section_scores;
    if (attrs.verdict_counts && typeof attrs.verdict_counts === "object") {
      board.verdictCounts = attrs.verdict_counts;
    }
    if (typeof attrs.answers_summary === "string") {
      board.answersSummary = attrs.answers_summary;
    }
    board.finished = true;
  }
}

/** Collect scoreboard state from events at-or-before the scrub cursor (latest sheet). */
export function collectEvaluateScoreboard(
  eventsUpTo: readonly FactoryEvent[] | null | undefined,
): EvaluateBoard {
  const panels = collectEvaluateWorkerPanels(eventsUpTo, { maxWorkers: 1 });
  if (panels.boards.length) return panels.boards[panels.boards.length - 1]!;
  return emptyBoard();
}

/**
 * Parallel evaluate panels keyed by sheet_id.
 * Lanes ordered by each sheet's first evaluation seq; cap by maxWorkers
 * (from run ``sheet_workers`` / ``max_parallel_workers``).
 */
export function collectEvaluateWorkerPanels(
  eventsUpTo: readonly FactoryEvent[] | null | undefined,
  {
    maxWorkers = 4,
    inFlightOnly = false,
  }: { maxWorkers?: number; inFlightOnly?: boolean } = {},
): EvaluateWorkerPanels {
  const bySheet = new Map<string, EvaluateBoard>();
  let runWorkers: number | null = null;

  for (const event of eventsUpTo || []) {
    if (event.sheet_workers != null || event.max_parallel_workers != null) {
      runWorkers =
        Number(event.sheet_workers || event.max_parallel_workers) || runWorkers;
    }
    if (event.status !== "finished") continue;
    const kind = event.kind || "";
    if (
      kind !== "omr.file.evaluation.question_scored" &&
      kind !== "omr.file.evaluation.score_calculation"
    ) {
      continue;
    }
    const sheetId = event.sheet_id || "sheet";
    let board = bySheet.get(sheetId);
    if (!board) {
      board = emptyBoard(sheetId);
      bySheet.set(sheetId, board);
    }
    applyEvalEvent(board, event);
  }

  const cap = Math.max(1, Math.min(8, Number(maxWorkers) || runWorkers || 4));
  const all = [...bySheet.values()].map((board) => ({
    ...board,
    questionCount: board.questionCount || board.rows.length,
  }));
  // In-flight = scoring started but score_calculation not finished.
  const active = all
    .filter((b) => b.rows.length && !b.finished)
    .sort((a, b) => (a.firstSeq || 0) - (b.firstSeq || 0));
  const finished = all
    .filter((b) => b.finished)
    .sort((a, b) => (b.lastSeq || 0) - (a.lastSeq || 0));
  const boards: EvaluateBoard[] = [];
  for (const board of active) {
    if (boards.length >= cap) break;
    boards.push(board);
  }
  if (!inFlightOnly) {
    for (const board of finished) {
      if (boards.length >= cap) break;
      if (boards.some((b) => b.sheetId === board.sheetId)) continue;
      boards.push(board);
    }
  }
  // Stable display order: firstSeq (worker lane ≈ seq order of start).
  boards.sort((a, b) => (a.firstSeq || 0) - (b.firstSeq || 0));

  return {
    boards,
    maxWorkers: cap,
    runWorkers: runWorkers || cap,
    activeCount: active.length,
    finishedCount: finished.length,
  };
}

/**
 * Paint one or more evaluate worker panels across the wall.
 */
export function paintEvaluateScoreboard(
  ctx: CanvasRenderingContext2D,
  canvas: Pick<HTMLCanvasElement, "width" | "height">,
  {
    scoreboard = null,
    workerPanels = null,
    comboBirth = 0,
    comboDelta = null,
    comboLabel = null,
    now = performance.now(),
    maxWorkers = 4,
  }: ScoreboardPaintOptions = {},
): void {
  const w = canvas.width;
  const h = canvas.height;
  const panels =
    workerPanels ||
    (scoreboard
      ? {
          boards: [scoreboard],
          maxWorkers: 1,
          runWorkers: 1,
          activeCount: scoreboard.finished ? 0 : 1,
        }
      : collectEvaluateWorkerPanels([], { maxWorkers }));

  const pad = 18;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "rgba(15, 23, 42, 0.9)";
  ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = "rgba(167, 139, 250, 0.55)";
  ctx.lineWidth = 2;
  ctx.strokeRect(1, 1, w - 2, h - 2);

  const boards = panels.boards || [];
  if (!boards.length) {
    ctx.fillStyle = "#94a3b8";
    ctx.font = "13px sans-serif";
    ctx.fillText("waiting for question_scored…", pad + 6, h / 2);
    return;
  }

  const headerH = 26;
  ctx.fillStyle = "#c4b5fd";
  ctx.font = "600 11px sans-serif";
  ctx.fillText(
    `evaluate · ${boards.length} panel${boards.length === 1 ? "" : "s"}` +
      ` · workers≤${panels.maxWorkers}` +
      (panels.runWorkers ? ` (run ${panels.runWorkers})` : "") +
      ` · active ${panels.activeCount || 0}` +
      " · order=seq",
    pad,
    18,
  );

  const n = boards.length;
  const gap = 12;
  const bodyTop = headerH + 8;
  const bodyH = h - bodyTop - pad;
  const colW = (w - pad * 2 - gap * (n - 1)) / n;

  boards.forEach((board, index) => {
    const x = pad + index * (colW + gap);
    const isFocus =
      index === boards.length - 1 ||
      (boards.some((b) => !b.finished) &&
        !board.finished &&
        index === boards.findIndex((b) => !b.finished));
    paintEvaluatePanel(ctx, {
      x,
      y: bodyTop,
      w: colW,
      h: bodyH,
      board,
      compact: n > 1,
      comboBirth: isFocus ? comboBirth : 0,
      comboDelta: isFocus ? comboDelta : null,
      comboLabel: isFocus ? comboLabel : null,
      now,
      lane: index + 1,
    });
  });
}

function liveVerdictCounts(board: EvaluateBoard): VerdictCounts {
  if (board.verdictCounts && typeof board.verdictCounts === "object") {
    return board.verdictCounts;
  }
  return countVerdicts(board.rows || []);
}

function paintEvaluatePanel(
  ctx: CanvasRenderingContext2D,
  {
    x,
    y,
    w,
    h,
    board,
    compact,
    comboBirth,
    comboDelta,
    comboLabel,
    now,
    lane,
  }: PanelPaintSpec,
): void {
  ctx.fillStyle = board.finished ? "rgba(30, 41, 59, 0.55)" : "rgba(30, 27, 75, 0.65)";
  ctx.fillRect(x, y, w, h);
  ctx.strokeStyle = board.finished
    ? "rgba(148, 163, 184, 0.35)"
    : "rgba(167, 139, 250, 0.65)";
  ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);

  const inset = 10;
  const meterH = compact ? 58 : 74;
  ctx.fillStyle = "#c4b5fd";
  ctx.font = compact ? "600 10px sans-serif" : "600 12px sans-serif";
  const title =
    `L${lane} · ${board.sheetId || "sheet"}` + (board.finished ? " · done" : " · live");
  ctx.fillText(title.slice(0, compact ? 28 : 40), x + inset, y + 16);

  const scoreText = board.score == null ? "—" : formatScore(board.score);
  const verdicts = liveVerdictCounts(board);
  let popScale = 1;
  let popAlpha = 0;
  let smokeRise = 0;
  if (comboBirth && (comboDelta != null || comboLabel)) {
    const age = Math.max(0, now - comboBirth);
    if (age < 1100) {
      const t = age / 1100;
      popScale = 1 + 0.28 * Math.sin(Math.min(1, t * 1.35) * Math.PI);
      popAlpha = t < 0.45 ? 1 : 1 - (t - 0.45) / 0.55;
      smokeRise = t * (compact ? 22 : 30);
    }
  }
  const scoreOriginX = x + inset + 2;
  const scoreBaselineY = y + (compact ? 40 : 48);
  const scoreFont = compact
    ? "800 22px ui-monospace, monospace"
    : "800 32px ui-monospace, monospace";
  ctx.font = scoreFont;
  const scoreWidth = ctx.measureText(scoreText).width * popScale;
  ctx.save();
  ctx.translate(scoreOriginX, scoreBaselineY);
  ctx.scale(popScale, popScale);
  ctx.fillStyle = "#f8fafc";
  ctx.font = scoreFont;
  ctx.fillText(scoreText, 0, 0);
  ctx.restore();

  // Live correct / incorrect / unmarked beside the score (Python emit when present).
  const verdictLineY = y + (compact ? 54 : 64);
  ctx.font = compact
    ? "700 10px ui-monospace, monospace"
    : "700 12px ui-monospace, monospace";
  let vx = x + inset + 2;
  const verdictBits: [Verdict, string, number][] = [
    ["correct", "✓", Number(verdicts.correct || 0)],
    ["incorrect", "✗", Number(verdicts.incorrect || 0)],
    ["unmarked", "○", Number(verdicts.unmarked || 0)],
  ];
  for (const [key, mark, n] of verdictBits) {
    ctx.fillStyle = VERDICT_COLORS[key];
    const bit = `${mark}${n}`;
    ctx.fillText(bit, vx, verdictLineY);
    vx += ctx.measureText(bit).width + (compact ? 8 : 12);
  }

  // Delta smoke: bottom-right of the score glyph box, then rise.
  if (popAlpha > 0.05 && (comboLabel || comboDelta != null)) {
    const smoke =
      comboLabel || `${comboDelta! >= 0 ? "+" : ""}${formatScore(comboDelta)}`;
    ctx.globalAlpha = popAlpha;
    ctx.fillStyle =
      Number(comboDelta) > 0
        ? "#4ade80"
        : Number(comboDelta) < 0
          ? "#f87171"
          : "#e2e8f0";
    ctx.font = compact
      ? "700 11px ui-monospace, monospace"
      : "700 13px ui-monospace, monospace";
    const smokeW = ctx.measureText(smoke).width;
    const smokeX = scoreOriginX + Math.max(scoreWidth, 8) - smokeW;
    const smokeY = scoreBaselineY - smokeRise;
    ctx.fillText(smoke, smokeX, smokeY);
    ctx.globalAlpha = 1;
  }

  ctx.fillStyle = "#a78bfa";
  ctx.font = "10px sans-serif";
  ctx.fillText(
    `${board.rows.length}${board.questionCount ? `/${board.questionCount}` : ""}q`,
    x + w - 56,
    y + 16,
  );

  const bodyTop = y + meterH + 6;
  const bodyBottomPad = 10;
  const bodyH = Math.max(40, h - meterH - bodyBottomPad - 6);
  const hasRows = board.rows.length > 0;
  const sections = Array.isArray(board.sectionScores) ? board.sectionScores : [];
  const sectionH =
    !compact && sections.length
      ? Math.min(28 + sections.length * 14, Math.floor(bodyH * 0.22))
      : 0;
  // Live cumulative chart sits at the top of the body (above the question table).
  const chartH = hasRows
    ? Math.min(compact ? 72 : 110, Math.floor(bodyH * (compact ? 0.32 : 0.36)))
    : 0;
  const chartGap = hasRows ? 8 : 0;
  const sectionGap = sectionH ? 6 : 0;
  const tableTop = bodyTop + chartH + chartGap + sectionH + sectionGap;
  const tableH = bodyH - chartH - chartGap - sectionH - sectionGap;
  // Full-width table — top ✓/✗/○ counts already cover tallies; no side verdict panel.
  const tableW = w - inset * 2;

  if (hasRows) {
    paintCumulativeGraph(ctx, {
      x: x + inset,
      y: bodyTop,
      w: w - inset * 2,
      h: chartH,
      rows: board.rows,
      counts: verdicts,
    });
  }

  if (sectionH) {
    paintSectionScores(ctx, {
      x: x + inset,
      y: bodyTop + chartH + chartGap,
      w: w - inset * 2,
      h: sectionH,
      sections,
    });
  }

  if (hasRows) {
    paintQuestionTable(ctx, {
      x: x + inset,
      y: tableTop,
      w: tableW,
      h: tableH,
      rows: board.rows,
      compact,
    });
  } else {
    ctx.fillStyle = "#94a3b8";
    ctx.font = "12px sans-serif";
    ctx.fillText("waiting…", x + inset + 4, bodyTop + bodyH / 2);
  }
}

export function countVerdicts(
  rows: readonly { verdict?: string }[],
): Record<Verdict, number> {
  const counts = { correct: 0, incorrect: 0, unmarked: 0 };
  const isCounted = (verdict: string | undefined): verdict is Verdict =>
    String(verdict) in counts;
  for (const row of rows) {
    const key = isCounted(row.verdict) ? row.verdict : "unmarked";
    counts[key] += 1;
  }
  return counts;
}

function paintQuestionTable(
  ctx: CanvasRenderingContext2D,
  {
    x,
    y,
    w,
    h,
    rows,
    compact = false,
  }: Box & { rows: readonly EvaluateRow[]; compact?: boolean },
): void {
  ctx.fillStyle = "rgba(15, 23, 42, 0.55)";
  ctx.fillRect(x, y, w, h);
  ctx.strokeStyle = "rgba(148, 163, 184, 0.35)";
  ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);

  const headerH = 18;
  const rowH = compact ? 14 : 16;
  const cols = compact
    ? [
        { key: "question", label: "Q", width: 0.2 },
        { key: "verdict", label: "verdict", width: 0.36 },
        { key: "delta", label: "Δ", width: 0.2 },
        { key: "score", label: "sc", width: 0.24 },
      ]
    : [
        { key: "question", label: "Q", width: 0.14 },
        { key: "marked", label: "mk", width: 0.1 },
        { key: "answer", label: "ans", width: 0.14 },
        { key: "verdict", label: "verdict", width: 0.28 },
        { key: "delta", label: "Δ", width: 0.12 },
        { key: "score", label: "score", width: 0.22 },
      ];
  ctx.fillStyle = "#cbd5e1";
  ctx.font = "600 9px sans-serif";
  let cx = x + 4;
  for (const col of cols) {
    const cw = (w - 8) * col.width;
    ctx.fillText(col.label, cx, y + 12);
    cx += cw;
  }

  const visible = Math.max(1, Math.floor((h - headerH - 4) / rowH));
  const start = Math.max(0, rows.length - visible);
  const slice = rows.slice(start);
  slice.forEach((row, i) => {
    const yy = y + headerH + 2 + i * rowH;
    if (i % 2 === 0) {
      ctx.fillStyle = "rgba(51, 65, 85, 0.35)";
      ctx.fillRect(x + 2, yy - 10, w - 4, rowH);
    }
    const color = VERDICT_COLORS[row.verdict] || VERDICT_COLORS.unmarked;
    ctx.fillStyle = color;
    ctx.fillRect(x + 2, yy - 9, 3, rowH - 2);
    ctx.font = "9px ui-monospace, monospace";
    let px = x + 4;
    const values = compact
      ? [
          String(row.question),
          String(row.verdict || ""),
          formatSigned(row.delta),
          formatScore(row.score),
        ]
      : [
          String(row.question),
          String(row.marked ?? ""),
          String(row.answer ?? ""),
          String(row.verdict || ""),
          formatSigned(row.delta),
          formatScore(row.score),
        ];
    values.forEach((text, ci) => {
      const cw = (w - 8) * cols[ci]!.width;
      ctx.fillStyle = (compact ? ci === 1 : ci === 3) ? color : "#e2e8f0";
      ctx.fillText(fitCanvasText(ctx, text, cw - 2), px, yy);
      px += cw;
    });
  });
}

/** Clip a label to a column width without hard-coding character counts. */
function fitCanvasText(
  ctx: CanvasRenderingContext2D,
  text: string,
  maxWidth: number,
): string {
  const raw = String(text ?? "");
  if (!raw || maxWidth <= 4) return "";
  if (ctx.measureText(raw).width <= maxWidth) return raw;
  let lo = 0;
  let hi = raw.length;
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2);
    const trial = `${raw.slice(0, mid)}…`;
    if (ctx.measureText(trial).width <= maxWidth) lo = mid;
    else hi = mid - 1;
  }
  return lo <= 0 ? "…" : `${raw.slice(0, lo)}…`;
}

function paintSectionScores(
  ctx: CanvasRenderingContext2D,
  { x, y, w, h, sections }: Box & { sections: readonly SectionScore[] },
): void {
  ctx.fillStyle = "rgba(15, 23, 42, 0.45)";
  ctx.fillRect(x, y, w, h);
  ctx.strokeStyle = "rgba(148, 163, 184, 0.35)";
  ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);
  ctx.fillStyle = "#c4b5fd";
  ctx.font = "600 9px sans-serif";
  ctx.fillText("section scores", x + 6, y + 12);
  ctx.font = "9px ui-monospace, monospace";
  const rowH = 13;
  const visible = Math.max(1, Math.floor((h - 16) / rowH));
  sections.slice(0, visible).forEach((section, index) => {
    const yy = y + 16 + index * rowH;
    const name = String(section.section || section.name || `S${index + 1}`);
    const score = formatScore(section.score);
    const qn = section.question_count != null ? ` · ${section.question_count}q` : "";
    ctx.fillStyle = "#e2e8f0";
    ctx.fillText(`${name}: ${score}${qn}`.slice(0, 42), x + 6, yy);
  });
}

export interface EvaluateSheetTable {
  sections: string | null;
  caption: string;
  rows: {
    key: string;
    question: string;
    marked: string;
    answer: string;
    verdict: string;
    color: string;
    delta: string;
    score: string;
  }[];
}

/** Faceplate sheet table — scrollable (the canvas table only tails). */
export function evaluateSheetTable(
  board: EvaluateBoard | null | undefined,
  { maxRows = 200 }: { maxRows?: number } = {},
): EvaluateSheetTable | null {
  if (!board?.rows?.length) return null;
  const sections = Array.isArray(board.sectionScores) ? board.sectionScores : [];
  const rows = board.rows.slice(-maxRows);
  const sheetLabel = board.sheetId ? ` · ${board.sheetId}` : "";
  return {
    sections: sections.length
      ? `sections: ${sections
          .map((s) => `${s.section || s.name || "?"}=${formatScore(s.score)}`)
          .join(" · ")}`
      : null,
    caption: `sheet table${sheetLabel} (last ${rows.length}/${board.rows.length}; ↑↓ scroll)`,
    rows: rows.map((row, index) => ({
      key: `${row.seq}:${index}`,
      question: String(row.question),
      marked: String(row.marked ?? ""),
      answer: String(row.answer ?? ""),
      verdict: String(row.verdict || ""),
      color: VERDICT_COLORS[row.verdict] || VERDICT_COLORS.unmarked,
      delta: formatSigned(row.delta),
      score: formatScore(row.score),
    })),
  };
}

function paintCumulativeGraph(
  ctx: CanvasRenderingContext2D,
  {
    x,
    y,
    w,
    h,
    rows,
    counts = null,
  }: Box & { rows: readonly EvaluateRow[]; counts?: VerdictCounts | null },
): void {
  ctx.fillStyle = "rgba(15, 23, 42, 0.45)";
  ctx.fillRect(x, y, w, h);
  ctx.strokeStyle = "rgba(148, 163, 184, 0.35)";
  ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);
  ctx.fillStyle = "#c4b5fd";
  ctx.font = "600 9px sans-serif";
  ctx.fillText("live score + verdicts", x + 6, y + 12);

  if (!rows.length) return;
  const pad = { l: 12, r: 10, t: 22, b: 14 };
  const plotW = Math.max(40, w - pad.l - pad.r);
  const plotH = h - pad.t - pad.b;
  const scores = rows.map((r) => r.score);
  const minS = Math.min(0, ...scores);
  const maxS = Math.max(1, ...scores);
  const span = maxS - minS || 1;

  // Verdict bars drawn behind the score polyline (same plot, not a side strip).
  const live = counts || countVerdicts(rows);
  const entries = VERDICT_KEYS.map((key): [Verdict, number] => [
    key,
    Number(live?.[key] || 0),
  ]);
  const maxN = Math.max(1, ...entries.map(([, n]) => n));
  const colW = plotW / 3;
  entries.forEach(([key, n], i) => {
    const bh = (n / maxN) * (plotH - 2);
    const px = x + pad.l + i * colW;
    const py = y + pad.t + plotH - bh;
    ctx.fillStyle = VERDICT_COLORS[key];
    ctx.globalAlpha = 0.28;
    ctx.fillRect(px + 2, py, Math.max(4, colW - 4), Math.max(0, bh));
    ctx.globalAlpha = 1;
    ctx.fillStyle = VERDICT_COLORS[key];
    ctx.font = "8px sans-serif";
    ctx.fillText(`${key[0]}${n}`, px + 4, y + pad.t + plotH + 10);
  });

  ctx.beginPath();
  rows.forEach((row, i) => {
    const px =
      x + pad.l + (rows.length === 1 ? plotW / 2 : (i / (rows.length - 1)) * plotW);
    const py = y + pad.t + plotH - ((row.score - minS) / span) * plotH;
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  });
  ctx.strokeStyle = "#a78bfa";
  ctx.lineWidth = 2.2;
  ctx.stroke();

  if (minS < 0 && maxS > 0) {
    const zy = y + pad.t + plotH - ((0 - minS) / span) * plotH;
    ctx.strokeStyle = "rgba(148, 163, 184, 0.4)";
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(x + pad.l, zy);
    ctx.lineTo(x + pad.l + plotW, zy);
    ctx.stroke();
    ctx.setLineDash([]);
  }
}

function formatScore(value: unknown): string {
  const n = Number(value);
  if (!Number.isFinite(n)) return "—";
  return Number.isInteger(n) ? String(n) : n.toFixed(2);
}

function formatSigned(value: unknown): string {
  const n = Number(value);
  if (!Number.isFinite(n)) return "—";
  const body = Number.isInteger(n) ? String(Math.abs(n)) : Math.abs(n).toFixed(2);
  if (n > 0) return `+${body}`;
  if (n < 0) return `-${body}`;
  return "0";
}
