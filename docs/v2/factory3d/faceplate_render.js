/**
 * Faceplate signature, header-bit assembly, and click/scroll wiring.
 * Boot owns DOM element refs and drill/renderFrame side effects.
 */
import {
  faceplateBaySheetsHtml,
  faceplateConfidenceHtml,
  faceplateEvalScoreHtml,
  faceplateEvalTabsHtml,
  faceplatePassWaveHtml,
  faceplatePlantStatsHtml,
  faceplatePointsHtml,
  faceplateRouteMetaHtml,
  faceplateSlowFieldsHtml,
  faceplateSpanListHtml,
} from "./faceplate_html.js";
import {
  collectEvaluateScoreboard,
  collectEvaluateWorkerPanels,
} from "./evaluate_scoreboard.js";
import { collectPassWaveBars } from "./pass_wave_gantt.js";

export function faceplateLightSignature({
  focusParent,
  selectedBayId,
  nodes,
  intensity,
}) {
  const nodeSig = (nodes || []).map((n) => n.span_id + n.status).join(",");
  return `${focusParent || "root"}:${selectedBayId || ""}:${(nodes || []).length}:${nodeSig}:${Number(intensity).toFixed(2)}`;
}

export function sheetFocusIdFromCrumb(focus, eventsUpTo) {
  if (!focus || focus.kind !== "omr.file.process") return null;
  return (
    (eventsUpTo.find((e) => e.span_id === focus.id) || {}).sheet_id || null
  );
}

/** Pick a stable eval focus sheet among boards; prefers current when still present. */
export function resolveEvalFocusSheetId(currentId, boards) {
  const list = boards || [];
  if (currentId && list.some((board) => board.sheetId === currentId)) {
    return currentId;
  }
  return list[list.length - 1]?.sheetId || null;
}

/** Cycle eval focus among board sheet ids; returns next id or null. */
export function cycleEvalFocusSheetId(currentId, boardIds, delta) {
  const ids = (boardIds || []).filter(Boolean);
  if (ids.length < 2) return null;
  let index = Math.max(0, ids.indexOf(currentId));
  index = (index + Number(delta) + ids.length) % ids.length;
  return ids[index];
}

/**
 * Build faceplate header HTML fragments (stats, eval, bay sheets, route, …).
 * May update eval focus via callback when the previous focus left the board set.
 *
 * @returns {string[]}
 */
export function buildFaceplateHeaderBits({
  state,
  eventsUpTo,
  selectedBayId,
  plantIncludesEvaluate,
  activeKindTracks,
  answersSelected,
  sheetFocus,
  evalFocusSheetId,
  setEvalFocusSheetId,
  evaluateHudSummary,
  topSlowFields,
  sheetsAtBay,
  sheetConfidenceSummary,
  latestSignalCentrePoints,
  histogramSpark,
  currentStepDuration,
  maxWallTs,
}) {
  const step = currentStepDuration(eventsUpTo);
  const wallAtCursor = maxWallTs(eventsUpTo);
  const meta =
    sheetFocus && state.routedMeta[sheetFocus]
      ? state.routedMeta[sheetFocus]
      : null;
  const slow = topSlowFields(eventsUpTo, sheetFocus);
  const headerBits = faceplatePlantStatsHtml({
    state,
    wallAtCursor,
    step,
    plantIncludesEvaluate,
    activeKindTracks,
  });

  if (plantIncludesEvaluate && selectedBayId === "evaluate") {
    const evalHud = evaluateHudSummary(eventsUpTo);
    const configuredWorkers =
      Number(state.sheetWorkers || 0) ||
      Number(state.maxParallelWorkers || 0) ||
      1;
    const panels = collectEvaluateWorkerPanels(eventsUpTo, {
      maxWorkers: Math.max(1, Math.min(8, configuredWorkers)),
      inFlightOnly: false,
    });
    // Faceplate falls back to latest scoreboard when no sheet is mid-evaluate.
    const boards = panels.boards.length
      ? panels.boards
      : [collectEvaluateScoreboard(eventsUpTo)];
    const nextFocus = resolveEvalFocusSheetId(evalFocusSheetId, boards);
    if (nextFocus !== evalFocusSheetId && setEvalFocusSheetId) {
      setEvalFocusSheetId(nextFocus);
    }
    const focusId = nextFocus;
    const board =
      boards.find((row) => row.sheetId === focusId) ||
      boards[boards.length - 1];
    const tabs = faceplateEvalTabsHtml(boards, focusId);
    if (tabs) headerBits.push(tabs);
    // Canvas wall tails the latest rows; faceplate HTML table scrolls the sheet.
    headerBits.push(...faceplateEvalScoreHtml({ evalHud, board, panels }));
  }

  if (selectedBayId) {
    headerBits.push(
      ...faceplateBaySheetsHtml(
        selectedBayId,
        sheetsAtBay(state, selectedBayId),
      ),
    );
  }
  if (answersSelected || selectedBayId === "detect") {
    const waveBoard = collectPassWaveBars(eventsUpTo, {
      sheetId: sheetFocus || null,
    });
    headerBits.push(faceplatePassWaveHtml(waveBoard));
  }
  if (meta) {
    headerBits.push(...faceplateRouteMetaHtml(meta));
  }
  if (sheetFocus) {
    const confHtml = faceplateConfidenceHtml(
      sheetConfidenceSummary(eventsUpTo, sheetFocus),
    );
    if (confHtml) headerBits.push(confHtml);
  }
  const pointsHtml = faceplatePointsHtml(latestSignalCentrePoints(eventsUpTo));
  if (pointsHtml) headerBits.push(pointsHtml);
  headerBits.push(histogramSpark(eventsUpTo));
  const slowHtml = faceplateSlowFieldsHtml(slow);
  if (slowHtml) headerBits.push(slowHtml);
  return headerBits;
}

export function faceplateChildrenHtml(headerBits, nodes, cursorSeq) {
  return (headerBits || []).join("") + faceplateSpanListHtml(nodes, cursorSeq);
}

/**
 * Wire data-sheet / data-eval-sheet / data-span buttons under the children list.
 */
export function wireFaceplateChildrenClicks(
  childrenListEl,
  { onSheet, onEvalSheet, onSpan },
) {
  if (!childrenListEl) return;
  childrenListEl.querySelectorAll("button[data-sheet]").forEach((button) => {
    button.onclick = () => {
      if (onSheet) onSheet(button.getAttribute("data-sheet"));
    };
  });
  childrenListEl
    .querySelectorAll("button[data-eval-sheet]")
    .forEach((button) => {
      button.onclick = () => {
        if (onEvalSheet) onEvalSheet(button.getAttribute("data-eval-sheet"));
      };
    });
  childrenListEl.querySelectorAll("button[data-span]").forEach((button) => {
    button.onclick = () => {
      if (onSpan) onSpan(button.dataset.span);
    };
  });
}

export function captureFaceplateScroll(faceplateEl, childrenListEl) {
  const prevTable =
    childrenListEl && childrenListEl.querySelector(".eval-table-wrap");
  return {
    faceScrollTop: faceplateEl ? faceplateEl.scrollTop : 0,
    evalTableScrollTop: prevTable ? prevTable.scrollTop : null,
  };
}

export function restoreFaceplateScroll(
  faceplateEl,
  childrenListEl,
  { faceScrollTop = 0, evalTableScrollTop = 0 } = {},
  onEvalTableScroll,
) {
  const tableWrap =
    childrenListEl && childrenListEl.querySelector(".eval-table-wrap");
  if (tableWrap) {
    tableWrap.scrollTop = evalTableScrollTop || 0;
    if (onEvalTableScroll) {
      tableWrap.onscroll = () => onEvalTableScroll(tableWrap.scrollTop);
    }
  }
  if (faceplateEl) faceplateEl.scrollTop = faceScrollTop || 0;
}

/** Scroll the evaluate sheet table by approximate row steps. */
export function scrollEvalSheetTableByRows(
  childrenListEl,
  deltaRows,
  rowH = 22,
) {
  const wrap =
    childrenListEl && childrenListEl.querySelector(".eval-table-wrap");
  if (!wrap) return null;
  wrap.scrollTop = Math.max(0, wrap.scrollTop + Number(deltaRows) * rowH);
  return wrap.scrollTop;
}
