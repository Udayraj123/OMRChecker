/**
 * Bay activity wall-panel paint orchestration + sword/combo anim gates.
 * Boot owns panel Maps, timers, and bayActivityDriver lifetime.
 */
import { isFieldsBay } from "./plant_bays.js";
import {
  collectEvaluateWorkerPanels,
  paintEvaluateScoreboard,
} from "./evaluate_scoreboard.js";
import { paintStrategyLayer } from "./detect_bay_paint.js";

export function panelSwordAnimating(panel, now = performance.now()) {
  if (!panel.thrSwipeBirth) return false;
  return (
    now - panel.thrSwipeBirth < 400 ||
    (panel.thr2SwipeBirth && now - panel.thr2SwipeBirth < 400)
  );
}

export function panelComboAnimating(panel, now = performance.now()) {
  if (panel.bayId !== "evaluate" || !panel.comboBirth) return false;
  return now - panel.comboBirth < 750;
}

/** True when a bay wall should flush during the animate loop. */
export function bayPanelNeedsAnimFlush(panel) {
  return (
    Boolean(panel.pendingEvents) &&
    (panelSwordAnimating(panel) || panelComboAnimating(panel))
  );
}

/**
 * Paint one bay activity canvas texture from events up to cursor.
 *
 * @param {object} panel
 * @param {unknown[]} eventsUpTo
 * @param {number} cursorSeq
 * @param {{
 *   bayActivityDriver: { layersForBay: Function, histBuckets: unknown, meanBarBinSize: unknown, fieldPlotSlots: unknown },
 *   events: unknown[],
 *   activeKindTracks: unknown,
 *   answersSelected: () => boolean,
 *   fieldFlipbook: { entries: unknown[] } | null,
 *   paintFieldFlipbookPage: Function,
 *   runHasEnteredAnswers: (events: unknown[]) => boolean,
 *   projectL0: (seq: number) => { sheetWorkers?: number, maxParallelWorkers?: number },
 *   defaultLowConfidenceBelow: () => number,
 * }} deps
 */
export function paintBayActivityPanel(panel, eventsUpTo, cursorSeq, deps) {
  const {
    bayActivityDriver,
    events,
    activeKindTracks,
    answersSelected,
    fieldFlipbook,
    paintFieldFlipbookPage,
    runHasEnteredAnswers,
    projectL0,
    defaultLowConfidenceBelow,
  } = deps;

  const { ctx, canvas, bayId } = panel;
  const w = canvas.width;
  const h = canvas.height;
  const layers = bayActivityDriver.layersForBay(eventsUpTo, bayId);
  const totalSignals = layers.reduce((n, layer) => n + layer.signals.length, 0);
  panel.lastSignalCount = totalSignals;
  panel.lastCursor = cursorSeq;
  panel.slashes = [];

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "rgba(15, 23, 42, 0.78)";
  ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = "rgba(148, 163, 184, 0.55)";
  ctx.strokeRect(0.5, 0.5, w - 1, h - 1);

  const flipbookActive =
    isFieldsBay(bayId) &&
    answersSelected() &&
    fieldFlipbook &&
    fieldFlipbook.entries.length;
  if (flipbookActive) {
    paintFieldFlipbookPage(
      ctx,
      panel,
      {
        left: 18,
        right: w - 18,
        top: 16,
        bottom: h - 16,
      },
      eventsUpTo,
    );
    panel.texture.needsUpdate = true;
    return;
  }

  if (!layers.length) {
    ctx.fillStyle = "#94a3b8";
    ctx.font = "14px sans-serif";
    ctx.fillText(
      bayId === "evaluate"
        ? "waiting for evaluate score / explanation…"
        : "waiting for mean-intensity plot…",
      18,
      h / 2,
    );
    panel.texture.needsUpdate = true;
    return;
  }

  // Answers host rule progressively reads detect means so the room is not
  // empty before threshold_calculation. Gate the L0 wall until a sheet has
  // actually entered answers — otherwise the wall "runs" while packets sit
  // in detect (placement uses located/bayForKind; panel used detection attrs).
  if (isFieldsBay(bayId)) {
    const onlyProgressive = layers.every(
      (layer) => layer.progressive && !layer.cuts.length,
    );
    if (onlyProgressive && !runHasEnteredAnswers(eventsUpTo)) {
      ctx.fillStyle = "#94a3b8";
      ctx.font = "14px sans-serif";
      ctx.fillText("waiting for sheets to enter fields…", 18, h / 2 - 8);
      ctx.font = "12px sans-serif";
      ctx.fillText(
        "bubble means accumulate on detect · tracks feed this merge",
        18,
        h / 2 + 14,
      );
      panel.texture.needsUpdate = true;
      return;
    }
  }

  if (bayId === "evaluate") {
    // Sticky panels: active sheets first, then recent finished, capped at workers.
    const l0 = projectL0(cursorSeq);
    const configuredWorkers =
      Number(l0.sheetWorkers || 0) || Number(l0.maxParallelWorkers || 0) || 1;
    const maxWorkers = Math.max(1, Math.min(8, configuredWorkers));
    const workerPanels = collectEvaluateWorkerPanels(eventsUpTo, {
      maxWorkers,
      inFlightOnly: false,
    });
    const focus = workerPanels.boards.length
      ? workerPanels.boards[workerPanels.boards.length - 1]
      : null;
    const key = workerPanels.boards
      .map(
        (b) => `${b.sheetId}:${b.rows.length}:${b.lastDeltaSeq}:${b.finished}`,
      )
      .join("|");
    if (focus && focus.lastDeltaSeq > (panel.comboSeq || -1)) {
      panel.comboSeq = focus.lastDeltaSeq;
      panel.comboDelta = focus.lastDelta;
      panel.comboLabel = focus.lastDeltaLabel || null;
      panel.comboBirth = performance.now();
    }
    panel.scoreboardKey = key;
    paintEvaluateScoreboard(ctx, canvas, {
      workerPanels,
      comboBirth: panel.comboBirth,
      comboDelta: panel.comboDelta,
      comboLabel: panel.comboLabel,
      now: performance.now(),
      maxWorkers,
    });
    panel.texture.needsUpdate = true;
    return;
  }

  const bandH = (h - 10) / layers.length;
  layers.forEach((layer, index) => {
    const top = 8 + index * bandH;
    ctx.fillStyle = "#e2e8f0";
    ctx.font = "600 12px sans-serif";
    const title = layer.progressive
      ? `${layer.title} · from detect (awaiting thr)`
      : layer.title;
    ctx.fillText(title, 14, top + 14);
    paintStrategyLayer(
      ctx,
      layer,
      {
        left: 18,
        right: w - 18,
        top: top + 20,
        bottom: top + bandH - 18,
      },
      {
        buckets: bayActivityDriver.histBuckets,
        binSize: bayActivityDriver.meanBarBinSize,
        panel,
        eventsUpTo,
        allEvents: events,
        activeKindTracks,
        fieldPlotSlots: bayActivityDriver.fieldPlotSlots,
        defaultLowConfidenceBelow: defaultLowConfidenceBelow(),
      },
    );
  });

  panel.texture.needsUpdate = true;
}
