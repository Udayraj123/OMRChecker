/**
 * Bay activity wall-panel paint orchestration + sword/combo anim gates.
 * Boot owns panel Maps, timers, and bayActivityDriver lifetime.
 */
import {
  isBubblesInterpretBay,
  isCollectorBay,
  isKindBay,
} from "../domain/plantBays.ts";
import { workerCount } from "../domain/traceSlice.ts";
import { collectMergeSummary, paintCollectorMerge } from "./collectorMerge.ts";
import {
  collectEvaluateWorkerPanels,
  paintEvaluateScoreboard,
} from "./evaluateScoreboard.ts";
import {
  paintStrategyLayer,
  type PlotRect,
  type ThresholdPanel,
} from "./detectBayPaint.ts";
import type { FieldFlipbook } from "./fieldFlipbook.ts";
import type { BayActivityDriver } from "../domain/bayActivity.ts";
import type { FactoryEvent, ProjectedL0State } from "../types/index.ts";

/** Paint state of one bay wall; the owner adds its mesh and paint timers. */
export interface BayPanel extends ThresholdPanel {
  bayId: string;
  canvas: Pick<HTMLCanvasElement, "width" | "height">;
  ctx: CanvasRenderingContext2D;
  texture: { needsUpdate: boolean };
  slashes: unknown[];
  lastCursor: number;
  lastSignalCount: number;
  pendingEvents: readonly FactoryEvent[] | null;
  scoreboardKey: string;
  comboSeq: number;
  comboDelta: number | null;
  comboLabel?: string | null;
}

export interface BayPaintDeps<P extends BayPanel = BayPanel> {
  bayActivityDriver: BayActivityDriver;
  events: readonly FactoryEvent[];
  activeKindTracks: readonly string[];
  bubblesRoomSelected: () => boolean;
  fieldFlipbook: Pick<FieldFlipbook, "entries"> | null;
  paintFieldFlipbookPage: (
    ctx: CanvasRenderingContext2D,
    panel: P,
    plot: PlotRect,
    eventsUpTo: readonly FactoryEvent[],
  ) => unknown;
  runHasEnteredKindBays: (events: readonly FactoryEvent[]) => boolean;
  projectL0: (
    seq: number,
  ) => Partial<Pick<ProjectedL0State, "sheetWorkers" | "maxParallelWorkers">>;
  defaultLowConfidenceBelow: () => number;
}

/** True while any animation armed on this panel is still waiting or playing. */
export function panelAnimating(panel: Pick<BayPanel, "anim">): boolean {
  return panel.anim.isAnimating();
}

/** True when a bay wall should flush during the animate loop. */
export function bayPanelNeedsAnimFlush(
  panel: Pick<BayPanel, "anim" | "pendingEvents">,
): boolean {
  return Boolean(panel.pendingEvents) && panelAnimating(panel);
}

/** Sheet of the newest interpreted field at or before the cursor. */
function latestMergedSheet(
  events: readonly FactoryEvent[],
  cursorSeq: number,
): string | null {
  let sheetId: string | null = null;
  for (const event of events || []) {
    if ((event.seq || 0) > cursorSeq) break;
    if (
      event.status === "finished" &&
      event.field_id &&
      event.sheet_id &&
      String(event.kind || "").startsWith("omr.file.interpretation.")
    ) {
      sheetId = event.sheet_id;
    }
  }
  return sheetId;
}

/** Paint one bay activity canvas texture from events up to cursor. */
export function paintBayActivityPanel<P extends BayPanel>(
  panel: P,
  eventsUpTo: readonly FactoryEvent[],
  cursorSeq: number,
  deps: BayPaintDeps<P>,
): void {
  const {
    bayActivityDriver,
    events,
    activeKindTracks,
    bubblesRoomSelected,
    fieldFlipbook,
    paintFieldFlipbookPage,
    runHasEnteredKindBays,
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
    isBubblesInterpretBay(bayId) &&
    bubblesRoomSelected() &&
    fieldFlipbook?.entries.length;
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

  if (isCollectorBay(bayId)) {
    const summary = collectMergeSummary(
      events,
      activeKindTracks,
      latestMergedSheet(events, cursorSeq),
      cursorSeq,
    );
    paintCollectorMerge(
      ctx,
      { left: 18, top: 24 },
      summary,
      latestMergedSheet(events, cursorSeq),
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

  // The bubbles bay reads detection means progressively so its wall is not
  // empty before threshold_calculation. Hold it until a sheet has entered a
  // kind bay, otherwise the wall "runs" while packets still sit in detect.
  if (isKindBay(bayId)) {
    const onlyProgressive = layers.every(
      (layer) => layer.progressive && !layer.cuts.length,
    );
    if (onlyProgressive && !runHasEnteredKindBays(eventsUpTo)) {
      ctx.fillStyle = "#94a3b8";
      ctx.font = "14px sans-serif";
      ctx.fillText("waiting for sheets to enter this bay…", 18, h / 2 - 8);
      ctx.font = "12px sans-serif";
      ctx.fillText(
        "field means accumulate as the sheet is worked here",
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
    const maxWorkers = Math.max(1, Math.min(8, workerCount(l0, 1)));
    const workerPanels = collectEvaluateWorkerPanels(eventsUpTo, {
      maxWorkers,
      inFlightOnly: false,
    });
    const focus = workerPanels.boards.length
      ? workerPanels.boards[workerPanels.boards.length - 1]!
      : null;
    const key = workerPanels.boards
      .map((b) => `${b.sheetId}:${b.rows.length}:${b.lastDeltaSeq}:${b.finished}`)
      .join("|");
    if (focus && focus.lastDeltaSeq > (panel.comboSeq || -1)) {
      panel.comboSeq = focus.lastDeltaSeq;
      panel.comboDelta = focus.lastDelta;
      panel.comboLabel = focus.lastDeltaLabel || null;
    }
    panel.scoreboardKey = key;
    paintEvaluateScoreboard(ctx, canvas, {
      workerPanels,
      comboBirth:
        panel.comboSeq >= 0
          ? panel.anim.birthOf("evaluateCombo", String(panel.comboSeq))
          : 0,
      comboDelta: panel.comboDelta,
      comboLabel: panel.comboLabel,
      now: panel.anim.now(),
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
