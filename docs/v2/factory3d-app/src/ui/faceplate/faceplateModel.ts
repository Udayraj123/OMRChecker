/** Everything under the faceplate hint, as data. */
import { workerCount } from "../../domain/traceSlice.ts";
import type { EvaluateHudSummary } from "../../domain/bayActivity.ts";
import type { SheetConfidence } from "../../domain/l0Packets.ts";
import { routeBadgeClass } from "../../domain/routeEncoding.ts";
import { shortStationLabel } from "../../domain/plantBays.ts";
import type {
  FactoryEvent,
  ProjectedL0State,
  RoutedSheetMeta,
  SpanNode,
} from "../../types/index.ts";
import {
  collectPassWaveBars,
  passWaveRows,
  type PassWaveRow,
} from "../passWaveGantt.ts";
import type { SparkModel } from "../sparkModel.ts";
import { evaluateModel, type EvaluateModel } from "./evaluateModel.ts";
import {
  plantStatsModel,
  type PlantStatsModel,
  type StepDuration,
} from "./plantStats.ts";
import { spanRow, type SpanRow } from "./spanRow.ts";

const MAX_SPAN_ROWS = 60;

export interface SlowFieldRow {
  fieldId: string;
  duration_s: number;
  kind: string;
}

export interface SignalPoint {
  code: string;
  value: number | string | null;
  unit: string | undefined;
}

export interface ConfidenceSummary extends SheetConfidence {
  fieldCount?: number;
  meanField?: number | null;
}

export interface DurationHistogram {
  title: string;
  spark: SparkModel;
}

export interface RouteModel {
  destination: string;
  reason: { text: string; badge: string } | null;
  tail: string;
  diagnosisMessage: string | null;
  multiMarked: { ids: string; more: string } | null;
}

export interface FaceplateBodyModel {
  stats: PlantStatsModel;
  evaluate: EvaluateModel | null;
  baySheets: { label: string; sheetIds: string[] } | null;
  /** Null outside the bubbles room. */
  passWave: { rows: PassWaveRow[]; reduceFinished: boolean } | null;
  route: RouteModel | null;
  confidence: string | null;
  points: { code: string; value: string; unit: string }[];
  histogram: DurationHistogram;
  slow: string[];
  spans: SpanRow[];
  /** Shown when there are no rows, or when rows were cut off. */
  spanNote: string | null;
}

export interface FaceplateSources {
  evaluateHudSummary: (events: FactoryEvent[]) => EvaluateHudSummary;
  topSlowFields: (events: FactoryEvent[], sheetId: string | null) => SlowFieldRow[];
  sheetsAtBay: (state: ProjectedL0State, bayId: string) => string[];
  sheetConfidenceSummary: (
    events: FactoryEvent[],
    sheetId: string,
  ) => ConfidenceSummary;
  latestSignalCentrePoints: (events: FactoryEvent[]) => SignalPoint[];
  durationHistogram: (events: FactoryEvent[]) => DurationHistogram;
  currentStepDuration: (events: FactoryEvent[]) => StepDuration | null;
  maxWallTs: (events: FactoryEvent[]) => string | null;
}

export function faceplateHintText({
  selectedBayId,
  atRoot,
}: {
  selectedBayId: string | null;
  atRoot: boolean;
}) {
  if (selectedBayId && atRoot) {
    return `Inside ${shortStationLabel(selectedBayId)}. Open a sheet below, or Up to leave the room.`;
  }
  return atRoot
    ? "L0 plant. Double-click a sheet or bay to enter its room."
    : "L1 (and nested) spans at this parent. Click a row or a 3D block with children.";
}

export function faceplateLightSignature({
  focusParent,
  selectedBayId,
  nodes,
  intensity,
  cursor,
}: {
  cursor: number;
  focusParent: string | null;
  selectedBayId: string | null;
  nodes: readonly SpanNode[];
  intensity: number;
}) {
  const nodeSig = (nodes || []).map((n) => n.span_id + n.status).join(",");
  return `${focusParent || "root"}:${selectedBayId || ""}:${cursor}:${(nodes || []).length}:${nodeSig}:${Number(intensity).toFixed(2)}`;
}

export function sheetFocusIdFromCrumb(
  focus: { id?: string | null; kind: string } | null | undefined,
  eventsUpTo: readonly FactoryEvent[],
): string | null {
  if (focus?.kind !== "omr.file.process") return null;
  return eventsUpTo.find((e) => e.span_id === focus.id)?.sheet_id || null;
}

function routeModel(meta: RoutedSheetMeta): RouteModel {
  const ids = Array.isArray(meta.multi_marked_field_ids)
    ? meta.multi_marked_field_ids
    : [];
  return {
    destination: `destination ${meta.destination}`,
    reason: meta.route_reason
      ? { text: meta.route_reason, badge: routeBadgeClass(meta) }
      : null,
    tail:
      (meta.diagnosis_code ? ` · ${meta.diagnosis_code}` : "") +
      (meta.output_path ? ` → ${meta.output_path}` : ""),
    diagnosisMessage: meta.diagnosis_message || null,
    multiMarked: ids.length
      ? {
          ids: ids.slice(0, 12).join(", "),
          more: ids.length > 12 ? ` (+${ids.length - 12})` : "",
        }
      : null,
  };
}

export function confidenceText(summary: ConfidenceSummary): string | null {
  if (!summary.fieldCount && summary.sheetConfidence == null) return null;
  const parts = [];
  if (summary.meanField != null) {
    parts.push(`μ_field ${summary.meanField.toFixed(2)} (n=${summary.fieldCount})`);
  }
  if (summary.sheetConfidence != null) {
    parts.push(`sheet ${summary.sheetConfidence.toFixed(2)}`);
  }
  if (summary.lowBelow != null) parts.push(`low<${summary.lowBelow}`);
  return `confidence ${parts.join(" · ")}`;
}

function pointRow({ code, value, unit }: SignalPoint) {
  const display =
    typeof value === "number"
      ? value.toFixed(Math.abs(value) >= 10 ? 1 : 3)
      : String(value);
  return { code, value: display, unit: unit ?? "" };
}

function spanList(nodes: readonly SpanNode[], cursorSeq: number) {
  const shown = nodes.slice(0, MAX_SPAN_ROWS);
  let spanNote: string | null = null;
  if (!shown.length) spanNote = `No child spans up to seq ${cursorSeq}.`;
  else if (nodes.length > shown.length) {
    spanNote = `Showing ${shown.length} of ${nodes.length} spans.`;
  }
  return { spans: shown.map(spanRow), spanNote };
}

export interface FaceplateBodyInput {
  state: ProjectedL0State;
  eventsUpTo: FactoryEvent[];
  nodes: readonly SpanNode[];
  cursor: number;
  selectedBayId: string | null;
  plantIncludesEvaluate: boolean;
  activeKindTracks: readonly string[];
  bubblesRoomSelected: boolean;
  sheetFocus: string | null;
  evalFocusSheetId: string | null;
}

/** `evalFocusSheetId` comes back moved when its sheet left the boards. */
export function buildFaceplateBody(
  input: FaceplateBodyInput,
  sources: FaceplateSources,
): { body: FaceplateBodyModel; evalFocusSheetId: string | null } {
  const { state, eventsUpTo, selectedBayId, sheetFocus } = input;
  let { evalFocusSheetId } = input;
  let evaluate: EvaluateModel | null = null;
  if (input.plantIncludesEvaluate && selectedBayId === "evaluate") {
    const built = evaluateModel({
      events: eventsUpTo,
      evalHud: sources.evaluateHudSummary(eventsUpTo),
      workers: workerCount(state, 1),
      focusSheetId: evalFocusSheetId,
    });
    evaluate = built.model;
    evalFocusSheetId = built.focusSheetId;
  }
  const wave = input.bubblesRoomSelected
    ? collectPassWaveBars(eventsUpTo, { sheetId: sheetFocus || null })
    : null;
  const meta = sheetFocus ? state.routedMeta[sheetFocus] : null;
  const body: FaceplateBodyModel = {
    stats: plantStatsModel({
      state,
      wallAtCursor: sources.maxWallTs(eventsUpTo),
      step: sources.currentStepDuration(eventsUpTo),
      plantIncludesEvaluate: input.plantIncludesEvaluate,
      activeKindTracks: input.activeKindTracks,
    }),
    evaluate,
    baySheets: selectedBayId
      ? {
          label: shortStationLabel(selectedBayId),
          sheetIds: sources.sheetsAtBay(state, selectedBayId),
        }
      : null,
    passWave: wave && {
      rows: passWaveRows(wave),
      reduceFinished: wave.reduceFinished,
    },
    route: meta ? routeModel(meta) : null,
    confidence: sheetFocus
      ? confidenceText(sources.sheetConfidenceSummary(eventsUpTo, sheetFocus))
      : null,
    points: sources.latestSignalCentrePoints(eventsUpTo).map(pointRow),
    histogram: sources.durationHistogram(eventsUpTo),
    slow: sources
      .topSlowFields(eventsUpTo, sheetFocus)
      .map((row) => `${row.fieldId} · ${row.duration_s.toFixed(4)}s · ${row.kind}`),
    ...spanList(input.nodes, input.cursor),
  };
  return { body, evalFocusSheetId };
}
