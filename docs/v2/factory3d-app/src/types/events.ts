/**
 * Recorded factory3d NDJSON event shapes (Python EventTrace / live_sink).
 * Prefer these over `any` when reading attrs, scrubbing, or painting HUD.
 */

import type { OpenString } from "./openString.ts";
import type { RouteAttrs, RoutedSheetMeta } from "./attrs.ts";
import type { BayId, SinkStationId } from "./bays.ts";

export type EventStatus = "started" | "finished" | "point" | OpenString;

/** Core span / point event from a recorded run. */
export interface FactoryEvent {
  seq?: number;
  kind: string;
  status?: EventStatus;
  span_id?: string;
  parent_id?: string | null;
  sheet_id?: string | null;
  field_id?: string | null;
  bay?: BayId | null;
  destination?: SinkStationId | OpenString | null;
  output_path?: string | null;
  duration_s?: number | null;
  ts?: number | string | null;
  attrs?: FactoryEventAttrs | null;
  child_ids?: string[];
  /** Run shape, on the started `omr.directory.process` event. */
  sheets_planned?: number;
  max_parallel_workers?: number;
  sheet_workers?: number;
  max_parallel_fields?: number;
  rendezvous_at_detect?: boolean;
}

/** One span folded from its events up to a cursor. */
export interface SpanNode {
  span_id: string;
  kind: string;
  parent_id: string | null;
  status: EventStatus;
  duration_s: number | null;
  sheet_id: string | null;
  field_id: string | null;
  destination: SinkStationId | OpenString | null;
  attrs: FactoryEventAttrs;
  child_ids: string[];
}

/** Attrs bag — known keys typed; remaining keys allowed for forward-compat. */
export interface FactoryEventAttrs extends Partial<RouteAttrs> {
  bay?: BayId;
  phase?: string;
  /** Kind of sheet copy on `located` events, and the bay it advanced from. */
  junction?: string;
  from_bay?: BayId;
  field_id?: string;
  /** Read answer of an interpretation leaf, or its raw text. */
  value?: string | number | boolean | null;
  detected_text?: string | null;
  output_path?: string;
  preprocessor?: string;
  preview_pre?: string;
  preview_post?: string;
  /** The preprocessed sheet image, on the file preprocessing span. */
  preview_sheet?: string;
  preview_steps?: PreviewStepAttr[];
  crop_preview_pre?: string;
  crop_preview_post?: string;
  pre_shape?: number[] | string | null;
  post_shape?: number[] | string | null;
  preview_pre_shape?: number[] | string | null;
  preview_post_shape?: number[] | string | null;
  confidence?: number;
  mean_avg?: number;
  sheet_confidence?: number;
  low_confidence_below?: number;
  /** Evaluate smoke string, e.g. ``q1: A == A | +2``. */
  delta_label?: string;
  /** Running or final schema verdict tallies on question_scored / score_calculation. */
  verdict_counts?: {
    correct?: number;
    incorrect?: number;
    unmarked?: number;
    [key: string]: number | undefined;
  };
  question?: string;
  marked?: string;
  answer?: string;
  verdict?: string;
  delta?: number;
  score?: number;
  [key: string]: unknown;
}

export interface PreviewStepAttr {
  id?: string;
  label?: string;
  path?: string | null;
  shape?: number[] | string | null;
}

export type ProjectedLocations = Record<string, BayId>;

/** Sheet counts per finished field phase. */
export type FieldPhase = "detect" | "interpret" | "produce" | "reduce";

export interface LastRouted {
  destination: SinkStationId | OpenString;
  seq: number;
  sheetId?: string | null;
}

export interface ProjectedL0State {
  locations: ProjectedLocations;
  routedMeta: Record<string, RoutedSheetMeta>;
  processed: Record<SinkStationId, number>;
  planned: number;
  maxParallelWorkers: number;
  sheetWorkers: number;
  maxParallelFields: number;
  rendezvousAtDetect: boolean;
  inFlight: number;
  fieldCounts: Record<FieldPhase, number>;
  avgDuration: number;
  beltScale: number;
  dwellS: number;
  intensity: number;
  lastRouted: LastRouted | null;
  sheetDurations: number[];
  phaseDurations: Record<FieldPhase, number[]>;
  bayLoad: Record<string, number>;
  occupancy: Record<string, number>;
}
