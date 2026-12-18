/**
 * Recorded factory3d NDJSON event shapes (Python EventTrace / live_sink).
 * Prefer these over `any` when reading attrs, scrubbing, or painting HUD.
 */

import type { RouteAttrs, RoutedSheetMeta } from "./attrs";
import type { BayId, SinkStationId } from "./bays";

export type EventStatus = "started" | "finished" | "point" | string;

/** Core span / point event from a recorded run. */
export interface FactoryEvent {
  seq?: number;
  kind: string;
  status?: EventStatus;
  span_id?: string;
  parent_span_id?: string | null;
  sheet_id?: string | null;
  field_id?: string | null;
  bay?: BayId | string | null;
  destination?: SinkStationId | string | null;
  output_path?: string | null;
  duration_s?: number | null;
  ts?: number | string | null;
  attrs?: FactoryEventAttrs | null;
  child_ids?: string[];
}

/** Attrs bag — known keys typed; remaining keys allowed for forward-compat. */
export interface FactoryEventAttrs extends Partial<RouteAttrs> {
  bay?: BayId | string;
  phase?: string;
  output_path?: string;
  preprocessor?: string;
  preview_pre?: string;
  preview_post?: string;
  preview_steps?: PreviewStepAttr[];
  crop_preview_pre?: string;
  crop_preview_post?: string;
  pre_shape?: number[] | string | null;
  post_shape?: number[] | string | null;
  preview_pre_shape?: number[] | string | null;
  preview_post_shape?: number[] | string | null;
  confidence?: number;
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

export interface ProjectedLocations {
  [sheetId: string]: BayId | string;
}

export interface ProjectedL0State {
  locations: ProjectedLocations;
  routedMeta: Record<string, RoutedSheetMeta>;
  processed: Record<SinkStationId, number>;
  planned?: number;
  inFlight?: number;
  occupancy?: Record<string, number>;
  bayLoad?: Record<string, number>;
  intensity?: number;
  beltScale?: number;
  lastRouted?: {
    destination: SinkStationId | string;
    seq: number;
    sheetId?: string | null;
  } | null;
}
