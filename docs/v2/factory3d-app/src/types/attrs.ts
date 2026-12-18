/**
 * Route / diagnosis attrs on `omr.file.process.routed` (and sink located).
 * Mirrors Python `src.core.run_log.route_attrs`.
 */

import type { SinkStationId } from "./bays";

export type RouteReason =
  | "ok"
  | "multi_marked"
  | "identifier_multi_marked"
  | "unhandled_exception"
  | "error"
  | string;

export interface RouteAttrs {
  destination?: SinkStationId | string;
  route_reason?: RouteReason;
  diagnosis_code?: string;
  diagnosis_stage?: string;
  diagnosis_message?: string;
  diagnosis_details?: Record<
    string,
    string | number | boolean | null | (string | number | boolean | null)[]
  >;
  suggested_actions?: string[];
  is_multi_marked?: boolean;
  is_identifier_multi_marked?: boolean;
  /** Field ids that were multi-marked (from interpretation flags). */
  multi_marked_field_ids?: string[];
  error_code?: number | null;
  exception_type?: string;
}

/** Faceplate / packet badge state derived from a routed event. */
export interface RoutedSheetMeta extends RouteAttrs {
  destination: SinkStationId | string;
  output_path?: string | null;
}

export type RouteBadgeClass = "ok" | "mm" | "err";
