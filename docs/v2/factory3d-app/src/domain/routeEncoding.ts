/**
 * Vivid chute / packet encodings from routed attrs.
 * Mirrors the route reasons of Python `src.core.run_log.route_attrs`.
 */

import type { OpenString } from "../types/openString.ts";
import type { RouteBadgeClass, RouteReason, SinkStationId } from "../types/index.ts";

export const PACKET_COLORS = {
  inFlight: 0x1f4e79,
  results: 0x2f5d50,
  multiMarked: 0x8a5a12,
  errors: 0x8b2e2e,
} as const;

/** Partial routed meta — callers often know only reason or only destination. */
export type RouteColorInput =
  | {
      route_reason?: RouteReason | null;
      destination?: SinkStationId | OpenString | null;
    }
  | null
  | undefined;

export function routeBadgeClass(meta: RouteColorInput): RouteBadgeClass {
  const reason = meta?.route_reason ?? "";
  if (reason === "ok") return "ok";
  if (reason === "multi_marked" || reason === "identifier_multi_marked") {
    return "mm";
  }
  if (meta?.destination === "MultiMarked") return "mm";
  if (meta?.destination === "Results" && !reason) return "ok";
  return "err";
}

export function packetColorForRoute(meta: RouteColorInput, nodeId: string): number {
  if (meta?.route_reason === "ok" || (nodeId === "Results" && !meta?.route_reason)) {
    return PACKET_COLORS.results;
  }
  if (
    meta?.route_reason === "multi_marked" ||
    meta?.route_reason === "identifier_multi_marked" ||
    nodeId === "MultiMarked"
  ) {
    return PACKET_COLORS.multiMarked;
  }
  if (nodeId === "Errors" || meta?.destination === "Errors") {
    return PACKET_COLORS.errors;
  }
  return PACKET_COLORS.inFlight;
}
