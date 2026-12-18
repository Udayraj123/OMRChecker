/**
 * Vivid chute / packet encodings from routed attrs.
 * Keep hex values in sync with factory3d-app/src/routeEncoding.ts.
 */

export const PACKET_COLORS = Object.freeze({
  inFlight: 0x1f4e79,
  results: 0x2f5d50,
  multiMarked: 0x8a5a12,
  errors: 0x8b2e2e,
});

/** @param {{ route_reason?: string | null, destination?: string | null } | null | undefined} meta */
export function routeBadgeClass(meta) {
  const reason = String(meta?.route_reason || "");
  if (reason === "ok") return "ok";
  if (reason === "multi_marked" || reason === "identifier_multi_marked")
    return "mm";
  if (meta?.destination === "MultiMarked") return "mm";
  if (meta?.destination === "Results" && !reason) return "ok";
  return "err";
}

/**
 * @param {{ route_reason?: string | null, destination?: string | null } | null | undefined} meta
 * @param {string} nodeId
 */
export function packetColorForRoute(meta, nodeId) {
  if (
    meta?.route_reason === "ok" ||
    (nodeId === "Results" && !meta?.route_reason)
  ) {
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
