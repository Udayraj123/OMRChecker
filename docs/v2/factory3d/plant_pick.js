/**
 * Raycast hit preference for plant double-click (root vs nested).
 */

/**
 * @param {Array<{ object: { userData?: Record<string, unknown> } }>} hits
 * @param {{ atRoot: boolean, mainBayIds: Set<string> }} opts
 */
export function pickDblclickHit(hits, { atRoot, mainBayIds }) {
  // At plant root, prefer the wall panel / main bay over packets and nearby pp.*.
  if (!hits.length) return null;
  if (!atRoot) return hits[0];
  const kindOf = (hit) => hit.object.userData && hit.object.userData.kind;
  const stationIdOf = (hit) =>
    hit.object.userData && hit.object.userData.stationId;
  const roleOf = (hit) => hit.object.userData && hit.object.userData.role;
  const panelHit = hits.find((hit) => kindOf(hit) === "bayPanel");
  if (panelHit) return panelHit;
  // Prefer DETECT/EVALUATE pad volumes over junction boxes that share the ray.
  const bayPad = hits.find(
    (hit) => kindOf(hit) === "station" && roleOf(hit) === "bayPad",
  );
  if (bayPad) return bayPad;
  const mainBay = hits.find((hit) => {
    if (kindOf(hit) !== "station") return false;
    const id = stationIdOf(hit);
    return typeof id === "string" && mainBayIds.has(id);
  });
  if (mainBay) return mainBay;
  // Demote pp.* when any non-junction station is also on the ray.
  const nonJunction = hits.find((hit) => {
    if (kindOf(hit) !== "station") return false;
    const id = String(stationIdOf(hit) || "");
    return !id.startsWith("pp.");
  });
  if (nonJunction) return nonJunction;
  const anyStation = hits.find((hit) => kindOf(hit) === "station");
  if (anyStation) return anyStation;
  return hits[0];
}
