/**
 * Plant double-click: raycast hit preference and what the hit opens.
 */
import { STAGE_BAYS, isCollectorBay, isKindBay } from "./plantBays.ts";

export interface PickHit {
  object: {
    userData?: {
      kind?: unknown;
      role?: unknown;
      stationId?: string;
      [key: string]: unknown;
    };
  };
}

/** `userData` of a pickable plant object. */
export interface PickData<N> {
  kind?: unknown;
  stationId?: string;
  node?: N;
  sheetId?: string;
}

export interface DblclickOptions<N> {
  atRoot: boolean;
  plantIncludesEvaluate?: boolean;
  firstSheetId: () => string | undefined;
  fileNodeForSheet: (sheetId: string | undefined) => N;
  firstSpan: (kind: string) => N | null | undefined;
  spanUnderFocus: (kind: string) => N | null | undefined;
}

export type DblclickTarget<N> =
  { action: "selectBay"; stationId: string | undefined } | { action: "drill"; node: N };

export function pickDblclickHit<H extends PickHit>(
  hits: readonly H[],
  { atRoot, mainBayIds }: { atRoot: boolean; mainBayIds: ReadonlySet<string> },
): H | null {
  // At plant root, prefer the wall panel / main bay over packets and nearby pp.*.
  if (!hits.length) return null;
  if (!atRoot) return hits[0]!;
  const kindOf = (hit: H) => hit.object.userData?.kind;
  const stationIdOf = (hit: H) => hit.object.userData?.stationId;
  const roleOf = (hit: H) => hit.object.userData?.role;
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
  return hits[0]!;
}

function stationDrillNode<N>(
  stationId: string | undefined,
  options: DblclickOptions<N>,
): { node: N } | null {
  const { plantIncludesEvaluate, firstSpan, spanUnderFocus } = options;
  const fileNode = options.fileNodeForSheet(options.firstSheetId());
  const id = String(stationId);
  if (id === "ingress" || id.startsWith("pp.")) {
    const node =
      firstSpan("omr.directory.setup") ||
      spanUnderFocus("omr.file.preprocessing") ||
      spanUnderFocus("omr.file.read_image") ||
      spanUnderFocus(`omr.file.preprocessor.${id.slice(3)}`) ||
      fileNode;
    return { node };
  }
  if (stationId === STAGE_BAYS.split) {
    return { node: spanUnderFocus("omr.file.detection") || fileNode };
  }
  if (isCollectorBay(stationId) || isKindBay(stationId)) {
    return { node: spanUnderFocus("omr.file.interpretation") || fileNode };
  }
  if (stationId === "evaluate" && plantIncludesEvaluate) {
    const node =
      spanUnderFocus("omr.file.evaluation") ||
      spanUnderFocus("omr.file.output_generation") ||
      fileNode;
    return { node };
  }
  return null;
}

/**
 * What a double-clicked object opens: a bay room, a span to drill into, or null.
 */
export function resolveDblclickTarget<N>(
  data: PickData<N>,
  options: DblclickOptions<N>,
): DblclickTarget<N> | null {
  const { atRoot, fileNodeForSheet } = options;
  if (data.kind === "bayPanel") {
    return data.stationId && atRoot
      ? { action: "selectBay", stationId: data.stationId }
      : null;
  }
  if (data.kind === "entity" && data.node) {
    return { action: "drill", node: data.node };
  }
  if (data.kind === "entity" && data.sheetId) {
    return { action: "drill", node: fileNodeForSheet(data.sheetId) };
  }
  if (data.kind !== "station") return null;
  // At the root a bay or chute opens its peak occupancy and sheet list.
  if (atRoot) return { action: "selectBay", stationId: data.stationId };
  const target = stationDrillNode(data.stationId, options);
  return target && { action: "drill", node: target.node };
}
