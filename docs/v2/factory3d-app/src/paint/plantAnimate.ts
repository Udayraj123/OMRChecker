/**
 * Per-frame helpers for the plant's overlays.
 * The caller owns the frame loop and renderFrame side effects.
 */
import { eventsUpTo } from "../domain/traceSlice.ts";
import { bayPanelNeedsAnimFlush, type BayPanel } from "./bayPanelPaint.ts";
import type { IngressScanState } from "../domain/ingressScan.ts";
import type { FactoryEvent, ProjectedLocations } from "../types/index.ts";

type FlushablePanel = Pick<BayPanel, "anim" | "pendingEvents">;

export interface RootOverlayTick<P extends FlushablePanel> {
  bayActivityPanels: ReadonlyMap<string, P> | null | undefined;
  flushBayPanelPaint: (panel: P) => void;
  ppPreviewPanels: { readonly size: number } | null | undefined;
  events: readonly FactoryEvent[] | null | undefined;
  cursor: number;
  projectL0: (seq: number) => { locations?: ProjectedLocations };
  paintPreprocessorPreviews: (
    locations: ProjectedLocations,
    eventsUpTo: FactoryEvent[],
  ) => void;
  ingressScanBySheet: ReadonlyMap<string, IngressScanState> | null | undefined;
  renderFrameLight: () => void;
  tickIngressScanner: (progress: number, scanning: boolean) => void;
  ingressScanBeamT: number;
}

export function beltAnimRate(
  speed: number | string | null | undefined,
  beltIntensity: number | null | undefined,
  base = 1.35,
): number {
  return base * Number(speed || 0) * Number(beltIntensity || 0);
}

/** Flush bay wall panels that need sword/combo animation between scrub frames. */
function flushBayPanelsNeedingAnim<P extends FlushablePanel>(
  panels: ReadonlyMap<string, P> | null | undefined,
  flushFn: ((panel: P) => void) | null | undefined,
): number {
  if (!panels || !flushFn) return 0;
  let n = 0;
  for (const panel of panels.values()) {
    if (bayPanelNeedsAnimFlush(panel)) {
      flushFn(panel);
      n += 1;
    }
  }
  return n;
}

function anyIngressScanActive(
  ingressScanBySheet: ReadonlyMap<string, IngressScanState> | null | undefined,
): boolean {
  if (!ingressScanBySheet) return false;
  return [...ingressScanBySheet.values()].some((state) => !state.done);
}

/**
 * Root-only overlay tick: bay sword flush, PP previews, ingress scan hold.
 * Returns true when a light renderFrame was requested for ingress.
 */
export function tickRootPlantOverlays<P extends FlushablePanel>({
  bayActivityPanels,
  flushBayPanelPaint,
  ppPreviewPanels,
  events,
  cursor,
  projectL0,
  paintPreprocessorPreviews,
  ingressScanBySheet,
  renderFrameLight,
  tickIngressScanner,
  ingressScanBeamT,
}: RootOverlayTick<P>): boolean {
  flushBayPanelsNeedingAnim(bayActivityPanels, flushBayPanelPaint);
  if (ppPreviewPanels?.size && events?.length) {
    const locs = projectL0(cursor).locations || {};
    paintPreprocessorPreviews(locs, eventsUpTo(events, cursor));
  }
  if (events?.length) {
    // Keep sweeping / release hold between play ticks (wall-clock).
    if (anyIngressScanActive(ingressScanBySheet)) {
      renderFrameLight();
      return true;
    }
    tickIngressScanner(ingressScanBeamT, false);
  }
  return false;
}
