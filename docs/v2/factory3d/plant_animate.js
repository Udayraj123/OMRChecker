/**
 * Plant rAF tick helpers for the animate shell.
 * Boot owns rAF, renderer.render, and renderFrame side effects.
 */
import { bayPanelNeedsAnimFlush } from "./bay_panel_paint.js";

export function beltAnimRate(speed, beltIntensity, base = 1.35) {
  return base * Number(speed || 0) * Number(beltIntensity || 0);
}

/** Bounds bag for tickBeltZebra from a belt deck mesh. */
export function beltDeckBounds(beltDeck) {
  if (!beltDeck || !beltDeck.userData) return null;
  return {
    xMin: beltDeck.userData.xMin,
    xMax: beltDeck.userData.xMax,
    span: beltDeck.userData.span,
  };
}

/** Flush bay wall panels that need sword/combo animation between scrub frames. */
export function flushBayPanelsNeedingAnim(panels, flushFn) {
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

export function anyIngressScanActive(ingressScanBySheet) {
  if (!ingressScanBySheet) return false;
  return [...ingressScanBySheet.values()].some((state) => !state.done);
}

/**
 * Root-only overlay tick: bay sword flush, PP previews, ingress scan hold.
 * Returns true when a light renderFrame was requested for ingress.
 */
export function tickRootPlantOverlays({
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
}) {
  flushBayPanelsNeedingAnim(bayActivityPanels, flushBayPanelPaint);
  if (ppPreviewPanels && ppPreviewPanels.size && events && events.length) {
    const locs = projectL0(cursor).locations || {};
    const eventsUpTo = events.filter((event) => (event.seq || 0) <= cursor);
    paintPreprocessorPreviews(locs, eventsUpTo);
  }
  if (events && events.length) {
    // Keep sweeping / release hold between play ticks (wall-clock).
    if (anyIngressScanActive(ingressScanBySheet)) {
      renderFrameLight();
      return true;
    }
    tickIngressScanner(ingressScanBeamT, false);
  }
  return false;
}
