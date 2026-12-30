/**
 * The scanner over the ingress pad: its beam sweep, and the hold that keeps a
 * sheet on the pad until one sweep has finished.
 */
import {
  INGRESS_SCAN_MS,
  applyIngressScanHold,
  ingressBeamTravel,
  type IngressScanState,
} from "../domain/ingressScan.ts";
import type { ProjectedLocations } from "../types/index.ts";
import type { SceneRegistry } from "./sceneRegistry.ts";
import { clamp } from "../domain/plantTiming.ts";

export function createIngressScanner(registry: Pick<SceneRegistry, "scanner">) {
  const holds = new Map<string, IngressScanState>();
  let previousCursor = -1;
  let beamT = 0;
  let active = false;

  /** Forget the holds; called when the scanner is replaced. */
  function reset() {
    holds.clear();
    previousCursor = -1;
    beamT = 0;
    active = false;
  }

  /** One-shot beam sweep (0→1); held sheets keep scanning until INGRESS_SCAN_MS. */
  function tick(progress: number, scanning: boolean) {
    const { scanner } = registry;
    if (!scanner) return;
    scanner.beam.visible = Boolean(scanning);
    if (!scanning) return;
    const t = clamp(Number(progress) || 0, 0, 1);
    scanner.beam.position.z = ingressBeamTravel(t, scanner.depth);
    scanner.beam.material.opacity = 0.45 + 0.4 * Math.sin(t * Math.PI);
  }

  /** Sheet locations with unscanned sheets held on the pad. */
  function hold(
    locations: ProjectedLocations,
    { cursor, playing }: { cursor: number; playing: boolean },
  ) {
    const result = applyIngressScanHold(locations, holds, {
      now: performance.now(),
      cursorSeq: cursor,
      prevCursorSeq: previousCursor,
      playing,
      scanMs: INGRESS_SCAN_MS,
    });
    previousCursor = cursor;
    beamT = result.beamT;
    active = result.scanningSheetIds.length > 0;
    return result.locations;
  }

  return {
    reset,
    tick,
    hold,
    holds,
    get beamT() {
      return beamT;
    },
    get active() {
      return active;
    },
  };
}

export type IngressScanner = ReturnType<typeof createIngressScanner>;
