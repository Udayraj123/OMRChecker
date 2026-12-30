/** Everything that moves between two cursor positions, one step per component. */
import type { SheetPackets } from "../../scene/pools/sheetPackets.ts";
import type { CollectorRoomSet } from "../../scene/pools/collectorRoomSet.ts";
import { atRoot } from "../../domain/location.ts";
import type { LocationReader } from "../state/location.ts";
import { tickRootPlantOverlays } from "../../paint/plantAnimate.ts";
import type { FrameSteps } from "../../scene/sceneRegistry.ts";
import type { Session } from "../state/session.ts";
import type { AnimIndicator } from "../hud/animIndicator.ts";
import type { BayWalls } from "../../scene/pools/bayWalls.ts";
import type { CameraMoves } from "../../scene/cameraMoves.ts";
import type { FieldStreams } from "../../scene/pools/fieldStreams.ts";
import type { Presenter } from "./presenter.ts";
import type { IngressScanner } from "../../scene/ingressScanner.ts";
import type { Picking } from "../../scene/picking.ts";
import type { PreviewWalls } from "../../scene/pools/previewWalls.ts";
import type { TraceQueries } from "../trace/queries.ts";

export function createFrameSteps({
  session,
  location,
  queries,
  ingress,
  walls,
  previews,
  fieldStreams,
  sheetPackets,
  camera,
  roomSet,
  presenter,
  picking,
  indicator,
}: {
  session: Pick<Session, "events" | "cursor" | "playing" | "speed">;
  location: LocationReader;
  queries: Pick<TraceQueries, "projectL0">;
  ingress: IngressScanner;
  walls: Pick<BayWalls, "panels" | "flush" | "busy">;
  previews: Pick<PreviewWalls, "panels" | "paint" | "busy">;
  fieldStreams: Pick<FieldStreams, "tick" | "busy">;
  sheetPackets: Pick<SheetPackets, "tick" | "busy">;
  camera: Pick<CameraMoves, "tick" | "busy">;
  roomSet: Pick<CollectorRoomSet, "tick">;
  presenter: () => Presenter;
  picking: () => Picking;
  indicator: AnimIndicator;
}) {
  const isBusy = () =>
    camera.busy ||
    ingress.active ||
    fieldStreams.busy ||
    sheetPackets.busy ||
    previews.busy ||
    walls.busy;

  const steps: FrameSteps = {
    packets(dt) {
      sheetPackets.tick(dt);
    },
    room(dt, elapsed) {
      roomSet.tick(dt, elapsed, session.speed);
    },
    flights(dt) {
      if (atRoot(location.get())) fieldStreams.tick(dt);
    },
    overlays() {
      if (!atRoot(location.get())) return;
      tickRootPlantOverlays({
        bayActivityPanels: walls.panels,
        flushBayPanelPaint: walls.flush,
        ppPreviewPanels: previews.panels,
        events: session.events,
        cursor: session.cursor,
        projectL0: queries.projectL0,
        paintPreprocessorPreviews: previews.paint,
        ingressScanBySheet: ingress.holds,
        renderFrameLight: () => {
          presenter().reapply();
        },
        tickIngressScanner: ingress.tick,
        ingressScanBeamT: ingress.beamT,
      });
    },
    hover() {
      picking().reapplyHover();
    },
    camera() {
      camera.tick(performance.now());
    },
    indicator() {
      indicator.update({ playing: session.playing, busy: isBusy() });
    },
  };

  return { steps, isBusy };
}
