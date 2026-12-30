/** Reset every view and rebuild the plant for a newly loaded trace. */
import type { Presenter } from "../runtime/presenter.ts";
import { publish } from "../../store/plantStore.ts";
import { sourceStatusSummary } from "../../domain/catalogLoad.ts";
import { collectPresentKindTracks } from "../../domain/kindTracks.ts";
import { parseNdjson, uniquifySpans } from "../../domain/ndjsonSpans.ts";
import {
  BUBBLES_DETECT_BAY,
  BUBBLES_INTERPRET_BAY,
  collectJunctionIds,
  sampleHasEvaluation,
  shortStationLabel,
} from "../../domain/plantBays.ts";
import { PLANT_LOCATION } from "../../domain/location.ts";
import type { viewerLocation } from "../state/location.ts";
import type { Present, Session } from "../state/session.ts";
import type { CameraRigHandle } from "../../scene/sceneRegistry.ts";
import type { CameraMoves } from "../../scene/cameraMoves.ts";
import type { Flipbook } from "../rooms/flipbook.ts";
import type { FaceplatePanel } from "../hud/faceplatePanel.ts";
import type { PlantLayout } from "../../scene/plantLayout.ts";
import type { TraceQueries } from "./queries.ts";
import type { Transport } from "../playback/transport.ts";

export function createTraceAdopter({
  session,
  location,
  stage,
  queries,
  layout,
  presenter,
  onRebuilt,
  camera,
  room,
  faceplate,
  transport,
  present,
}: {
  session: Session;
  location: typeof viewerLocation;
  stage: Pick<CameraRigHandle, "resetView">;
  queries: Pick<TraceQueries, "resetIndex">;
  presenter: () => Pick<Presenter, "release" | "clear">;
  /** Put walls and labels where the new plant wants them. */
  onRebuilt: () => void;
  layout: Pick<PlantLayout, "rebuild" | "junctionIds" | "kindTracks">;
  camera: Pick<CameraMoves, "cancel">;
  room: Pick<Flipbook, "close">;
  faceplate: Pick<FaceplatePanel, "invalidate">;
  transport: Pick<Transport, "stop">;
  present: Present;
}) {
  function resetViews() {
    location.set(PLANT_LOCATION);
    room.close();
    camera.cancel();
    stage.resetView();
    transport.stop();
    presenter().release();
    presenter().clear();
  }

  /** Stations exist from seq 0, so they come from the whole trace. */
  function rebuildPlant() {
    const kindTracks = collectPresentKindTracks(session.events);
    // Omit evaluate when the sample has no evaluation.json / evaluation events.
    layout.rebuild(collectJunctionIds(session.events), {
      includeEvaluate: sampleHasEvaluation(session.events),
      kindTracks: kindTracks.length
        ? kindTracks
        : [BUBBLES_DETECT_BAY, BUBBLES_INTERPRET_BAY],
    });
    onRebuilt();
  }

  function enableControls() {
    publish({ controlsEnabled: true });
  }

  return function adopt(text: string, label: string) {
    session.events = uniquifySpans(parseNdjson(text));
    queries.resetIndex();
    faceplate.invalidate();
    session.maxSeq = session.events.reduce(
      (max, event) => Math.max(max, event.seq || 0),
      0,
    );
    session.cursor = 0;
    resetViews();
    rebuildPlant();
    enableControls();
    publish({
      sourceText: sourceStatusSummary({
        eventCount: session.events.length,
        label,
        junctionIds: layout.junctionIds,
        activeKindTracks: layout.kindTracks,
        shortStationLabel,
      }),
    });
    present();
  };
}
