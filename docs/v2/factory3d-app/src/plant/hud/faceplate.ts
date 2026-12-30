/** Binds the faceplate panel to the plant's state and readouts. */
import {
  atRoot,
  crumbsOf,
  focusParent,
  inBubblesRoom,
  selectedBayId,
} from "../../domain/location.ts";
import type { LocationReader } from "../state/location.ts";
import { sheetConfidenceSummary } from "../../paint/detectBayPaint.ts";
import { maxWallTs } from "../../ui/eventLogModel.ts";
import { createFaceplatePanel } from "./faceplatePanel.ts";
import { sheetsAtBay } from "../../domain/sheetLanes.ts";
import { updatePlantStatus } from "./plantStatus.ts";
import {
  durationHistogram,
  signalCentrePoints,
  slowestFields,
  stepDuration,
} from "./traceStats.ts";
import type { ActivityHost } from "../state/activityHost.ts";
import type { Present, Session } from "../state/session.ts";
import type { BayWalls } from "../../scene/pools/bayWalls.ts";
import type { Flipbook } from "../rooms/flipbook.ts";
import type { Navigation } from "../rooms/navigation.ts";
import type { PlantLayout } from "../../scene/plantLayout.ts";
import type { TraceQueries } from "../trace/queries.ts";

export function createPlantFaceplate({
  session,
  location,
  queries,
  layout,
  walls,
  room,
  activityHost,
  navigation,
  present,
}: {
  session: Session;
  location: LocationReader;
  queries: Pick<TraceQueries, "projectL0" | "fileSpanForSheet">;
  layout: Pick<PlantLayout, "includesEvaluate" | "kindTracks">;
  walls: Pick<BayWalls, "hudSummary" | "signalLayers">;
  room: Pick<Flipbook, "isOpen" | "hintText">;
  activityHost: Pick<ActivityHost, "lowConfidenceBelow">;
  navigation: Pick<Navigation, "drillInto">;
  present: Present;
}) {
  return createFaceplatePanel({
    view: () => ({
      events: session.events,
      cursor: session.cursor,
      maxSeq: session.maxSeq,
      selectedBayId: selectedBayId(location.get()),
      atRoot: atRoot(location.get()),
      focus: crumbsOf(location.get()).at(-1)!,
      focusParent: focusParent(location.get()),
      plantIncludesEvaluate: layout.includesEvaluate,
      activeKindTracks: layout.kindTracks,
      bubblesRoomSelected: inBubblesRoom(location.get()),
      inFlipbookRoom: room.isOpen(),
    }),
    projectL0: queries.projectL0,
    sources: {
      evaluateHudSummary: walls.hudSummary,
      topSlowFields: slowestFields,
      sheetsAtBay,
      sheetConfidenceSummary,
      latestSignalCentrePoints: (eventsUpTo) =>
        signalCentrePoints(walls.signalLayers(eventsUpTo)),
      durationHistogram,
      currentStepDuration: (eventsUpTo) =>
        stepDuration(eventsUpTo, focusParent(location.get())),
      maxWallTs,
    },
    flipbookHintText: room.hintText,
    updatePlantChrome: (state, eventsUpTo) => {
      updatePlantStatus(state, eventsUpTo, {
        session,
        focusSpanId: focusParent(location.get()),
        lowConfidenceBelow: activityHost.lowConfidenceBelow,
      });
    },
    fileSpanForSheet: queries.fileSpanForSheet,
    drillInto: navigation.drillInto,
    rerender: () => {
      present();
    },
  });
}
