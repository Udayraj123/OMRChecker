/** Entering bay rooms, drilling into spans and walking back up. */
import type { CollectorRoomSet } from "../../scene/pools/collectorRoomSet.ts";
import { shortKind } from "../../domain/spanIndex.ts";
import { publish } from "../../store/plantStore.ts";
import type { viewerLocation } from "../state/location.ts";
import { peakOccupancySeq } from "../../domain/peakOccupancy.ts";
import { locatedBay, shortStationLabel } from "../../domain/plantBays.ts";
import {
  bayLocation,
  crumbsOf,
  drilledLocation,
  PLANT_LOCATION,
  inBubblesRoom,
  truncatedLocation,
} from "../../domain/location.ts";
import type { SpanNode } from "../../types/index.ts";
import type { Present, Session } from "../state/session.ts";
import type { CameraMoves } from "../../scene/cameraMoves.ts";
import type { Flipbook } from "./flipbook.ts";
import type { SheetPackets } from "../../scene/pools/sheetPackets.ts";
import type { FaceplatePanel } from "../hud/faceplatePanel.ts";
import type { PlantLayout } from "../../scene/plantLayout.ts";
import type { TraceQueries } from "../trace/queries.ts";

/** Faceplate hint shown on entering a bay room. */
function bayHint(
  stationId: string,
  peak: ReturnType<typeof peakOccupancySeq>,
  room: Pick<Flipbook, "isOpen" | "hintText">,
) {
  if (room.isOpen()) {
    return `${room.hintText()} · Play/Step advances fields → global. Up leaves the room.`;
  }
  if (stationId === "evaluate") {
    return peak.count
      ? `Inside evaluate · peak ${peak.count} @ seq ${peak.seq}. ↑↓ scroll sheet table; [/] cycle sheets; Backspace leaves.`
      : "Inside evaluate · waiting for question_scored. ↑↓ scroll table when rows appear; Backspace leaves.";
  }
  const label = shortStationLabel(stationId);
  return peak.count
    ? `Inside ${label} · peak occupancy ${peak.count} at seq ${peak.seq}. Open a sheet below, or Up to leave the room.`
    : `Inside ${label} · no sheets visited yet. Up leaves the room.`;
}

export function createNavigation({
  session,
  location,
  queries,
  layout,
  entities,
  camera,
  room,
  roomSet,
  faceplate,
  stopPlay,
  present,
}: {
  session: Pick<Session, "events" | "cursor">;
  location: typeof viewerLocation;
  queries: Pick<TraceQueries, "bayForKind" | "spanStartSeq" | "buildIndex">;
  layout: Pick<PlantLayout, "includesEvaluate">;
  entities: Pick<SheetPackets, "meshes">;
  camera: Pick<CameraMoves, "flyToOverview" | "enterBayRoom" | "flyToSpan">;
  room: Pick<Flipbook, "isOpen" | "hintText" | "book" | "close" | "rebuild" | "apply">;
  roomSet: Pick<CollectorRoomSet, "exit">;
  faceplate: () => Pick<FaceplatePanel, "resetEvalFocus" | "invalidate">;
  stopPlay: () => void;
  present: Present;
}) {
  function exitRoom() {
    faceplate().resetEvalFocus();
    room.close();
    location.set(PLANT_LOCATION);
    roomSet.exit();
    camera.flyToOverview();
  }

  /** Jump to the bay's busiest moment and move the camera into its room. */
  function selectBay(stationId: string) {
    if (stationId === "evaluate" && !layout.includesEvaluate) return;
    // Keep playback running — dblclick enters the room without pausing.
    location.set(bayLocation(stationId));
    room.close();
    const peak = peakOccupancySeq(session.events, stationId, {
      locatedBay,
      bayForKind: queries.bayForKind,
      fallbackSeq: session.cursor,
    });
    if (peak.count > 0) session.cursor = peak.seq;
    faceplate().invalidate();
    if (inBubblesRoom(location.get())) {
      room.rebuild();
      if (room.book?.entries.length) room.apply(room.book.index);
    }
    present();
    publish({
      faceNotice: {
        title: `Bay · ${shortStationLabel(stationId)}`,
        hint: bayHint(stationId, peak, room),
      },
    });
    camera.enterBayRoom(stationId);
  }

  function drillInto(
    node: SpanNode | null | undefined,
    { pause = true }: { pause?: boolean } = {},
  ) {
    if (!node) return;
    if (pause) stopPlay();
    const start = queries.spanStartSeq(node.span_id);
    if (session.cursor < start) session.cursor = start;
    const { bySpan } = queries.buildIndex(Math.max(session.cursor, start));
    const latest = bySpan.get(node.span_id) || node;
    if (!(latest.child_ids || []).length) {
      publish({
        faceNotice: {
          title: null,
          hint: `${shortKind(latest.kind)} has no nested spans yet — step or Play to emit children.`,
        },
      });
      return;
    }
    const sheet = latest.sheet_id ? ` (${latest.sheet_id})` : "";
    location.set(
      drilledLocation(location.get(), {
        id: latest.span_id,
        label: shortKind(latest.kind) + sheet,
        kind: latest.kind,
      }),
    );
    room.close();
    camera.flyToSpan(
      entities.meshes.get(latest.span_id) ||
        (latest.sheet_id && entities.meshes.get(latest.sheet_id)),
    );
    present();
  }

  function drillTo(depth: number) {
    stopPlay();
    const next = truncatedLocation(location.get(), depth);
    location.set(next);
    if (next.at === "plant") {
      room.close();
      camera.flyToOverview();
    } else if (next.at === "bay") {
      room.close();
      camera.enterBayRoom(next.bayId);
    }
    present();
  }

  function goUp() {
    const depth = crumbsOf(location.get()).length - 1;
    if (depth > 0) drillTo(depth - 1);
  }

  return { selectBay, exitRoom, drillInto, drillTo, goUp };
}

export type Navigation = ReturnType<typeof createNavigation>;
