/** What one frame shows, before any wall-clock effect is applied. */
import {
  applyPresentationLatch,
  expandSheetPlacements,
  occupancyFromPlacements,
  type LatchMode,
} from "./feLatch.ts";
import { eventsUpTo } from "./traceSlice.ts";
import type {
  FactoryEvent,
  ProjectedL0State,
  ProjectedLocations,
} from "../types/index.ts";

export function frameModel(
  {
    events,
    cursor,
    latchMode,
  }: { events: readonly FactoryEvent[]; cursor: number; latchMode: LatchMode },
  project: (cursor: number) => ProjectedL0State,
) {
  const state = project(cursor);
  const shownEvents = eventsUpTo(events, cursor);
  // Visual holds only; the projected locations and seq stay truthful.
  const locations = applyPresentationLatch(state.locations, shownEvents, {
    mode: latchMode,
    rendezvousAtDetect: state.rendezvousAtDetect,
    cursorSeq: cursor,
  });
  return { state, shownEvents, locations };
}

/** Sheet copies and bay occupancy for where the sheets are presented. */
export function placeSheets(
  { state, shownEvents }: ReturnType<typeof frameModel>,
  locations: ProjectedLocations,
) {
  const placements = expandSheetPlacements(locations, shownEvents);
  const viewState: ProjectedL0State = {
    ...state,
    locations,
    occupancy: { ...state.occupancy, ...occupancyFromPlacements(placements) },
  };
  return { placements, viewState };
}

/**
 * Play ticks skip unchanged page panels (`light`) and let wall plots debounce
 * (`force` off). Anything else repaints fully.
 */
export function repaintKind<I extends { playing: boolean; page: unknown }>(
  shown: I | null,
  next: I,
) {
  const changed = shown
    ? (Object.keys(next) as (keyof I)[]).filter((key) => shown[key] !== next[key])
    : [];
  const light =
    next.playing &&
    changed.length > 0 &&
    changed.every((key) => key === "cursor" || key === "page");
  return { light, force: !light || changed.includes("page") };
}
