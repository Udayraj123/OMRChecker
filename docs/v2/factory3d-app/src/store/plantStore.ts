/**
 * What the page shows: session, selection and view data. The plant publishes
 * here; components subscribe with narrow selectors.
 */
import { useStore } from "zustand";
import { createStore } from "zustand/vanilla";
import type { LatchMode } from "../domain/feLatch.ts";
import type { AnimIdleState } from "../domain/playbackSeek.ts";
import { PLANT_LOCATION, type Location } from "../domain/location.ts";
import type { CatalogSample, FactoryEvent } from "../types/index.ts";
import type { EventLogModel } from "../ui/eventLogModel.ts";
import type { FaceplateBodyModel } from "../ui/faceplate/faceplateModel.ts";
import type { PlantStatusModel } from "../ui/hud/statusModel.ts";
import type { SparkModel } from "../ui/sparkModel.ts";
import { sameData } from "./sameData.ts";

/** Passing text shown until the faceplate body is next rebuilt. */
interface FaceNotice {
  /** Null keeps the faceplate's own title. */
  title: string | null;
  hint: string;
}

export interface PlantViewState {
  events: FactoryEvent[];
  cursor: number;
  maxSeq: number;
  playing: boolean;
  speed: number;
  latchMode: LatchMode;
  followLatest: boolean;

  samples: readonly CatalogSample[];
  /** The sample picked in the header; programmatic loads leave it alone. */
  sampleId: string;
  sourceText: string;

  location: Location;
  /** Field flipbook page in the bubbles room. */
  roomPage: number;
  evalFocusSheetId: string | null;
  controlsEnabled: boolean;

  clockText: string;
  status: PlantStatusModel;
  animLabel: AnimIdleState | null;
  alarmText: string;
  sheetSpark: SparkModel | null;

  faceTitle: string;
  /** Null shows the introductory hint. */
  faceHint: string | null;
  faceBody: FaceplateBodyModel | null;
  faceNotice: FaceNotice | null;
  /** Keyboard request to scroll the evaluate table; a new id is a new request. */
  evalScroll: { rows: number; id: number } | null;
  /** Bumped to forget the scroll position of an unmounted evaluate table. */
  evalScrollReset: number;

  eventLog: EventLogModel | null;
  currentRowIdle: boolean;

  roomView: boolean;
  freeFly: boolean;
  hoverClickable: boolean;
  helpOpen: boolean;
  faceplateWidthPx: number | null;
  eventLogHeightPx: number | null;
}

const initialPlantState: PlantViewState = {
  events: [],
  cursor: 0,
  maxSeq: 0,
  playing: false,
  speed: 1,
  latchMode: "on",
  followLatest: true,
  samples: [],
  sampleId: "",
  sourceText: "Loading catalog…",
  location: PLANT_LOCATION,
  roomPage: 0,
  evalFocusSheetId: null,
  controlsEnabled: false,
  clockText: "seq 0 / 0",
  status: {
    run: "—",
    workers: "—",
    clock: "—",
    clockTitle: null,
    speed: "1×",
    state: "idle",
    cycle: "—",
    latch: "off",
    stepMs: "—",
    stepTitle: null,
  },
  animLabel: null,
  alarmText: "",
  sheetSpark: null,
  faceTitle: "Level",
  faceHint: null,
  faceBody: null,
  faceNotice: null,
  evalScroll: null,
  evalScrollReset: 0,
  eventLog: null,
  currentRowIdle: false,
  roomView: false,
  freeFly: false,
  hoverClickable: false,
  helpOpen: false,
  faceplateWidthPx: null,
  eventLogHeightPx: null,
};

export const shownTitle = (state: PlantViewState) =>
  state.faceNotice?.title ?? state.faceTitle;

export const shownHint = (state: PlantViewState) =>
  state.faceNotice?.hint ?? state.faceHint;

export const plantStore = createStore<PlantViewState>()(() => initialPlantState);

/** Write only the keys whose value changed, so subscribers stay quiet. */
export function publish(patch: Partial<PlantViewState>) {
  const current = new Map(Object.entries(plantStore.getState()));
  const changed = Object.entries(patch).filter(
    ([key, value]) => !sameData(current.get(key), value),
  );
  if (changed.length) plantStore.setState(Object.fromEntries(changed));
}

export function resetPlantStore() {
  plantStore.setState(initialPlantState);
}

export function usePlantState<T>(selector: (state: PlantViewState) => T): T {
  return useStore(plantStore, selector);
}
