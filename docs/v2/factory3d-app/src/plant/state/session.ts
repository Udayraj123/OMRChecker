/**
 * Playback session: the loaded trace, the scrub cursor and the viewer's modes.
 * Every module reads it; loading, playback, rooms and controls write it.
 * The values the page shows live in the store.
 */
import type { LatchMode } from "../../domain/feLatch.ts";
import { plantStore, publish } from "../../store/plantStore.ts";
import type { FactoryCatalog, FactoryEvent } from "../../types/index.ts";

export interface Session {
  catalog: FactoryCatalog;
  events: FactoryEvent[];
  maxSeq: number;
  cursor: number;
  feLatchMode: LatchMode;
  playing: boolean;
  followLatestLog: boolean;
  speed: number;
}

/** Bring every view up to date with the session and location. */
export type Present = () => void;

export function createSession(): Session {
  return {
    catalog: { default: "", samples: [] },
    get events() {
      return plantStore.getState().events;
    },
    set events(events) {
      // A new array each load; comparing two traces event by event is waste.
      plantStore.setState({ events });
    },
    get maxSeq() {
      return plantStore.getState().maxSeq;
    },
    set maxSeq(maxSeq) {
      publish({ maxSeq });
    },
    get cursor() {
      return plantStore.getState().cursor;
    },
    set cursor(cursor) {
      publish({ cursor });
    },
    get feLatchMode() {
      return plantStore.getState().latchMode;
    },
    set feLatchMode(latchMode) {
      publish({ latchMode });
    },
    get playing() {
      return plantStore.getState().playing;
    },
    set playing(playing) {
      publish({ playing });
    },
    get followLatestLog() {
      return plantStore.getState().followLatest;
    },
    set followLatestLog(followLatest) {
      publish({ followLatest });
    },
    get speed() {
      return plantStore.getState().speed;
    },
    set speed(speed) {
      publish({ speed });
    },
  };
}
