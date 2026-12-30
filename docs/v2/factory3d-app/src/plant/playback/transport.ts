/**
 * Play, step, seek and speed. Inside the flipbook room the same controls page
 * through fields instead of trace events.
 */
import { inBubblesRoom } from "../../domain/location.ts";
import type { LocationReader } from "../state/location.ts";
import {
  clampPlaySpeed,
  playStartCursor,
  playTickIntervalMs,
  stepCursor,
} from "../../domain/playbackSeek.ts";
import type { ProjectedL0State } from "../../types/index.ts";
import { plantStore, publish } from "../../store/plantStore.ts";
import type { Present, Session } from "../state/session.ts";
import type { Flipbook } from "../rooms/flipbook.ts";

/** A rewind or a jump this far releases sprite and preview memory. */
const LARGE_JUMP_SEQ = 40;
/** Catch-up limit, so a stalled tab does not race through a sheet. */
const MAX_PAGES_PER_FRAME = 8;

export function createTransport({
  session,
  location,
  queries,
  room,
  releaseSeekMemory,
  present,
}: {
  session: Pick<Session, "cursor" | "maxSeq" | "speed" | "playing">;
  location: LocationReader;
  queries: {
    projectL0: (seq: number) => Pick<ProjectedL0State, "dwellS">;
  };
  room: Pick<
    Flipbook,
    | "isOpen"
    | "pageMs"
    | "advance"
    | "apply"
    | "onGlobalPage"
    | "hintText"
    | "pageCount"
    | "rebuild"
  >;
  releaseSeekMemory: () => void;
  present: Present;
}) {
  let frameId: number | null = null;
  let lastTickTs = 0;

  function stop() {
    session.playing = false;
    if (frameId != null) {
      cancelAnimationFrame(frameId);
      frameId = null;
    }
    lastTickTs = 0;
  }

  function tick(ts: number) {
    if (!session.playing) {
      frameId = null;
      return;
    }
    frameId = requestAnimationFrame(tick);
    if (room.isOpen()) {
      turnPages(ts);
      return;
    }
    const dwellS = queries.projectL0(session.cursor).dwellS;
    if (ts - lastTickTs < playTickIntervalMs(session.speed, dwellS)) return;
    lastTickTs = ts;
    if (session.cursor >= session.maxSeq) {
      stop();
      present();
      return;
    }
    session.cursor = stepCursor(session.cursor, session.maxSeq, 1);
    present();
  }

  /** Field pages can be shorter than a frame, so turn every page that is due. */
  function turnPages(ts: number) {
    if (lastTickTs === 0) lastTickTs = ts - room.pageMs(session.speed);
    for (let turned = 0; ts - lastTickTs >= room.pageMs(session.speed); turned += 1) {
      if (turned === MAX_PAGES_PER_FRAME) {
        lastTickTs = ts;
        return;
      }
      lastTickTs += room.pageMs(session.speed);
      if (!room.advance(1)) {
        stop();
        present();
        return;
      }
      showRoomHint();
      present();
    }
  }

  function showRoomHint() {
    const hint = `${room.hintText()} · Up leaves the room.`;
    publish({ faceNotice: { title: null, hint } });
  }

  function start() {
    if (room.isOpen()) {
      if (room.onGlobalPage()) room.apply(0);
    } else {
      session.cursor = playStartCursor(session.cursor, session.maxSeq);
    }
    if (session.playing) return;
    session.playing = true;
    lastTickTs = 0;
    frameId = requestAnimationFrame(tick);
    present();
  }

  function restartIfPlaying() {
    if (!session.playing) return;
    stop();
    start();
  }

  function showSpeed() {
    const { status } = plantStore.getState();
    publish({ status: { ...status, speed: `${session.speed}×` } });
  }

  function step(delta: number) {
    stop();
    if (room.isOpen()) {
      if (room.advance(delta)) showRoomHint();
      else room.apply(delta > 0 ? 0 : room.pageCount() - 1);
      present();
      return;
    }
    session.cursor = stepCursor(session.cursor, session.maxSeq, delta);
    present();
  }

  /** Jump to the first or last field page, or trace event. */
  function jump(toEnd: boolean) {
    stop();
    if (room.isOpen()) room.apply(toEnd ? room.pageCount() - 1 : 0);
    else session.cursor = toEnd ? session.maxSeq : 0;
    present();
  }

  return {
    stop,
    start,
    toggle() {
      if (session.playing) stop();
      else start();
    },
    stepForward: () => {
      step(1);
    },
    stepBackward: () => {
      step(-1);
    },
    goHome: () => {
      jump(false);
    },
    goEnd: () => {
      jump(true);
    },
    seek(next: number) {
      stop();
      if (Math.abs(next - session.cursor) > LARGE_JUMP_SEQ || next < session.cursor) {
        releaseSeekMemory();
      }
      session.cursor = next;
      if (inBubblesRoom(location.get())) room.rebuild();
      present();
    },
    setSpeed(speed: number) {
      session.speed = speed;
      showSpeed();
      restartIfPlaying();
    },
    bumpSpeed(delta: number) {
      session.speed = clampPlaySpeed(session.speed, delta);
      showSpeed();
      restartIfPlaying();
    },
  };
}

export type Transport = ReturnType<typeof createTransport>;
