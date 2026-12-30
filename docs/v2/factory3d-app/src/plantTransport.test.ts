import { afterEach, describe, expect, it, vi } from "vitest";
import { bayLocation, PLANT_LOCATION } from "./domain/location.ts";
import { BUBBLES_INTERPRET_BAY } from "./domain/plantBays.ts";
import { createKeyActions } from "./plant/input/keyboard.ts";
import { createEventLog } from "./plant/hud/eventLog.ts";
import { createTransport } from "./plant/playback/transport.ts";
import { plantStore } from "./store/plantStore.ts";

function setup({ inRoom = false } = {}) {
  const session = { cursor: 50, maxSeq: 100, speed: 1, playing: false };
  const room = {
    isOpen: () => inRoom,
    pageMs: () => 100,
    onGlobalPage: () => false,
    advance: vi.fn(() => true),
    apply: vi.fn(),
    rebuild: vi.fn(),
    pageCount: () => 4,
    hintText: () => "q1",
  };
  const releaseSeekMemory = vi.fn();
  const present = vi.fn();
  const transport = createTransport({
    session,
    location: {
      get: () => (inRoom ? bayLocation(BUBBLES_INTERPRET_BAY) : PLANT_LOCATION),
    },
    queries: { projectL0: () => ({ dwellS: 1 }) },
    room,
    releaseSeekMemory,
    present,
  });
  return { session, room, releaseSeekMemory, present, transport };
}

describe("plant transport", () => {
  it("steps trace events outside the flipbook room", () => {
    const { session, room, transport } = setup();

    transport.stepForward();
    expect(session.cursor).toBe(51);
    transport.goEnd();
    expect(session.cursor).toBe(100);
    expect(room.advance).not.toHaveBeenCalled();
  });

  it("pages fields inside the flipbook room and leaves the cursor to it", () => {
    const { session, room, transport } = setup({ inRoom: true });

    transport.stepBackward();
    transport.goEnd();

    expect(room.advance).toHaveBeenCalledWith(-1);
    expect(room.apply).toHaveBeenCalledWith(3);
    expect(session.cursor).toBe(50);
  });

  it("releases seek memory on a rewind or a long jump only", () => {
    const { releaseSeekMemory, transport } = setup();

    transport.seek(60);
    expect(releaseSeekMemory).not.toHaveBeenCalled();
    transport.seek(10);
    transport.seek(90);
    expect(releaseSeekMemory).toHaveBeenCalledTimes(2);
  });
});

describe("play in the flipbook room", () => {
  afterEach(() => vi.unstubAllGlobals());

  function playing() {
    let frame: ((ts: number) => void) | null = null;
    vi.stubGlobal("requestAnimationFrame", (callback: (ts: number) => void) => {
      frame = callback;
      return 1;
    });
    vi.stubGlobal("cancelAnimationFrame", () => undefined);
    const made = setup({ inRoom: true });
    made.transport.start();
    return { ...made, runFrame: (ts: number) => frame?.(ts) };
  }

  it("turns one page on the first frame", () => {
    const { room, runFrame, transport } = playing();
    runFrame(10_000);
    expect(room.advance).toHaveBeenCalledOnce();
    transport.stop();
  });

  it("turns every page a slow frame has covered, showing each one", () => {
    const { room, present, runFrame, transport } = playing();
    runFrame(10_000);
    present.mockClear();
    runFrame(10_350);
    expect(room.advance).toHaveBeenCalledTimes(4);
    expect(present).toHaveBeenCalledTimes(3);
    transport.stop();
  });

  it("does not race through pages after a long stall", () => {
    const { room, runFrame, transport } = playing();
    runFrame(10_000);
    runFrame(70_000);
    runFrame(70_016);
    expect(room.advance).toHaveBeenCalledTimes(9);
    transport.stop();
  });
});

describe("speed and event-log rows", () => {
  it("shows a speed picked while paused in the status strip", () => {
    const { transport } = setup();
    transport.setSpeed(2);
    expect(plantStore.getState().status.speed).toBe("2×");
  });

  it("seeks to a clicked row after unfollowing the log", () => {
    const session = { cursor: 9, playing: false, followLatestLog: true };
    const seek = vi.fn(() => {
      expect(session.followLatestLog).toBe(false);
    });
    const log = createEventLog({
      session,
      viewHeight: () => 220,
      isBusy: () => false,
      seek,
    });
    log.scrubTo(4);
    expect(seek).toHaveBeenCalledWith(4);
  });
});

describe("plant key actions", () => {
  it("leaves the bay when the evaluate table cannot scroll up", () => {
    const navigation = { goUp: vi.fn() };
    const faceplate = { scrollEvalTable: vi.fn(() => false) };
    const idle = vi.fn();
    const actions = createKeyActions({
      navigation,
      faceplate: { ...faceplate, cycleEvalFocus: () => false },
      help: { toggle: idle, close: idle },
      freeFly: { toggle: idle },
      transport: {
        toggle: idle,
        stepForward: idle,
        stepBackward: idle,
        goHome: idle,
        goEnd: idle,
        bumpSpeed: idle,
      },
      location: { get: () => PLANT_LOCATION },
    });

    expect(actions.evalScrollUp()).toBe(true);
    expect(navigation.goUp).toHaveBeenCalledOnce();
    expect(actions.evalScrollDown()).toBe(false);
  });
});
