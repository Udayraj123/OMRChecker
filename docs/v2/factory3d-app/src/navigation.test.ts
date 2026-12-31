// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

import { beforeEach, describe, expect, it, vi } from "vitest";

import { PLANT_LOCATION } from "./domain/location.ts";
import { BUBBLES_INTERPRET_BAY } from "./domain/plantBays.ts";
import { createNavigation } from "./plant/rooms/navigation.ts";
import { viewerLocation } from "./plant/state/location.ts";
import { createTraceQueries } from "./plant/trace/queries.ts";
import { plantStore, resetPlantStore } from "./store/plantStore.ts";

const events = [
  {
    seq: 1,
    span_id: "file",
    sheet_id: "a.jpg",
    kind: "omr.file.process",
    status: "started",
  },
  {
    seq: 2,
    span_id: "detect",
    parent_id: "file",
    sheet_id: "a.jpg",
    kind: "omr.file.detection",
    status: "started",
  },
  {
    seq: 3,
    sheet_id: "a.jpg",
    kind: "omr.file.process.located",
    attrs: { bay: "split" },
  },
];

const shownText = () => plantStore.getState().faceNotice;

function setup({ includesEvaluate = false } = {}) {
  const session = { events, cursor: 1 };
  const queries = createTraceQueries({
    session,
    hostBayRules: () => null,
    activeKindTracks: () => [],
  });
  const camera = {
    flyToOverview: vi.fn(),
    enterBayRoom: vi.fn(),
    flyToSpan: vi.fn(),
  };
  const room = {
    isOpen: () => false,
    hintText: () => "",
    book: null,
    close: vi.fn(),
    rebuild: vi.fn(),
    apply: vi.fn(),
  };
  const roomSet = { exit: vi.fn() };
  const faceplate = { resetEvalFocus: vi.fn(), invalidate: vi.fn() };
  const stopPlay = vi.fn();
  const present = vi.fn();
  const navigation = createNavigation({
    session,
    location: viewerLocation,
    queries,
    layout: { includesEvaluate },
    entities: { meshes: new Map() },
    camera,
    room,
    roomSet,
    faceplate: () => faceplate,
    stopPlay,
    present,
  });
  const fileNode = () => queries.buildIndex(3).bySpan.get("file")!;
  const detectNode = () => queries.buildIndex(3).bySpan.get("detect")!;
  return {
    session,
    navigation,
    camera,
    room,
    roomSet,
    stopPlay,
    present,
    fileNode,
    detectNode,
  };
}

describe("navigation", () => {
  beforeEach(resetPlantStore);

  it("enters a bay at its busiest moment without pausing", () => {
    const { session, navigation, camera, stopPlay } = setup();
    navigation.selectBay("split");
    expect(viewerLocation.get()).toEqual({ at: "bay", bayId: "split" });
    expect(session.cursor).toBe(2);
    expect(camera.enterBayRoom).toHaveBeenCalledWith("split");
    expect(stopPlay).not.toHaveBeenCalled();
    expect(shownText()?.title).toMatch(/^Bay · /);
    expect(shownText()?.hint).toContain("peak occupancy 1 at seq 2");
  });

  it("opens the flipbook only in the bubbles room", () => {
    const { navigation, room } = setup();
    navigation.selectBay("split");
    expect(room.rebuild).not.toHaveBeenCalled();
    navigation.selectBay(BUBBLES_INTERPRET_BAY);
    expect(room.rebuild).toHaveBeenCalledOnce();
  });

  it("ignores evaluate when the plant has none", () => {
    const { navigation, camera } = setup();
    navigation.selectBay("evaluate");
    expect(viewerLocation.get()).toBe(PLANT_LOCATION);
    expect(camera.enterBayRoom).not.toHaveBeenCalled();
  });

  it("drills into a span with children and walks back up", () => {
    const { session, navigation, camera, stopPlay, fileNode } = setup();
    session.cursor = 3;
    navigation.drillInto(fileNode());
    expect(stopPlay).toHaveBeenCalled();
    expect(viewerLocation.get()).toMatchObject({
      at: "spans",
      path: [{ id: "file" }],
    });
    expect(camera.flyToSpan).toHaveBeenCalledOnce();
    navigation.goUp();
    expect(viewerLocation.get()).toBe(PLANT_LOCATION);
    expect(camera.flyToOverview).toHaveBeenCalledOnce();
  });

  it("stays put on a span with nothing nested", () => {
    const { session, navigation, detectNode, present } = setup();
    session.cursor = 3;
    navigation.drillInto(detectNode(), { pause: false });
    expect(viewerLocation.get()).toBe(PLANT_LOCATION);
    expect(present).not.toHaveBeenCalled();
    expect(shownText()?.hint).toContain("has no nested spans yet");
  });

  it("leaves a room through the room set and the overview", () => {
    const { navigation, roomSet, camera, room } = setup();
    navigation.selectBay("split");
    navigation.exitRoom();
    expect(viewerLocation.get()).toBe(PLANT_LOCATION);
    expect(room.close).toHaveBeenCalled();
    expect(roomSet.exit).toHaveBeenCalledOnce();
    expect(camera.flyToOverview).toHaveBeenCalledOnce();
  });
});
