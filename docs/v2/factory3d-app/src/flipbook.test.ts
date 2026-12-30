// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

import { beforeEach, describe, expect, it } from "vitest";

import { bayLocation } from "./domain/location.ts";
import { BUBBLES_INTERPRET_BAY } from "./domain/plantBays.ts";
import { createFlipbook } from "./plant/rooms/flipbook.ts";
import { plantStore, resetPlantStore } from "./store/plantStore.ts";

const detected = (seq: number, fieldId: string) => ({
  seq,
  field_id: fieldId,
  sheet_id: "a.jpg",
  kind: "omr.file.detection.bubbles_threshold",
  status: "finished",
});

function setup(cursor: number) {
  const session = { events: [detected(1, "q1"), detected(2, "q2")], cursor, maxSeq: 2 };
  const flipbook = createFlipbook({
    session,
    location: { get: () => bayLocation(BUBBLES_INTERPRET_BAY) },
    lowConfidenceBelow: () => 0.5,
  });
  return { session, flipbook };
}

const storedPage = () => plantStore.getState().roomPage;

describe("field flipbook page", () => {
  beforeEach(resetPlantStore);

  it("is stored, starting at the field read at the cursor", () => {
    const { flipbook } = setup(2);
    flipbook.rebuild();
    expect(storedPage()).toBe(1);
    expect(flipbook.book?.index).toBe(1);
  });

  it("moves with each step and takes the cursor along", () => {
    const { session, flipbook } = setup(1);
    flipbook.rebuild();
    flipbook.advance(1);
    expect(storedPage()).toBe(1);
    expect(session.cursor).toBe(2);
    flipbook.apply(-1);
    expect(storedPage()).toBe(2);
    expect(flipbook.onGlobalPage()).toBe(true);
  });

  it("is forgotten when the room closes", () => {
    const { flipbook } = setup(2);
    flipbook.rebuild();
    flipbook.close();
    expect(storedPage()).toBe(0);
    expect(flipbook.book).toBeNull();
  });
});
