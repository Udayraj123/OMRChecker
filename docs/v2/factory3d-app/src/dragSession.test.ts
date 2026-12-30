// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

import { describe, expect, it, vi } from "vitest";
import { createDragSession } from "./ui/dragSession.ts";

function setup() {
  const moved = vi.fn();
  const onActive = vi.fn();
  const onEnd = vi.fn();
  const session = createDragSession({
    startDrag: (down) => (point) => {
      moved(point.clientY - down.clientY);
    },
    onActive,
    onEnd,
  });
  return { session, moved, onActive, onEnd };
}

const at = (clientY: number) => ({ clientX: 0, clientY });

describe("drag session", () => {
  it("reports moves relative to the press and ends once", () => {
    const { session, moved, onActive, onEnd } = setup();
    session.down(at(500));
    session.move(at(540));
    session.up();
    session.up();
    session.move(at(600));
    expect(moved.mock.calls).toEqual([[40]]);
    expect(onActive.mock.calls).toEqual([[true], [false]]);
    expect(onEnd).toHaveBeenCalledTimes(1);
  });

  it("ignores moves before a press", () => {
    const { session, moved, onEnd } = setup();
    session.move(at(10));
    session.up();
    expect(moved).not.toHaveBeenCalled();
    expect(onEnd).not.toHaveBeenCalled();
  });
});
