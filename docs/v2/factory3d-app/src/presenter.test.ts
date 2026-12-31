// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

import { describe, expect, it, vi } from "vitest";

import { bayLocation, PLANT_LOCATION, type Location } from "./domain/location.ts";
import { projectL0 } from "./domain/projectL0.ts";
import { createPresenter } from "./plant/runtime/presenter.ts";
import type { FrameView, Pool } from "./scene/pool.ts";

const events = [{ seq: 1, sheet_id: "a.jpg", kind: "omr.file.process" }];
const deps = { locatedBay: () => null, bayForKind: () => null };

function setup() {
  const session = {
    events,
    cursor: 1,
    playing: false,
    feLatchMode: "off" as const,
  };
  let where: Location = PLANT_LOCATION;
  const views: FrameView[] = [];
  const applied: string[] = [];
  const pool = (name: string): Pool => ({
    apply: (view) => {
      applied.push(name);
      views.push(view);
    },
  });
  const release = vi.fn();
  const pools = [pool("packets"), { ...pool("walls"), release }];
  const presenter = createPresenter({
    session,
    location: { get: () => where },
    queries: {
      projectL0: (cursor) => projectL0(events, cursor, deps),
      buildIndex: () => ({ cursor: 1, bySpan: new Map(), children: new Map() }),
    },
    ingress: { hold: (locations) => locations },
    flipbook: { book: null },
    pools,
  });
  const enter = (bayId: string) => {
    where = bayLocation(bayId);
  };
  return { session, presenter, release, views, applied, enter };
}

describe("presenter", () => {
  it("applies every pool in order with one view", () => {
    const { presenter, applied, views } = setup();
    presenter.present();
    expect(applied).toEqual(["packets", "walls"]);
    expect(views[1]).toBe(views[0]);
  });

  it("repaints lightly on a play tick and fully when the location changes", () => {
    const { session, presenter, views, enter } = setup();
    session.playing = true;
    presenter.present();
    session.cursor = 2;
    presenter.present();
    expect(views.at(-1)).toMatchObject({ light: true, force: false });
    enter("split");
    presenter.present();
    expect(views.at(-1)).toMatchObject({ light: false, force: true });
  });

  it("passes a release on to the pools", () => {
    const { presenter, release } = setup();
    presenter.release();
    expect(release).toHaveBeenCalledOnce();
  });
});
