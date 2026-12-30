// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

import * as THREE from "three";
import { afterEach, describe, expect, it, vi } from "vitest";

import { bayLocation } from "./domain/location.ts";
import { BUBBLES_INTERPRET_BAY } from "./domain/plantBays.ts";
import { paintFieldFlipbookPage } from "./paint/fieldFlipbook.ts";
import { createPreviewWalls } from "./scene/pools/previewWalls.ts";
import { faceplateLightSignature } from "./ui/faceplate/faceplateModel.ts";

const BAY = "pp.crop_page";
const previewEvent = (seq: number) => ({
  seq,
  sheet_id: "a.jpg",
  kind: "omr.file.preprocessor.crop_page",
  status: "finished",
  attrs: { bay: BAY, preview_pre: "data:pre", preview_post: "data:post" },
});

function previewSetup() {
  const calls = { clears: 0 };
  const gradient = { addColorStop: vi.fn() };
  const context = new Proxy(
    { clearRect: () => (calls.clears += 1) },
    {
      get: (target, key): unknown =>
        key === "clearRect" ? target.clearRect : () => gradient,
    },
  );
  vi.stubGlobal("document", {
    createElement: () => ({ width: 0, height: 0, getContext: () => context }),
  });
  vi.stubGlobal("Image", vi.fn());
  const meshes = new Map<string, THREE.Mesh>();
  let previews: { bayId: string; texture: THREE.Texture }[] = [];
  const walls = createPreviewWalls({
    registry: {
      content: { getState: () => ({ previews }) },
      commit: (patch: { previews: typeof previews }) => {
        previews = patch.previews;
        for (const spec of previews) meshes.set(spec.bayId, new THREE.Mesh());
      },
      previews: meshes,
      walls: new Map(),
    } as never,
    layout: { junctionIds: [BAY], positions: { [BAY]: new THREE.Vector3() } },
  });
  return { walls, calls };
}

describe("preview walls", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("repaints an idle panel only when its content changes", () => {
    const { walls, calls } = previewSetup();
    walls.paint({}, [previewEvent(1)]);
    walls.paint({}, [previewEvent(1)]);
    expect(calls.clears).toBe(1);
    walls.paint({}, [previewEvent(1), previewEvent(2)]);
    expect(calls.clears).toBe(2);
  });

  it("disposes the texture when the canvas changes size", () => {
    const { walls } = previewSetup();
    walls.paint({}, [previewEvent(1)]);
    const disposed = vi.fn();
    walls.panels.get(BAY)!.texture.addEventListener("dispose", disposed);
    walls.place(bayLocation(BAY));
    walls.place(bayLocation(BAY));
    expect(disposed).toHaveBeenCalledTimes(1);
  });
});

describe("faceplate light signature", () => {
  it("changes as the cursor moves over the same spans", () => {
    const base = { focusParent: null, selectedBayId: null, nodes: [], intensity: 1 };
    expect(faceplateLightSignature({ ...base, cursor: 1 })).not.toBe(
      faceplateLightSignature({ ...base, cursor: 2 }),
    );
  });
});

describe("flipbook global page", () => {
  it("reads the sheet thresholds from the interpret bay", () => {
    const layersForBay = vi.fn(() => []);
    const book = { entries: [{}], index: 1 } as never;
    const context = { fillText: vi.fn() } as never;
    const plot = { left: 0, right: 1, top: 0, bottom: 1 } as never;
    paintFieldFlipbookPage(context, {} as never, plot, [], {
      book,
      cursor: 1,
      layersForBay,
      meanBarBinSize: 1,
    });
    expect(layersForBay).toHaveBeenCalledWith([], BUBBLES_INTERPRET_BAY);
  });
});
