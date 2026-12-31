// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

import { afterEach, describe, expect, it, vi } from "vitest";

import { createSampleLoader } from "./plant/trace/loading.ts";
import { plantStore, resetPlantStore } from "./store/plantStore.ts";

const catalog = {
  samples: [
    { id: "slow", label: "Slow", file: "slow.ndjson" },
    { id: "fast", label: "Fast", file: "fast.ndjson" },
  ],
};

/** Fetch whose sample traces resolve only when released, by file name. */
function heldFetch() {
  const held = new Map<string, () => void>();
  vi.stubGlobal("fetch", (url: string) => {
    const name = url.split("/").pop() ?? "";
    const response = {
      ok: true,
      arrayBuffer: () => new Response(name).arrayBuffer(),
    };
    return new Promise((done) => {
      held.set(name, () => {
        done(response);
      });
    });
  });
  return (name: string) => held.get(name)?.();
}

function createLoader({
  isDisposed = () => false,
}: { isDisposed?: () => boolean } = {}) {
  const adopted: string[] = [];
  const loader = createSampleLoader({
    session: { catalog },
    activityHost: { use: () => undefined },
    adopt: (_text, label) => adopted.push(label),
    isDisposed,
  });
  return { loader, adopted };
}

describe("sample loader", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("keeps the last picked sample when an earlier one arrives later", async () => {
    const release = heldFetch();
    const { loader, adopted } = createLoader();
    const first = loader.loadSample("slow");
    const second = loader.loadSample("fast");
    release("fast.ndjson");
    await second;
    release("slow.ndjson");
    await first;
    expect(adopted).toEqual(["Fast"]);
  });

  it("publishes nothing for a load that fails after disposal", async () => {
    vi.stubGlobal("fetch", () => Promise.resolve({ ok: false }));
    const { loader } = createLoader({ isDisposed: () => true });
    resetPlantStore();
    const before = plantStore.getState().sourceText;
    await loader.loadSample("slow");
    await loader.loadCatalog();
    expect(plantStore.getState().sourceText).toBe(before);
  });

  it("keeps a picked file when an earlier sample arrives later", async () => {
    const release = heldFetch();
    const { loader, adopted } = createLoader();
    const sample = loader.loadSample("slow");
    await loader.loadFile(new File(["{}"], "mine.ndjson"));
    release("slow.ndjson");
    await sample;
    expect(adopted).toEqual(["mine.ndjson"]);
  });
});
