// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

import { beforeEach, describe, expect, it, vi } from "vitest";
import {
  plantStore,
  publish,
  resetPlantStore,
  shownHint,
  shownTitle,
} from "./store/plantStore.ts";

describe("plant store", () => {
  beforeEach(resetPlantStore);

  it("notifies only when a published value changes", () => {
    const listener = vi.fn();
    const unsubscribe = plantStore.subscribe(listener);
    publish({ cursor: 4, status: { ...plantStore.getState().status } });
    publish({ cursor: 4 });
    unsubscribe();
    expect(listener).toHaveBeenCalledTimes(1);
  });

  it("keeps the previous object when the new one is equal", () => {
    publish({ evalScroll: { rows: 3, id: 1 } });
    const first = plantStore.getState().evalScroll;
    publish({ evalScroll: { rows: 3, id: 1 } });
    expect(plantStore.getState().evalScroll).toBe(first);
  });
});

describe("faceplate notice", () => {
  it("stands in for the title and hint it names", () => {
    resetPlantStore();
    publish({ faceTitle: "run", faceHint: "base" });
    publish({ faceNotice: { title: null, hint: "passing" } });
    expect(shownTitle(plantStore.getState())).toBe("run");
    expect(shownHint(plantStore.getState())).toBe("passing");
    publish({ faceNotice: { title: "Bay", hint: "inside" } });
    expect(shownTitle(plantStore.getState())).toBe("Bay");
    publish({ faceNotice: null });
    expect(shownHint(plantStore.getState())).toBe("base");
  });
});
