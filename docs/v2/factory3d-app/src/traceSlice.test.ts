// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

import { describe, expect, it } from "vitest";

import { eventsUpTo, workerCount } from "./domain/traceSlice.ts";

describe("trace slice", () => {
  it("keeps the events at or before the cursor, unnumbered ones included", () => {
    const events = [{ seq: 1 }, {}, { seq: 3 }, { seq: 2 }];
    expect(eventsUpTo(events, 2)).toEqual([{ seq: 1 }, {}, { seq: 2 }]);
  });

  it("prefers sheet workers, then the parallel peak, then the fallback", () => {
    expect(workerCount({ sheetWorkers: 2, maxParallelWorkers: 5 }, 4)).toBe(2);
    expect(workerCount({ maxParallelWorkers: 5 }, 4)).toBe(5);
    expect(workerCount({}, 4)).toBe(4);
  });
});
