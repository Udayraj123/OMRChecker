import { describe, expect, it } from "vitest";
import {
  durationHistogram,
  signalCentrePoints,
  slowestFields,
  stepDuration,
} from "./plant/hud/traceStats.ts";

const leaf = (seq: number, fieldId: string, duration: number, extra = {}) => ({
  seq,
  status: "finished",
  kind: "omr.field.detect",
  field_id: fieldId,
  sheet_id: "s1",
  span_id: `span-${seq}`,
  duration_s: duration,
  ...extra,
});

describe("trace stats", () => {
  it("ranks a sheet's finished fields, slowest first", () => {
    const events = [
      leaf(1, "q1", 0.001),
      leaf(2, "q2", 0.004),
      leaf(3, "q3", 0.009, { sheet_id: "s2" }),
      leaf(4, "q4", 0.002, { status: "started" }),
    ];

    expect(slowestFields(events, "s1").map((row) => row.fieldId)).toEqual(["q2", "q1"]);
  });

  it("counts every field duration in the histogram", () => {
    expect(durationHistogram([]).title).toContain("no field leaves yet");
    expect(durationHistogram([leaf(1, "q1", 0.001)]).title).toContain("n=1");
  });

  it("prefers the focused span's latest duration, else any", () => {
    const events = [leaf(1, "q1", 0.001), leaf(2, "q2", 0.002)];

    expect(stepDuration(events, "span-1")?.fieldId).toBe("q1");
    expect(stepDuration(events, "missing")?.fieldId).toBe("q2");
    expect(stepDuration([], null)).toBeNull();
  });

  it("lists the last signal and each cut once per strategy", () => {
    const layer = {
      strategyId: "local",
      signals: [
        { value: 1, unit: "px" },
        { value: 2, unit: "px" },
      ],
      cuts: [{ label: "thr", value: 3, unit: "px" }],
    };

    expect(signalCentrePoints([layer, layer])).toEqual([
      { code: "local.last", value: 2, unit: "px" },
      { code: "local.thr", value: 3, unit: "px" },
    ]);
  });
});
