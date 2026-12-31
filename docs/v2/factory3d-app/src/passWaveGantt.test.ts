import { describe, expect, it } from "vitest";
import { collectPassWaveBars, phaseForEvent, PHASE_ORDER } from "./ui/passWaveGantt.ts";
import type { FactoryEvent } from "./types/index.ts";

describe("phaseForEvent", () => {
  it("maps detection / reduce / interpret / produce leaves", () => {
    expect(
      phaseForEvent({
        kind: "omr.file.detection.bubbles_threshold",
        status: "finished",
        field_id: "q1",
      }),
    ).toBe("detect");
    expect(
      phaseForEvent({
        kind: "omr.file.interpretation.bubbles_threshold.threshold_calculation",
        status: "finished",
      }),
    ).toBe("reduce");
    expect(
      phaseForEvent({
        kind: "omr.file.interpretation.bubbles_threshold",
        status: "finished",
        field_id: "q1",
      }),
    ).toBe("interpret");
    expect(
      phaseForEvent({
        kind: "omr.file.interpretation.ocr",
        status: "finished",
        field_id: "ocr1",
        attrs: { phase: "produce" },
      }),
    ).toBe("produce");
    expect(
      phaseForEvent({
        kind: "omr.file.detection.bubbles_threshold",
        status: "started",
        field_id: "q1",
      }),
    ).toBeNull();
  });
});

describe("collectPassWaveBars", () => {
  it("orders by seq, caps length, and tracks reduce", () => {
    const events: FactoryEvent[] = [
      {
        seq: 2,
        kind: "omr.file.detection.bubbles_threshold",
        status: "finished",
        field_id: "q2",
        duration_s: 0.02,
        sheet_id: "a.jpg",
      },
      {
        seq: 1,
        kind: "omr.file.detection.bubbles_threshold",
        status: "finished",
        field_id: "q1",
        duration_s: 0.01,
        sheet_id: "a.jpg",
      },
      {
        seq: 3,
        kind: "omr.file.interpretation.bubbles_threshold.threshold_calculation",
        status: "finished",
        duration_s: 0.05,
        sheet_id: "a.jpg",
      },
      {
        seq: 4,
        kind: "omr.file.detection.bubbles_threshold",
        status: "finished",
        field_id: "q9",
        duration_s: 0.01,
        sheet_id: "b.jpg",
      },
    ];
    const board = collectPassWaveBars(events, { sheetId: "a.jpg", maxBars: 10 });
    expect(board.phaseOrder).toEqual(PHASE_ORDER);
    expect(board.reduceFinished).toBe(true);
    expect(board.bars.map((b) => b.seq)).toEqual([1, 2, 3]);
    expect(board.bars[0]?.fieldId).toBe("q1");
    expect(board.maxDuration).toBeCloseTo(0.05);
  });
});
