// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

import { describe, expect, it } from "vitest";
import { evaluateSheetTable } from "./paint/evaluateScoreboard.ts";
import { eventLogModel } from "./ui/eventLogModel.ts";
import { projectL0 } from "./domain/projectL0.ts";
import {
  buildFaceplateBody,
  confidenceText,
  type FaceplateSources,
} from "./ui/faceplate/faceplateModel.ts";
import { evaluateModel } from "./ui/faceplate/evaluateModel.ts";
import { spanRow } from "./ui/faceplate/spanRow.ts";
import { sheetSparkModel } from "./ui/sparkModel.ts";

const scored = (seq: number, sheetId: string) => ({
  seq,
  status: "finished",
  sheet_id: sheetId,
  kind: "omr.file.evaluation.question_scored",
  attrs: { question: `q${seq}`, verdict: "correct", delta: 2, score: 2 },
});

const evalHud = { score: 2, explanation: null, confidence: 0.5 };

describe("faceplate view models", () => {
  it("describes a span button", () => {
    const row = spanRow({
      span_id: "s1",
      kind: "omr.file.process",
      status: "finished",
      sheet_id: "a.jpg",
      duration_s: 0.5,
      parent_id: null,
      field_id: null,
      destination: null,
      attrs: {},
      child_ids: ["c1", "c2"],
    });
    expect(row).toEqual({
      spanId: "s1",
      hasKids: true,
      kind: "process",
      meta: "finished · 0.5000s · a.jpg · 2 children",
    });
  });

  it("moves eval focus to a board that exists and lists tabs", () => {
    const { model, focusSheetId } = evaluateModel({
      events: [scored(1, "a.jpg"), scored(2, "b.jpg")],
      evalHud,
      workers: 2,
      focusSheetId: "gone.jpg",
    });
    expect(focusSheetId).toBe("b.jpg");
    expect(model.tabs?.map((tab) => tab.active)).toEqual([false, true]);
    expect(model.score.confidence).toBe("0.50");
    expect(model.table?.rows[0]?.delta).toBe("+2");
  });

  it("has no table before a question is scored", () => {
    expect(evaluateSheetTable(null)).toBeNull();
  });

  it("omits confidence without any reading", () => {
    expect(confidenceText({})).toBeNull();
    expect(confidenceText({ sheetConfidence: 0.4, lowBelow: 0.5 })).toBe(
      "confidence sheet 0.40 · low<0.5",
    );
  });

  it("leaves a missing readout unit empty", () => {
    const sources: FaceplateSources = {
      evaluateHudSummary: () => evalHud,
      topSlowFields: () => [],
      sheetsAtBay: () => [],
      sheetConfidenceSummary: () => ({}),
      latestSignalCentrePoints: () => [{ code: "x.last", value: 1, unit: undefined }],
      durationHistogram: () => ({ title: "", spark: { bars: [], labels: [] } }),
      currentStepDuration: () => null,
      maxWallTs: () => null,
    };
    const deps = { locatedBay: () => null, bayForKind: () => null };
    const { body } = buildFaceplateBody(
      {
        state: projectL0([], 0, deps),
        eventsUpTo: [],
        nodes: [],
        cursor: 0,
        selectedBayId: null,
        plantIncludesEvaluate: false,
        activeKindTracks: [],
        bubblesRoomSelected: false,
        sheetFocus: null,
        evalFocusSheetId: null,
      },
      sources,
    );
    expect(body.points[0]?.unit).toBe("");
  });

  it("shows the end of the log when no event reaches the cursor", () => {
    const events = Array.from({ length: 40 }, (_, i) => scored(i + 1, "a.jpg"));
    const model = eventLogModel(events, {
      cursorSeq: 1000,
      followLatest: false,
      playing: false,
      viewH: 220,
      animIdle: true,
    });
    expect(model.meta).toBe("seq ≤ 1000 · showing 27–40 / 40");
  });

  it("shows stubs for an empty sheet histogram", () => {
    expect(sheetSparkModel([]).bars.every((bar) => bar.height === 2)).toBe(true);
    expect(sheetSparkModel([0.2]).bars[2]).toEqual({
      height: 100,
      title: "0.25: 1",
    });
  });

  it("marks the row at the cursor", () => {
    const model = eventLogModel([scored(1, "a.jpg"), scored(2, "a.jpg")], {
      cursorSeq: 2,
      followLatest: true,
      playing: false,
      viewH: 220,
      animIdle: true,
    });
    expect(model.meta).toBe("seq ≤ 2 · showing 1–2 / 2");
    expect(model.rows.map((row) => row.dotTitle)).toEqual(["", "anim idle"]);
  });
});
