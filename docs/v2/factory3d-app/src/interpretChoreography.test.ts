// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import {
  confusedBubbleNames,
  nextStepIndex,
  paceForField,
  planAt,
  planFieldSteps,
  fieldPageMs,
  type FieldStepInput,
} from "./domain/interpretChoreography.ts";

const LOW = 0.55;

function field(
  fieldId: string,
  confidence: number | undefined,
  confused: string[] = [],
  total = 4,
): FieldStepInput {
  return {
    fieldId,
    detectAttrs: confidence === undefined ? {} : { confidence },
    interpretAttrs: {
      bubble_items: Array.from({ length: total }, (_, i) => ({
        name: `b${i}`,
        in_confusion_zone: confused.includes(`b${i}`),
      })),
    },
  };
}

describe("confusedBubbleNames", () => {
  it("lists bubbles flagged inside the confusion zone", () => {
    const entry = field("q1", 0.8, ["b1", "b3"]);
    expect(confusedBubbleNames(entry.interpretAttrs)).toEqual(["b1", "b3"]);
  });

  it("is empty when the attrs are missing", () => {
    expect(confusedBubbleNames(undefined)).toEqual([]);
    expect(confusedBubbleNames({})).toEqual([]);
    expect(confusedBubbleNames({ bubble_items: [{ name: "a" }] })).toEqual([]);
  });

  it("reads the same flags the Python lab fixtures expect", () => {
    const fixture = JSON.parse(
      readFileSync(
        resolve(import.meta.dirname, "fixtures/confusion/near-threshold.json"),
        "utf8",
      ),
    ) as { expected_in_confusion_zone: boolean[] };
    const attrs = {
      bubble_items: fixture.expected_in_confusion_zone.map((flag, i) => ({
        name: `b${i}`,
        in_confusion_zone: flag,
      })),
    };
    expect(confusedBubbleNames(attrs)).toEqual(["b3"]);
  });
});

describe("paceForField", () => {
  it("thinks on any confused bubble even when confidence is high", () => {
    expect(paceForField(0.99, ["b1"], LOW)).toBe("think");
  });

  it("thinks on low confidence without confusion", () => {
    expect(paceForField(0.4, [], LOW)).toBe("think");
  });

  it("goes quick only when confident and unconfused", () => {
    expect(paceForField(0.9, [], LOW)).toBe("quick");
    expect(paceForField(0.89, [], LOW)).toBe("normal");
  });

  it("treats the low-confidence bound as exclusive", () => {
    expect(paceForField(0.55, [], LOW)).toBe("normal");
    expect(paceForField(0.549, [], LOW)).toBe("think");
  });

  it("falls back to normal when confidence is unknown", () => {
    expect(paceForField(null, [], LOW)).toBe("normal");
    expect(paceForField(Number.NaN, [], LOW)).toBe("normal");
  });
});

describe("planFieldSteps", () => {
  const plans = planFieldSteps(
    [
      field("q1", 0.95),
      field("q2", 0.97),
      field("q3", 0.99),
      field("q4", 0.7),
      field("q5", 0.95, ["b2"]),
      field("q6", 0.95),
    ],
    LOW,
  );

  it("plans one step per field in order", () => {
    expect(plans.map((p) => [p.fieldId, p.pace])).toEqual([
      ["q1", "quick"],
      ["q2", "quick"],
      ["q3", "quick"],
      ["q4", "normal"],
      ["q5", "think"],
      ["q6", "quick"],
    ]);
  });

  it("numbers each consecutive quick run so it can be sliced as one streak", () => {
    expect(plans.map((p) => p.quickStreak)).toEqual([
      { position: 0, length: 3 },
      { position: 1, length: 3 },
      { position: 2, length: 3 },
      null,
      null,
      { position: 0, length: 1 },
    ]);
  });

  it("carries the confused bubble names for the thinking pose", () => {
    expect(plans[4]?.confusedBubbles).toEqual(["b2"]);
  });

  it("plans nothing for an empty sheet", () => {
    expect(planFieldSteps([], LOW)).toEqual([]);
  });
});

describe("fieldPageMs", () => {
  const sheet = (thinking: number, confident: number) =>
    planFieldSteps(
      [
        ...Array.from({ length: thinking }, (_, i) => field(`t${i}`, 0.1)),
        ...Array.from({ length: confident }, (_, i) => field(`c${i}`, 0.99)),
      ],
      LOW,
    );
  const sheetMs = (plans: ReturnType<typeof sheet>) =>
    plans.reduce((total, _plan, index) => total + fieldPageMs(plans, index, 1), 0);

  it("fast forwards confident fields and lingers on doubtful ones", () => {
    const plans = sheet(1, 1);
    expect(fieldPageMs(plans, 0, 1)).toBe(1000);
    expect(fieldPageMs(plans, 1, 1)).toBe(40);
  });

  it.each([
    [0, 114],
    [6, 108],
    [114, 0],
    [200, 200],
  ])("plays %i doubtful and %i confident fields within 5 seconds", (low, high) => {
    expect(sheetMs(sheet(low, high))).toBeLessThan(5000);
  });

  it("scales with the play speed, treating a missing speed as the slowest", () => {
    const plans = sheet(1, 1);
    expect(fieldPageMs(plans, 0, 2)).toBe(500);
    expect(fieldPageMs(plans, 0, 0)).toBe(fieldPageMs(plans, 0, 0.25));
  });

  it("keeps a readable beat on the trailing sheet-wide page", () => {
    expect(fieldPageMs(sheet(1, 1), 2, 1)).toBe(420);
  });
});

describe("step api", () => {
  it("moves one step and stops at the ends", () => {
    expect(nextStepIndex(0, 3, 1)).toBe(1);
    expect(nextStepIndex(2, 3, 1)).toBeNull();
    expect(nextStepIndex(0, 3, -1)).toBeNull();
    expect(nextStepIndex(2, 3, -1)).toBe(1);
  });

  it("returns the plan for a field page and none for the trailing page", () => {
    const plans = planFieldSteps([field("q1", 0.95)], LOW);
    expect(planAt(plans, 0)?.fieldId).toBe("q1");
    expect(planAt(plans, 1)).toBeNull();
    expect(planAt(plans, -1)).toBeNull();
  });
});
