// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

/**
 * Pacing for the bubbles room. Python only reports domain facts (field
 * confidence, bubbles inside the confusion zone); this module decides how long
 * each field page holds: doubtful fields linger, the rest are fast forwarded.
 */

export type FieldPace = "think" | "quick" | "normal";

/** Fields at or above this confidence, with no confused bubble, are skimmed. */
const CONFIDENT_AT_LEAST = 0.9;

/** A sheet's field pages share this much play time at 1×. */
const SHEET_BUDGET_MS = 4500;
const FAST_PAGE_MS = 40;
/** The most of the budget that confident fields may take together. */
const FAST_SHARE_MS = 1500;
const SLOW_PAGE_MS = 1000;
/** The trailing sheet-wide page, which shows no towers. */
const SHEET_PAGE_MS = 420;
const MIN_SPEED = 0.25;

interface BubbleRow {
  name?: unknown;
  in_confusion_zone?: unknown;
}

export interface FieldAttrs {
  confidence?: unknown;
  bubble_items?: unknown;
}

export interface FieldStepInput {
  fieldId: string;
  detectAttrs?: FieldAttrs;
  interpretAttrs?: FieldAttrs;
}

interface QuickStreak {
  /** Zero-based position inside the run of consecutive quick fields. */
  position: number;
  length: number;
}

export interface FieldStepPlan {
  fieldId: string;
  pace: FieldPace;
  confidence: number | null;
  confusedBubbles: string[];
  quickStreak: QuickStreak | null;
}

/** Names of bubbles the interpretation flagged as inside the confusion zone. */
export function confusedBubbleNames(attrs: FieldAttrs | undefined): string[] {
  const items = attrs?.bubble_items;
  if (!Array.isArray(items)) return [];
  return (items as BubbleRow[]).flatMap((row, index) =>
    row?.in_confusion_zone === true
      ? [typeof row.name === "string" ? row.name : String(index)]
      : [],
  );
}

export function paceForField(
  confidence: number | null,
  confusedBubbles: readonly string[],
  lowConfidenceBelow: number,
): FieldPace {
  if (confusedBubbles.length > 0) return "think";
  if (confidence == null || !Number.isFinite(confidence)) return "normal";
  if (confidence < lowConfidenceBelow) return "think";
  return confidence >= CONFIDENT_AT_LEAST ? "quick" : "normal";
}

function numberOrNull(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

export function planFieldSteps(
  entries: readonly FieldStepInput[],
  lowConfidenceBelow: number,
): FieldStepPlan[] {
  const plans: FieldStepPlan[] = entries.map((entry) => {
    const confidence = numberOrNull(entry.detectAttrs?.confidence);
    const confusedBubbles = confusedBubbleNames(entry.interpretAttrs);
    return {
      fieldId: entry.fieldId,
      pace: paceForField(confidence, confusedBubbles, lowConfidenceBelow),
      confidence,
      confusedBubbles,
      quickStreak: null,
    };
  });
  let runStart = 0;
  for (let i = 0; i <= plans.length; i += 1) {
    const inRun = i < plans.length && plans[i]?.pace === "quick";
    if (inRun) continue;
    const length = i - runStart;
    for (let j = runStart; j < i; j += 1) {
      plans[j]!.quickStreak = { position: j - runStart, length };
    }
    runStart = i + 1;
  }
  return plans;
}

export function fieldPageMs(
  plans: readonly FieldStepPlan[],
  index: number,
  speed: number,
): number {
  const doubtful = plans.filter((plan) => plan.pace === "think").length;
  const confident = plans.length - doubtful;
  const fastMs = Math.min(FAST_PAGE_MS, FAST_SHARE_MS / Math.max(confident, 1));
  const slowMs = Math.min(
    SLOW_PAGE_MS,
    (SHEET_BUDGET_MS - fastMs * confident) / Math.max(doubtful, 1),
  );
  const pace = plans[index]?.pace;
  const pageMs = !pace ? SHEET_PAGE_MS : pace === "think" ? slowMs : fastMs;
  return pageMs / Math.max(Number(speed) || 0, MIN_SPEED);
}

/** Index after moving `delta` pages, or null when that runs off either end. */
export function nextStepIndex(
  index: number,
  pageCount: number,
  delta: number,
): number | null {
  const next = index + delta;
  return next < 0 || next >= pageCount ? null : next;
}

/** Plan for a page; null on the trailing sheet-wide page and out of range. */
export function planAt(
  plans: readonly FieldStepPlan[],
  index: number,
): FieldStepPlan | null {
  return plans[index] ?? null;
}
