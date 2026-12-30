// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Field-op analytics projections for recorded run events. Python:
// src/core/run_log/events.py (project_field_op_counts / project_field_op_duration_histogram).

const KIND_THRESHOLD =
  "omr.file.interpretation.bubbles_threshold.threshold_calculation";
const DETECTION_PREFIX = "omr.file.detection.";
const INTERPRETATION_PREFIX = "omr.file.interpretation.";

const PHASES = ["detect", "reduce", "interpret", "produce", "analytics"] as const;

const FIELD_DURATION_BUCKETS = [0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1];
const FIELD_DURATION_BUCKET_LABELS = [
  "0.001",
  "0.005",
  "0.01",
  "0.025",
  "0.05",
  "0.1",
  "0.25",
  "0.5",
  "1",
] as const;

export type FieldOpPhase = (typeof PHASES)[number];

export interface FieldOpEvent {
  seq: number;
  kind: string;
  status?: string;
  phase?: string;
  field_id?: string;
  duration_s?: number;
  attrs?: { phase?: string; field_id?: string };
}

export type FieldOpCounts = Record<FieldOpPhase, number>;

export interface FieldDurationPhaseHistogram {
  buckets: Record<string, number>;
  sum: number;
  count: number;
}

export type FieldDurationHistogram = Record<FieldOpPhase, FieldDurationPhaseHistogram>;

function fieldId(event: FieldOpEvent): string {
  return event.field_id ?? event.attrs?.field_id ?? "";
}

function phaseForEvent(event: FieldOpEvent): FieldOpPhase | null {
  if (event.status === "started") {
    return null;
  }
  const kind = event.kind;
  if (kind.startsWith(DETECTION_PREFIX) && fieldId(event)) {
    return "detect";
  }
  if (kind === KIND_THRESHOLD) {
    return "reduce";
  }
  if (
    kind.startsWith(INTERPRETATION_PREFIX) &&
    kind !== KIND_THRESHOLD &&
    fieldId(event)
  ) {
    if (event.attrs?.phase === "produce" || event.phase === "produce") {
      return "produce";
    }
    return "interpret";
  }
  return null;
}

export function projectFieldOpCounts(
  events: readonly FieldOpEvent[],
  cursor?: number,
): FieldOpCounts {
  const counts: FieldOpCounts = {
    detect: 0,
    reduce: 0,
    interpret: 0,
    produce: 0,
    analytics: 0,
  };
  for (const event of events) {
    if (cursor !== undefined && event.seq > cursor) {
      break;
    }
    const phase = phaseForEvent(event);
    if (phase !== null) {
      counts[phase] += 1;
    }
  }
  return counts;
}

export function projectFieldOpDurationHistogram(
  events: readonly FieldOpEvent[],
  cursor?: number,
): FieldDurationHistogram {
  const labels = [...FIELD_DURATION_BUCKET_LABELS, "+Inf"];
  const histograms = Object.fromEntries(
    PHASES.map((phase) => [
      phase,
      {
        buckets: Object.fromEntries(labels.map((label) => [label, 0])),
        sum: 0,
        count: 0,
      } satisfies FieldDurationPhaseHistogram,
    ]),
  ) as FieldDurationHistogram;

  for (const event of events) {
    if (cursor !== undefined && event.seq > cursor) {
      break;
    }
    const phase = phaseForEvent(event);
    if (phase === null) {
      continue;
    }
    const duration = event.duration_s;
    if (typeof duration !== "number") {
      continue;
    }
    const phaseHist = histograms[phase];
    const label = labels[bucketIndex(duration)] ?? "+Inf";
    phaseHist.buckets[label] = (phaseHist.buckets[label] ?? 0) + 1;
    phaseHist.sum = Math.round((phaseHist.sum + duration) * 1e6) / 1e6;
    phaseHist.count += 1;
  }
  return histograms;
}

function bucketIndex(seconds: number): number {
  const index = FIELD_DURATION_BUCKETS.findIndex((bound) => seconds <= bound);
  return index === -1 ? FIELD_DURATION_BUCKETS.length : index;
}
