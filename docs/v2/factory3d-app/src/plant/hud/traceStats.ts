/** HUD and faceplate readouts computed from the events at the cursor. */
import { shortKind } from "../../domain/spanIndex.ts";
import { formatDurationEdge, sparkModel } from "../../ui/sparkModel.ts";
import type {
  DurationHistogram,
  SignalPoint,
  SlowFieldRow,
} from "../../ui/faceplate/faceplateModel.ts";
import type { FactoryEvent } from "../../types/index.ts";

const EMPTY_TRACE_EDGES = [5e-5, 1e-4, 2.5e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2];

type TimedEvent = FactoryEvent & { duration_s: number };

const isTimed = (event: FactoryEvent): event is TimedEvent =>
  event.status === "finished" && typeof event.duration_s === "number";

const fieldIdOf = (event: FactoryEvent) => event.field_id || event.attrs?.field_id;

/** Log-spaced edges from observed field durations (sub-ms aware). */
function durationBins(durations: readonly number[], binCount = 8) {
  let edges = EMPTY_TRACE_EDGES;
  if (durations.length) {
    const sorted = [...durations].sort((a, b) => a - b);
    let lo = Math.max(sorted[0]!, 1e-7);
    let hi = Math.max(sorted[sorted.length - 1]!, lo * 1.01);
    if (hi <= lo) {
      lo = Math.max(lo * 0.5, 1e-7);
      hi = lo * 4;
    }
    const logLo = Math.log(lo);
    const logHi = Math.log(hi);
    edges = [];
    for (let i = 1; i <= binCount; i += 1) {
      edges.push(Math.exp(logLo + ((logHi - logLo) * i) / binCount));
    }
    edges[edges.length - 1] = Math.max(edges[edges.length - 1]!, hi);
  }
  return { edges, labels: [...edges.map(formatDurationEdge), "+∞"] };
}

export function durationHistogram(
  eventsUpTo: readonly FactoryEvent[],
): DurationHistogram {
  const durations = eventsUpTo
    .filter(isTimed)
    .filter((event) => fieldIdOf(event))
    .map((event) => event.duration_s);
  const { edges, labels } = durationBins(durations);
  const buckets = labels.map(() => 0);
  for (const duration of durations) {
    let idx = edges.findIndex((edge) => duration <= edge);
    if (idx < 0) idx = edges.length; // +Inf
    buckets[idx]! += 1;
  }
  const total = buckets.reduce((sum, count) => sum + count, 0);
  const rangeHint = durations.length
    ? ` · ${formatDurationEdge(Math.min(...durations))}–${formatDurationEdge(Math.max(...durations))}`
    : "";
  return {
    title: `field duration${total ? ` · n=${total}${rangeHint}` : " · no field leaves yet"}`,
    spark: sparkModel(buckets, labels, 4),
  };
}

export function slowestFields(
  eventsUpTo: readonly FactoryEvent[],
  sheetId: string | null | undefined,
  limit = 6,
) {
  const rows: SlowFieldRow[] = [];
  for (const event of eventsUpTo) {
    const fieldId = fieldIdOf(event);
    if (!isTimed(event) || !fieldId) continue;
    if (sheetId && event.sheet_id && event.sheet_id !== sheetId) continue;
    rows.push({
      fieldId,
      kind: shortKind(event.kind),
      duration_s: event.duration_s,
    });
  }
  rows.sort((a, b) => b.duration_s - a.duration_s);
  return rows.slice(0, limit);
}

interface SignalValue {
  value: number;
  unit?: string;
}

interface SignalLayer {
  strategyId: string;
  signals: readonly SignalValue[];
  cuts: readonly (SignalValue & { label?: string })[];
}

/** Last signal value and every cut of each strategy layer, at most ten. */
export function signalCentrePoints(layers: readonly SignalLayer[]) {
  const byCode = new Map<string, SignalPoint>();
  const put = (code: string, { value, unit }: SignalValue) =>
    byCode.set(code, { code, value, unit });
  for (const layer of layers) {
    const lastSignal = layer.signals[layer.signals.length - 1];
    if (lastSignal) put(`${layer.strategyId}.last`, lastSignal);
    for (const cut of layer.cuts) put(`${layer.strategyId}.${cut.label}`, cut);
  }
  return [...byCode.values()].slice(0, 10);
}

/**
 * Latest finished ``duration_s`` (perf_counter delta) under the focused span,
 * or anywhere when that span has none yet.
 */
export function stepDuration(
  eventsUpTo: readonly FactoryEvent[] | null | undefined,
  focusSpanId: string | null | undefined,
) {
  let best: TimedEvent | null = null;
  for (const event of eventsUpTo || []) {
    if (!isTimed(event)) continue;
    if (focusSpanId && event.span_id !== focusSpanId && event.parent_id !== focusSpanId)
      continue;
    if (!best || (event.seq || 0) >= (best.seq || 0)) best = event;
  }
  best ??= (eventsUpTo || []).findLast(isTimed) ?? null;
  if (!best) return null;
  return {
    ms: Math.round(Number(best.duration_s) * 1000),
    kind: shortKind(best.kind),
    fieldId: fieldIdOf(best) || null,
    seq: best.seq || 0,
  };
}
