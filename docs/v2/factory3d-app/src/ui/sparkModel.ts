/**
 * Bar-spark data for the duration histograms (HUD and faceplate).
 * Sheet edges mirror src/core/metrics/registry.py DURATION_BUCKETS (+Inf).
 */

const SHEET_HIST_EDGES = Object.freeze([0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0]);

const SHEET_HIST_LABELS = Object.freeze([
  "0.05",
  "0.1",
  "0.25",
  "0.5",
  "1",
  "2.5",
  "5",
  "10",
  "+∞",
]);

export interface SparkModel {
  bars: { height: number; title: string }[];
  labels: readonly string[];
}

function bucketCounts(
  secondsList: readonly number[] | null | undefined,
  edges: readonly number[],
): number[] {
  const counts = new Array<number>(edges.length + 1).fill(0);
  for (const seconds of secondsList || []) {
    let idx = edges.findIndex((edge) => seconds <= edge);
    if (idx < 0) idx = edges.length;
    counts[idx]! += 1;
  }
  return counts;
}

/** Bar heights in percent; an empty histogram shows 2% stubs. */
export function sparkModel(
  counts: readonly number[],
  labels: readonly string[],
  minHeight: number,
): SparkModel {
  const max = Math.max(1, ...counts);
  const total = counts.reduce((sum, count) => sum + count, 0);
  return {
    labels,
    bars: counts.map((count, index) => ({
      height: total === 0 ? 2 : Math.max(minHeight, Math.round((count / max) * 100)),
      title: `${labels[index]}: ${count}`,
    })),
  };
}

export function sheetSparkModel(
  durations: readonly number[] | null | undefined,
): SparkModel {
  return sparkModel(bucketCounts(durations, SHEET_HIST_EDGES), SHEET_HIST_LABELS, 3);
}

export function formatDurationEdge(seconds: number) {
  if (!(seconds > 0)) return "0";
  if (seconds < 0.001) return `${Math.round(seconds * 1e6)}µs`;
  if (seconds < 1) {
    const ms = seconds * 1e3;
    return ms < 10 ? `${ms.toFixed(1)}ms` : `${Math.round(ms)}ms`;
  }
  return seconds < 10 ? `${seconds.toFixed(2)}s` : `${Math.round(seconds)}s`;
}
