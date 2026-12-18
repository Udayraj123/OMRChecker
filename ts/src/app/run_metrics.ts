// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Run progress metrics for the browser folder run, rendered as Prometheus text. Python:
// src/core/metrics/registry.py. Metric names, labels, bucket bounds and the text layout are shared
// with it; the golden text in run_metrics.test.ts and the Python test must match.

export const DESTINATIONS = ["Results", "MultiMarked", "Errors"] as const;
export const METRICS_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8";

// Upper bounds in seconds, with literal labels so both languages print the same text.
const DURATION_BUCKETS = [0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10];
const BUCKET_LABELS = ["0.05", "0.1", "0.25", "0.5", "1", "2.5", "5", "10"];

export interface RunSnapshot {
  sheets_planned: number;
  sheets_processed: Record<string, number>;
  in_flight: number;
  duration_seconds: { sum: number; count: number };
}

export class RunMetrics {
  private sheetsPlanned = 0;
  private runActive = false;
  private inFlight = 0;
  private processed: Record<string, number> = zeroCounts();
  // Per-bucket counts, not cumulative; the last slot is +Inf.
  private bucketCounts: number[] = new Array<number>(DURATION_BUCKETS.length + 1).fill(
    0,
  );
  private durationSum = 0;
  private durationCount = 0;
  private readonly listeners = new Set<() => void>();

  resetRun(sheetCount: number): void {
    this.sheetsPlanned = sheetCount;
    this.runActive = true;
    this.inFlight = 0;
    this.processed = zeroCounts();
    this.bucketCounts = new Array<number>(DURATION_BUCKETS.length + 1).fill(0);
    this.durationSum = 0;
    this.durationCount = 0;
    this.notify();
  }

  closeRun(): void {
    this.runActive = false;
    this.notify();
  }

  updateSheetStarted(): void {
    this.inFlight += 1;
    this.notify();
  }

  updateSheetFinished(destination: string, seconds: number): void {
    this.inFlight = Math.max(this.inFlight - 1, 0);
    this.processed[destination] = (this.processed[destination] ?? 0) + 1;
    const index = bucketIndex(seconds);
    this.bucketCounts[index] = (this.bucketCounts[index] ?? 0) + 1;
    this.durationSum += seconds;
    this.durationCount += 1;
    this.notify();
  }

  // Called after every change; returns the unsubscribe function.
  subscribe(listener: () => void): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  getSnapshot(): RunSnapshot {
    return {
      sheets_planned: this.sheetsPlanned,
      sheets_processed: { ...this.processed },
      in_flight: this.inFlight,
      duration_seconds: {
        sum: Math.round(this.durationSum * 1e6) / 1e6,
        count: this.durationCount,
      },
    };
  }

  renderPrometheus(): string {
    const lines = [
      ...gauge(
        "omr_run_sheets_planned",
        "Sheets planned for the current run.",
        String(this.sheetsPlanned),
      ),
      ...gauge(
        "omr_run_active",
        "1 while a directory run is in progress.",
        this.runActive ? "1" : "0",
      ),
      ...gauge(
        "omr_sheets_in_flight",
        "Sheets being processed now.",
        String(this.inFlight),
      ),
      "# HELP omr_sheets_processed_total Sheets finished, by destination.",
      "# TYPE omr_sheets_processed_total counter",
      ...DESTINATIONS.map(
        (destination) =>
          `omr_sheets_processed_total{destination="${destination}"} ${this.processed[destination] ?? 0}`,
      ),
      "# HELP omr_sheet_duration_seconds Wall time to process one sheet.",
      "# TYPE omr_sheet_duration_seconds histogram",
      ...this.histogramLines(),
    ];
    return `${lines.join("\n")}\n`;
  }

  private histogramLines(): string[] {
    const lines: string[] = [];
    let cumulative = 0;
    BUCKET_LABELS.forEach((label, index) => {
      cumulative += this.bucketCounts[index] ?? 0;
      lines.push(`omr_sheet_duration_seconds_bucket{le="${label}"} ${cumulative}`);
    });
    cumulative += this.bucketCounts[DURATION_BUCKETS.length] ?? 0;
    lines.push(`omr_sheet_duration_seconds_bucket{le="+Inf"} ${cumulative}`);
    lines.push(`omr_sheet_duration_seconds_sum ${this.durationSum.toFixed(6)}`);
    lines.push(`omr_sheet_duration_seconds_count ${this.durationCount}`);
    return lines;
  }

  private notify(): void {
    for (const listener of this.listeners) {
      listener();
    }
  }
}

function zeroCounts(): Record<string, number> {
  return Object.fromEntries(DESTINATIONS.map((destination) => [destination, 0]));
}

// First bucket whose upper bound is at least the duration (Python: bisect_left).
function bucketIndex(seconds: number): number {
  const index = DURATION_BUCKETS.findIndex((bound) => seconds <= bound);
  return index === -1 ? DURATION_BUCKETS.length : index;
}

function gauge(name: string, helpText: string, value: string): string[] {
  return [`# HELP ${name} ${helpText}`, `# TYPE ${name} gauge`, `${name} ${value}`];
}
