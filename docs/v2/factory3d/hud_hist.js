/**
 * HUD duration histogram helpers (sheet / field sparks).
 * Edges mirror src/core/metrics/registry.py DURATION_BUCKETS / BUCKET_LABELS (+Inf).
 */

export const SHEET_HIST_EDGES = Object.freeze([
  0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0,
]);

export const SHEET_HIST_LABELS = Object.freeze([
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

export function bucketCounts(secondsList, edges) {
  const counts = new Array(edges.length + 1).fill(0);
  for (const seconds of secondsList || []) {
    let idx = edges.findIndex((edge) => seconds <= edge);
    if (idx < 0) idx = edges.length;
    counts[idx] += 1;
  }
  return counts;
}

/** Fill a spark container with bar spans + optional label row. */
export function fillSpark(container, labelsEl, counts, labels) {
  if (!container) return;
  const max = Math.max(1, ...counts);
  const total = counts.reduce((sum, n) => sum + n, 0);
  container.innerHTML = counts
    .map((count, index) => {
      const height =
        total === 0 ? 2 : Math.max(3, Math.round((count / max) * 100));
      return `<span style="height:${height}%" title="${labels[index]}: ${count}"></span>`;
    })
    .join("");
  if (labelsEl) {
    labelsEl.innerHTML = labels
      .map((label) => `<span>${label}</span>`)
      .join("");
  }
}
