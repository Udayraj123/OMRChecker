/** The part of the trace and the run settings that a cursor position shows. */

export function eventsUpTo<E extends { seq?: number | null }>(
  events: readonly E[],
  cursor: number,
): E[] {
  return events.filter((event) => (event.seq || 0) <= cursor);
}

/** Sheets worked in parallel, as far as the run says. */
export function workerCount(
  state: {
    sheetWorkers?: number | string | null | undefined;
    maxParallelWorkers?: number | string | null | undefined;
  },
  fallback: number,
): number {
  return (
    Number(state.sheetWorkers || 0) || Number(state.maxParallelWorkers || 0) || fallback
  );
}
