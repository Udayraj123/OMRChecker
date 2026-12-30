/**
 * NDJSON load + span-id uniquify for hand-stitched / overlapping traces.
 */

import type { FactoryEvent } from "../types/index.ts";

export function parseNdjson(text: string | null | undefined): FactoryEvent[] {
  return String(text || "")
    .split(/\r?\n/)
    .filter(Boolean)
    .map((line) => JSON.parse(line) as FactoryEvent);
}

/** Emitted runs assign unique span ids on merge (span-N); rewrite is for hand-stitched files. */
function spansAlreadyUnique(
  rawEvents: readonly FactoryEvent[] | null | undefined,
): boolean {
  const open = new Map<string, boolean>();
  const live = new Set<string>();
  for (const event of rawEvents || []) {
    const id = event.span_id;
    if (id == null) continue;
    if (event.status === "started") {
      if (live.has(id)) return false;
      open.set(id, true);
      live.add(id);
    } else if (event.status === "finished" && open.has(id)) {
      open.delete(id);
    } else if (live.has(id) && event.status !== "finished") {
      return false;
    } else {
      live.add(id);
    }
  }
  return true;
}

export function uniquifySpans(
  rawEvents: readonly FactoryEvent[] | null | undefined,
): FactoryEvent[] {
  const list = rawEvents || [];
  if (spansAlreadyUnique(list)) {
    return list.map((event) => ({
      ...event,
      attrs: { ...(event.attrs || {}) },
    }));
  }
  const open = new Map<string, string | undefined>();
  let n = 0;
  const out = list.map((event) => ({
    ...event,
    attrs: { ...(event.attrs || {}) },
  }));
  for (let i = 0; i < out.length; i += 1) {
    const raw = list[i]!;
    const event = out[i]!;
    const old = raw.span_id;
    if (old == null) continue;
    if (raw.status === "started") {
      const neu = `u-${n++}`;
      open.set(old, neu);
      event.span_id = neu;
    } else if (raw.status === "finished" && open.has(old)) {
      event.span_id = open.get(old);
      open.delete(old);
    } else {
      event.span_id = `u-${n++}`;
    }
  }
  open.clear();
  for (let i = 0; i < out.length; i += 1) {
    const raw = list[i]!;
    const event = out[i]!;
    const old = raw.span_id;
    if (old != null) {
      if (raw.status === "started") open.set(old, event.span_id);
      else if (raw.status === "finished" && open.get(old) === event.span_id)
        open.delete(old);
    }
    const parent = raw.parent_id;
    if (parent != null && open.has(parent)) event.parent_id = open.get(parent);
  }
  return out;
}
