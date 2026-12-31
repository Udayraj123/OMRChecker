/**
 * Span tree index up to a cursor seq (faceplate / drill-down).
 */

import type { FactoryEvent, SpanNode } from "../types/index.ts";

export interface SpanIndex {
  cursor: number;
  bySpan: Map<string, SpanNode>;
  /** Child span ids per parent span id; roots sit under `null`. */
  children: Map<string | null, string[]>;
}

export function buildSpanIndex(
  events: readonly FactoryEvent[] | null | undefined,
  cursorSeq: number,
  cache: SpanIndex | null | undefined,
): SpanIndex {
  if (cache?.cursor === cursorSeq) return cache;
  const bySpan = new Map<string, SpanNode>();
  const children = new Map<string | null, string[]>();
  const seenChild = new Map<string | null, Set<string>>();
  for (const event of events || []) {
    if ((event.seq || 0) > cursorSeq) break;
    const spanId = event.span_id;
    if (!spanId) continue;
    const parent = event.parent_id == null ? null : String(event.parent_id);
    const node: SpanNode = bySpan.get(spanId) || {
      span_id: spanId,
      kind: event.kind,
      parent_id: parent,
      status: event.status || "",
      duration_s: null,
      sheet_id: event.sheet_id || null,
      field_id: event.field_id || event.attrs?.field_id || null,
      destination: event.destination || event.attrs?.destination || null,
      attrs: {},
      child_ids: [],
    };
    node.kind = event.kind;
    node.status = event.status || node.status;
    if (event.duration_s != null) node.duration_s = event.duration_s;
    if (event.sheet_id) node.sheet_id = event.sheet_id;
    if (event.attrs) node.attrs = { ...node.attrs, ...event.attrs };
    if (event.destination || event.attrs?.destination) {
      node.destination = event.destination || event.attrs?.destination || null;
    }
    bySpan.set(spanId, node);
    if (!children.has(parent)) {
      children.set(parent, []);
      seenChild.set(parent, new Set());
    }
    const seen = seenChild.get(parent)!;
    if (!seen.has(spanId)) {
      seen.add(spanId);
      children.get(parent)!.push(spanId);
    }
  }
  for (const [parent, ids] of children.entries()) {
    if (parent != null && bySpan.has(parent)) bySpan.get(parent)!.child_ids = ids;
  }
  return { cursor: cursorSeq, bySpan, children };
}

/** A span kind without its `omr.directory.` / `omr.file.` prefix. */
export function shortKind(kind: string | null | undefined) {
  return String(kind || "").replace(/^omr\.(directory|file)\./, "");
}
