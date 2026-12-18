/**
 * Span tree index up to a cursor seq (faceplate / drill-down).
 */

/**
 * @param {object[]} events
 * @param {number} cursorSeq
 * @param {{ cursor: number, bySpan: Map<any, any>, children: Map<any, any> } | null | undefined} cache
 */
export function buildSpanIndex(events, cursorSeq, cache) {
  if (cache && cache.cursor === cursorSeq) return cache;
  const bySpan = new Map();
  const children = new Map();
  const seenChild = new Map();
  for (const event of events || []) {
    if ((event.seq || 0) > cursorSeq) break;
    const spanId = event.span_id;
    if (!spanId) continue;
    const parent = event.parent_id == null ? null : String(event.parent_id);
    const node = bySpan.get(spanId) || {
      span_id: spanId,
      kind: event.kind,
      parent_id: parent,
      status: event.status || "",
      duration_s: null,
      sheet_id: event.sheet_id || null,
      field_id: event.field_id || (event.attrs && event.attrs.field_id) || null,
      destination:
        event.destination || (event.attrs && event.attrs.destination) || null,
      attrs: {},
      child_ids: [],
    };
    node.kind = event.kind;
    node.status = event.status || node.status;
    if (event.duration_s != null) node.duration_s = event.duration_s;
    if (event.sheet_id) node.sheet_id = event.sheet_id;
    if (event.attrs) node.attrs = { ...node.attrs, ...event.attrs };
    if (event.destination || (event.attrs && event.attrs.destination)) {
      node.destination = event.destination || event.attrs.destination;
    }
    bySpan.set(spanId, node);
    if (!children.has(parent)) {
      children.set(parent, []);
      seenChild.set(parent, new Set());
    }
    const seen = seenChild.get(parent);
    if (!seen.has(spanId)) {
      seen.add(spanId);
      children.get(parent).push(spanId);
    }
  }
  for (const [parent, ids] of children.entries()) {
    if (parent != null && bySpan.has(parent))
      bySpan.get(parent).child_ids = ids;
  }
  return { cursor: cursorSeq, bySpan, children };
}
