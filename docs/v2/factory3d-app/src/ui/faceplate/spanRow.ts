/** One drill-down row of the faceplate span list. */
import { shortKind } from "../../domain/spanIndex.ts";
import type { SpanNode } from "../../types/index.ts";

export interface SpanRow {
  spanId: string;
  hasKids: boolean;
  kind: string;
  meta: string;
}

function preprocessNote(node: SpanNode) {
  if (node.attrs?.markers_ok != null) {
    return node.attrs.markers_ok ? " · markers ok" : " · markers fail";
  }
  if (node.attrs?.crop_ok != null) {
    return node.attrs.crop_ok ? " · crop ok" : " · crop skip";
  }
  return "";
}

export function spanRow(node: SpanNode): SpanRow {
  const kids = (node.child_ids || []).length;
  const { attrs } = node;
  const notes = [
    node.duration_s == null ? "" : ` · ${Number(node.duration_s).toFixed(4)}s`,
    node.sheet_id ? ` · ${node.sheet_id}` : "",
    node.field_id ? ` · ${node.field_id}` : "",
    attrs?.phase ? ` · ${attrs.phase}` : "",
    attrs?.value != null ? ` · =${attrs.value}` : "",
    attrs?.mean_avg != null ? ` · μ ${attrs.mean_avg}` : "",
    attrs?.confidence != null ? ` · c ${Number(attrs.confidence).toFixed(2)}` : "",
    preprocessNote(node),
    kids ? ` · ${kids} children` : "",
  ];
  return {
    spanId: node.span_id,
    hasKids: kids > 0,
    kind: shortKind(node.kind),
    meta: `${node.status}${notes.join("")}`,
  };
}
