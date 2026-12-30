/** Lookups over the loaded trace; owns the span index cache. */
import type { Session } from "../state/session.ts";
import {
  bayForKind as bayForKindFromRules,
  locatedBay,
  type PlantBayRules,
} from "../../domain/plantBays.ts";
import { buildSpanIndex, type SpanIndex } from "../../domain/spanIndex.ts";
import { projectL0 as projectL0FromEvents } from "../../domain/projectL0.ts";

const emptyIndex = (): SpanIndex => ({
  cursor: -1,
  bySpan: new Map(),
  children: new Map(),
});

export function createTraceQueries({
  session,
  hostBayRules,
  activeKindTracks,
}: {
  session: Pick<Session, "events" | "cursor">;
  hostBayRules: () => Partial<PlantBayRules> | null | undefined;
  activeKindTracks: () => readonly string[];
}) {
  let indexCache = emptyIndex();

  const bayForKind = (kind: string) => bayForKindFromRules(kind, hostBayRules());

  function buildIndex(cursorSeq: number) {
    indexCache = buildSpanIndex(session.events, cursorSeq, indexCache);
    return indexCache;
  }

  function projectL0(cursorSeq: number) {
    return projectL0FromEvents(session.events, cursorSeq, {
      locatedBay,
      bayForKind,
      activeKindTracks: activeKindTracks(),
    });
  }

  function fileSpanForSheet(sheetId: string | undefined, cursorSeq: number) {
    for (const node of buildIndex(cursorSeq).bySpan.values()) {
      if (node.kind === "omr.file.process" && node.sheet_id === sheetId) return node;
    }
    return null;
  }

  function firstSpanOfKind(
    kindPrefix: string,
    cursorSeq: number,
    parentId: string | null = null,
  ) {
    const { bySpan, children } = buildIndex(cursorSeq);
    for (const id of children.get(parentId) || []) {
      const node = bySpan.get(id);
      if (node && String(node.kind).startsWith(kindPrefix)) return node;
    }
    return null;
  }

  /** Direct child first, then a breadth-first search below `startParent`. */
  function findKindUnder(
    kindPrefix: string,
    cursorSeq: number,
    startParent: string | null,
  ) {
    const direct = firstSpanOfKind(kindPrefix, cursorSeq, startParent);
    if (direct) return direct;
    const { bySpan, children } = buildIndex(cursorSeq);
    const queue = [...(children.get(startParent) || [])];
    const visited = new Set<string>();
    while (queue.length) {
      const id = queue.shift();
      if (!id || visited.has(id)) continue;
      visited.add(id);
      const node = bySpan.get(id);
      if (!node) continue;
      if (String(node.kind).startsWith(kindPrefix)) return node;
      for (const child of node.child_ids || []) {
        if (!visited.has(child)) queue.push(child);
      }
    }
    return null;
  }

  function spanStartSeq(spanId: string) {
    const first = session.events.find((event) => event.span_id === spanId);
    return first ? first.seq || 0 : session.cursor;
  }

  return {
    bayForKind,
    buildIndex,
    projectL0,
    fileSpanForSheet,
    firstSpanOfKind,
    findKindUnder,
    spanStartSeq,
    resetIndex() {
      indexCache = emptyIndex();
    },
  };
}

export type TraceQueries = ReturnType<typeof createTraceQueries>;
