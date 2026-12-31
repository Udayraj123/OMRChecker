/**
 * Faceplate controller: decides when the body is rebuilt and drops any passing
 * notice when it does.
 */
import {
  buildFaceplateBody,
  faceplateHintText,
  faceplateLightSignature,
  sheetFocusIdFromCrumb,
  type FaceplateSources,
} from "../../ui/faceplate/faceplateModel.ts";
import {
  cycleEvalFocusSheetId,
  workerPanelsAt,
} from "../../ui/faceplate/evaluateModel.ts";
import { eventsUpTo, workerCount } from "../../domain/traceSlice.ts";
import { sheetSparkModel } from "../../ui/sparkModel.ts";
import { evalFocus as storedEvalFocus } from "../state/evalFocus.ts";
import { publish, type PlantViewState } from "../../store/plantStore.ts";
import type { FactoryEvent, ProjectedL0State, SpanNode } from "../../types/index.ts";

/** Plant state the faceplate reads on each render. */
export interface FaceplateView {
  events: readonly FactoryEvent[];
  cursor: number;
  maxSeq: number;
  selectedBayId: string | null;
  atRoot: boolean;
  focus: { id?: string | null; label: string; kind: string };
  focusParent: string | null;
  plantIncludesEvaluate: boolean;
  activeKindTracks: readonly string[];
  bubblesRoomSelected: boolean;
  inFlipbookRoom: boolean;
}

export interface FaceplatePanelDeps {
  view: () => FaceplateView;
  projectL0: (
    cursor: number,
  ) => Pick<ProjectedL0State, "sheetWorkers" | "maxParallelWorkers">;
  sources: FaceplateSources;
  flipbookHintText: () => string | null;
  updatePlantChrome: (state: ProjectedL0State, eventsUpTo: FactoryEvent[]) => void;
  fileSpanForSheet: (sheetId: string, cursor: number) => SpanNode | null | undefined;
  drillInto: (node: SpanNode) => void;
  rerender: () => void;
  publishView?: (patch: Partial<PlantViewState>) => void;
  evalFocus?: typeof storedEvalFocus;
}

export function createFaceplatePanel({
  view,
  projectL0,
  sources,
  flipbookHintText,
  updatePlantChrome,
  fileSpanForSheet,
  drillInto,
  rerender,
  publishView = publish,
  evalFocus = storedEvalFocus,
}: FaceplatePanelDeps) {
  let lastSignature = "";
  let shownNodes: readonly SpanNode[] = [];
  let hasEvalTable = false;
  let requestId = 0;

  const eventsAtCursor = ({ events, cursor }: FaceplateView) =>
    eventsUpTo(events, cursor);

  function focusEvalSheet(sheetId: string) {
    evalFocus.set(sheetId);
    rerender();
  }

  function render(
    nodes: readonly SpanNode[],
    state: ProjectedL0State,
    { light = false }: { light?: boolean } = {},
  ) {
    const current = view();
    const { cursor, maxSeq, selectedBayId } = current;
    publishView({
      sheetSpark: sheetSparkModel(state.sheetDurations),
      clockText: `seq ${cursor} / ${maxSeq} · ${nodes.length} at this level · intensity ${state.intensity.toFixed(2)}`,
    });
    const eventsUpTo = eventsAtCursor(current);
    updatePlantChrome(state, eventsUpTo);
    const signature = faceplateLightSignature({
      focusParent: current.focusParent,
      selectedBayId,
      nodes,
      intensity: state.intensity,
      cursor,
    });
    if (light && signature === lastSignature) return;
    lastSignature = signature;
    const built = buildFaceplateBody(
      {
        state,
        eventsUpTo,
        nodes,
        cursor,
        selectedBayId,
        plantIncludesEvaluate: current.plantIncludesEvaluate,
        activeKindTracks: current.activeKindTracks,
        bubblesRoomSelected: current.bubblesRoomSelected,
        sheetFocus: sheetFocusIdFromCrumb(current.focus, eventsUpTo),
        evalFocusSheetId: evalFocus.get(),
      },
      sources,
    );
    evalFocus.set(built.evalFocusSheetId);
    shownNodes = nodes;
    hasEvalTable = Boolean(built.body.evaluate?.table);
    publishView({
      faceTitle: current.focus.label,
      faceHint: current.inFlipbookRoom
        ? `${flipbookHintText()} · Up leaves the room.`
        : faceplateHintText({ selectedBayId, atRoot: current.atRoot }),
      faceBody: built.body,
      faceNotice: null,
    });
  }

  return {
    render,
    /** Force the next light render to rebuild. */
    invalidate() {
      lastSignature = "";
    },
    resetEvalFocus() {
      evalFocus.set(null);
      // A table still on screen keeps its own scroll position.
      if (!hasEvalTable) publishView({ evalScrollReset: (requestId += 1) });
    },
    scrollEvalTable(deltaRows: number) {
      if (!hasEvalTable) return false;
      publishView({ evalScroll: { rows: deltaRows, id: (requestId += 1) } });
      return true;
    },
    cycleEvalFocus(delta: number) {
      const current = view();
      if (current.selectedBayId !== "evaluate") return false;
      const l0 = projectL0(current.cursor);
      const panels = workerPanelsAt(eventsAtCursor(current), workerCount(l0, 4));
      const next = cycleEvalFocusSheetId(
        evalFocus.get(),
        panels.boards.map((board) => board.sheetId),
        delta,
      );
      if (next == null) return false;
      focusEvalSheet(next);
      return true;
    },
    focusEvalSheet,
    openSheet(sheetId: string) {
      const node = fileSpanForSheet(sheetId, view().cursor);
      if (node) drillInto(node);
    },
    drillIntoSpan(spanId: string) {
      const node = shownNodes.find((n) => n.span_id === spanId);
      if (node) drillInto(node);
    },
  };
}

export type FaceplatePanel = ReturnType<typeof createFaceplatePanel>;
