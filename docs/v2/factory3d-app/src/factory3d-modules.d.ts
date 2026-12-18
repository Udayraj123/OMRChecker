/**
 * Typed shim for sibling ESM under docs/v2/factory3d/*.js.
 * Runtime stays JS; React/TS consumes through these contracts.
 */

declare module "@factory3d/playground_boot.js" {
  import type { FactoryDemoApi } from "./types/demo-api";
  export function mountFactoryPlayground(): FactoryDemoApi;
}

declare module "@factory3d/plant_bays.js" {
  import type { BayId, SinkStationId, StageBayId } from "./types/bays";
  import type { FactoryEvent } from "./types/events";

  export const STAGE_BAYS: Readonly<Record<string, StageBayId>>;
  export const SINK_STATION_IDS: readonly SinkStationId[];
  export function sampleHasEvaluation(
    events: FactoryEvent[] | null | undefined,
  ): boolean;
  export function bayForKind(
    kind: string,
    plantBays?: Record<string, unknown> | null,
  ): BayId | null;
  export function locatedBay(event: FactoryEvent | null | undefined): string | null;
  export function collectJunctionIds(
    eventList: FactoryEvent[] | null | undefined,
  ): string[];
  export function mainChainIds(
    junctionIds: string[],
    options?: { includeEvaluate?: boolean },
  ): string[];
  export function wallBayIds(options?: { includeEvaluate?: boolean }): string[];
  export function divertAnchorBayId(options?: { includeEvaluate?: boolean }): string;
}

declare module "@factory3d/preprocessor_preview.js" {
  import type { PreviewImageCache } from "./types/cache";
  import type { FactoryEvent } from "./types/events";

  export function createPreviewImageCache(options?: {
    maxEntries?: number;
  }): PreviewImageCache;
  export function latestPreprocessorPreviewsByBay(
    eventsUpTo: FactoryEvent[] | null | undefined,
  ): Map<string, Record<string, unknown>>;
  export function paintPreprocessorPreviewCanvas(...args: unknown[]): void;
}

declare module "@factory3d/bay_activity.js" {
  export const EMPTY_BAY_ACTIVITY_HOST: Record<string, unknown>;
  export function createBayActivityDriver(host: Record<string, unknown>): {
    defaultLowConfidenceBelow: number;
    [key: string]: unknown;
  };
  export function evaluateHudSummary(...args: unknown[]): Record<string, unknown>;
}

declare module "@factory3d/evaluate_scoreboard.js" {
  export function collectEvaluateScoreboard(...args: unknown[]): unknown;
  export function collectEvaluateWorkerPanels(
    eventsUpTo: unknown[],
    options?: { maxWorkers?: number; inFlightOnly?: boolean },
  ): {
    boards: unknown[];
    maxWorkers: number;
    runWorkers: number;
    activeCount: number;
    finishedCount: number;
  };
  export function countVerdicts(rows: { verdict?: string }[]): {
    correct: number;
    incorrect: number;
    unmarked: number;
  };
  export function paintEvaluateScoreboard(...args: unknown[]): void;
  export function renderEvaluateSheetTableHtml(
    board: unknown,
    options?: { maxRows?: number },
  ): string;
}

declare module "@factory3d/pass_wave_gantt.js" {
  import type { FactoryEvent } from "./types/events";
  import type { PassWaveBoard } from "./passWaveGantt";

  export function phaseForEvent(event: FactoryEvent | null | undefined): string | null;
  export function collectPassWaveBars(
    eventsUpTo: FactoryEvent[] | null | undefined,
    options?: { sheetId?: string | null; maxBars?: number },
  ): PassWaveBoard;
  export function renderPassWaveGanttHtml(board: PassWaveBoard): string;
}

declare module "@factory3d/route_encoding.js" {
  export const PACKET_COLORS: Readonly<{
    inFlight: number;
    results: number;
    multiMarked: number;
    errors: number;
  }>;
  export function routeBadgeClass(
    meta:
      { route_reason?: string | null; destination?: string | null } | null | undefined,
  ): string;
  export function packetColorForRoute(
    meta:
      { route_reason?: string | null; destination?: string | null } | null | undefined,
    nodeId: string,
  ): number;
}

declare module "@factory3d/plant_timing.js" {
  export function clamp(v: number, lo: number, hi: number): number;
  export function smoothstep(edge0: number, edge1: number, x: number): number;
  export function durationToIntensity(
    durationS: number,
    minS?: number,
    maxS?: number,
    gamma?: number,
  ): number;
  export function beltSpeedScale(durationS: number): number;
  export function dwellFromDuration(durationS: number): number;
}

declare module "@factory3d/ndjson_spans.js" {
  export function parseNdjson(text: string): unknown[];
  export function spansAlreadyUnique(rawEvents: unknown[]): boolean;
  export function uniquifySpans(rawEvents: unknown[]): unknown[];
}

declare module "@factory3d/span_index.js" {
  export function buildSpanIndex(
    events: unknown[],
    cursorSeq: number,
    cache?: {
      cursor: number;
      bySpan: Map<unknown, unknown>;
      children: Map<unknown, unknown>;
    } | null,
  ): { cursor: number; bySpan: Map<unknown, unknown>; children: Map<unknown, unknown> };
}

declare module "@factory3d/project_l0.js" {
  export function projectL0(
    events: unknown[],
    cursorSeq: number,
    deps: {
      locatedBay: (event: unknown) => string | null;
      bayForKind: (kind: string) => string | null;
      activeKindTracks?: string[];
    },
  ): Record<string, unknown>;
}

declare module "@factory3d/hud_hist.js" {
  export const SHEET_HIST_EDGES: readonly number[];
  export const SHEET_HIST_LABELS: readonly string[];
  export function bucketCounts(
    secondsList: number[],
    edges: readonly number[],
  ): number[];
  export function fillSpark(
    container: HTMLElement | null,
    labelsEl: HTMLElement | null,
    counts: number[],
    labels: readonly string[],
  ): void;
}

declare module "@factory3d/detect_bay_paint.js" {
  export function paintStrategyLayer(
    ctx: CanvasRenderingContext2D,
    layer: unknown,
    plot: unknown,
    options: Record<string, unknown>,
  ): void;
  export function layerSheetConfidence(layer: unknown): number | null;
  export function sheetConfidenceSummary(
    eventsUpTo: unknown[],
    sheetId: string,
  ): Record<string, unknown>;
  export function localThresholdByField(eventsUpTo: unknown[]): Map<string, number>;
  export function binSortedSignals(signals: unknown[], binSize: number): unknown[];
  export function paintBarsInPlot(...args: unknown[]): void;
  export function paintThresholdSword(...args: unknown[]): void;
  export function paintValueAxisLine(...args: unknown[]): void;
  export function paintVerticalGapLine(...args: unknown[]): void;
  export function largestMeanGap(...args: unknown[]): unknown;
  export function valueAxisY(...args: unknown[]): number;
  export function yRangeForBars(
    bars: unknown[],
    extraValues?: unknown[],
  ): { yMin: number; yMax: number };
}

declare module "@factory3d/wall_entry.js" {
  export function runHasEnteredAnswers(
    eventsUpTo: unknown[],
    deps: { locatedBay: (event: unknown) => string | null },
  ): boolean;
}

declare module "@factory3d/field_flipbook.js" {
  export function buildFieldFlipbook(events: unknown[], cursorSeq: number): unknown;
  export function flipbookJumpSeq(entry: unknown): number;
  export function flipbookPageCount(book: unknown): number;
  export function flipbookOnGlobalPage(book: unknown): boolean;
  export function flipbookHintText(book: unknown): string;
  export function paintFieldFlipbookPage(...args: unknown[]): boolean;
  export function paintGlobalFlipbookPage(...args: unknown[]): boolean;
}

declare module "@factory3d/plant_meshes.js" {
  export function meshMaterial(color: unknown, extra?: unknown): unknown;
  export function boxMesh(...args: unknown[]): unknown;
  export function labelSprite(text: string, color?: string): unknown;
  export function badgeSprite(text: string, color?: string): unknown;
  export function shortStationLabel(id: string): string;
  export function roleForId(id: string): string;
  export function sizeForRole(role: string, layout?: unknown): unknown;
  export function colorForId(id: string, layout?: unknown): number;
  export function edgeSegmentMesh(...args: unknown[]): unknown;
}

declare module "@factory3d/field_flights.js" {
  export function streamKey(token: unknown): string;
  export function createFieldStringLabelSprite(...args: unknown[]): unknown;
  export function pruneFieldFlightsPastCursor(...args: unknown[]): void;
  export function tickFieldStringFlights(...args: unknown[]): void;
  export function flightUserData(...args: unknown[]): unknown;
}

declare module "@factory3d/camera_room.js" {
  export function easeInOutCubic(t: number): number;
  export function roomPoseForStation(opts: unknown): unknown;
  export function roomPoseForEntity(meshPos: unknown): unknown;
  export function tickCameraTween(...args: unknown[]): boolean;
  export function setRoomFaceplateClass(on: boolean): void;
}

declare module "@factory3d/event_log_dom.js" {
  export function formatWallClock(iso: string | null | undefined): string;
  export function maxWallTs(eventsUpTo: unknown[]): string | null;
  export function formatStepMs(step: unknown): string;
  export function shortKind(kind: unknown): string;
  export function computeEventLogWindow(...args: unknown[]): unknown;
  export function eventLogMetaText(cursorSeq: number, window: unknown): string;
  export function eventLogRowInnerHtml(event: unknown): string;
  export function eventLogRowClassName(...args: unknown[]): string;
  export function eventLogRowTitle(event: unknown): string;
  export function eventLogAnimDotTitle(...args: unknown[]): string;
}

declare module "@factory3d/belt_layout.js" {
  export function areaPadSpecs(...args: unknown[]): unknown[];
  export function divertPathSpecs(...args: unknown[]): unknown[];
  export function divertHubBlockSpec(...args: unknown[]): unknown;
  export function beltDeckSpec(...args: unknown[]): unknown;
  export function kindTrackPlacementSpecs(...args: unknown[]): unknown[];
  export function beltStationPlan(...args: unknown[]): unknown;
  export function stationsToClearOnRebuild(...args: unknown[]): string[];
}

declare module "@factory3d/faceplate_html.js" {
  export function faceplateHintText(...args: unknown[]): string;
  export function faceplatePlantStatsHtml(...args: unknown[]): string[];
  export function faceplateEvalTabsHtml(...args: unknown[]): string;
  export function faceplateEvalScoreHtml(...args: unknown[]): string[];
  export function faceplateBaySheetsHtml(...args: unknown[]): string[];
  export function faceplatePassWaveHtml(...args: unknown[]): string;
  export function faceplateRouteMetaHtml(...args: unknown[]): string[];
  export function faceplateConfidenceHtml(...args: unknown[]): string;
  export function faceplatePointsHtml(...args: unknown[]): string;
  export function faceplateSlowFieldsHtml(...args: unknown[]): string;
  export function faceplateSpanButtonHtml(...args: unknown[]): string;
  export function faceplateSpanListHtml(...args: unknown[]): string;
}

declare module "@factory3d/plant_pick.js" {
  export function pickDblclickHit(...args: unknown[]): unknown;
}

declare module "@factory3d/plant_hover.js" {
  export function clearHoverVisual(...args: unknown[]): void;
  export function applyHoverVisual(...args: unknown[]): void;
  export function pointerFromClient(...args: unknown[]): unknown;
  export function clickableRaycastObjects(...args: unknown[]): unknown[];
}

declare module "@factory3d/fe_latch.js" {
  export const LATCH_OPTION_HELP: Readonly<Record<string, string>>;
  export function firstDetectEntrySeqs(eventsUpTo: unknown[]): Record<string, number>;
  export function detectRendezvousReleaseSeq(
    firstDetect: Record<string, number>,
  ): number | null;
  export function reduceFinishedSeqs(eventsUpTo: unknown[]): Record<string, number>;
  export function activeDetectingTracks(
    eventsUpTo: unknown[],
    sheetId: string,
  ): string[];
  export function expandSheetPlacements(
    locations: Record<string, string>,
    eventsUpTo: unknown[],
    options?: { mode?: string },
  ): Array<{
    meshId: string;
    sheetId: string;
    nodeId: string;
    isCopy?: boolean;
  }>;
  export function applyPresentationLatch(
    locations: Record<string, string>,
    eventsUpTo: unknown[],
    options?: {
      mode?: string;
      rendezvousAtDetect?: boolean;
      cursorSeq?: number;
    },
  ): Record<string, string>;
  export function occupancyFromPlacements(...args: unknown[]): unknown;
  export function filterEdgeStreamsForLatch(...args: unknown[]): unknown;
}

declare module "@factory3d/playback_seek.js" {
  export function playTickIntervalMs(...args: unknown[]): number;
  export function clampPlaySpeed(...args: unknown[]): number;
  export function stepCursor(...args: unknown[]): number;
  export function playStartCursor(...args: unknown[]): number;
  export function animIdleLabel(...args: unknown[]): string;
  export function animIdleTitle(...args: unknown[]): string;
  export function advanceEntityPathTarget(...args: unknown[]): boolean;
  export function tickEntityLerp(...args: unknown[]): boolean;
  export function tickDurationRainChips(...args: unknown[]): void;
  export function entitiesStillMoving(...args: unknown[]): boolean;
}

declare module "@factory3d/catalog_load.js" {
  export function catalogJsonUrls(): string[];
  export function bayActivityHostUrls(...args: unknown[]): string[];
  export function sampleNdjsonUrls(...args: unknown[]): string[];
  export function catalogOptionsHtml(...args: unknown[]): string;
  export function initialSampleId(...args: unknown[]): string | null;
  export function findCatalogSample(...args: unknown[]): unknown;
  export function fetchFirstOk(...args: unknown[]): Promise<unknown>;
  export function fetchJsonIfOk(...args: unknown[]): Promise<unknown>;
  export function fetchTextIfOk(...args: unknown[]): Promise<unknown>;
  export function catalogMissingMessage(): string;
  export function sampleLoadFailedMessage(...args: unknown[]): string;
  export function sourceStatusSummary(...args: unknown[]): string;
}

declare module "@factory3d/ui_chrome.js" {
  export function keyboardTargetIsEditable(...args: unknown[]): boolean;
  export function clampFaceplateWidthPx(...args: unknown[]): number;
  export function clampEventLogHeightPx(...args: unknown[]): number;
  export function faceplateBesideRightCss(...args: unknown[]): string;
  export function resolvePlantKeyAction(...args: unknown[]): string | null;
}

declare module "@factory3d/l0_packets.js" {
  export function packetLaneSlots(...args: unknown[]): number;
  export function packetLaneOffset(...args: unknown[]): number;
  export function packetEmissiveFromConfidence(...args: unknown[]): unknown;
  export function packetCopyStyle(...args: unknown[]): unknown;
  export function bayWallPanelPose(...args: unknown[]): unknown;
  export function packetSpawnPoint(...args: unknown[]): unknown;
}

declare module "@factory3d/help_overlay.js" {
  export function isHelpOpen(...args: unknown[]): boolean;
  export function openHelp(...args: unknown[]): void;
  export function closeHelp(...args: unknown[]): void;
  export function toggleHelp(...args: unknown[]): void;
  export function wireHelpOverlay(...args: unknown[]): {
    open: () => void;
    close: () => void;
    toggle: () => void;
    isOpen: () => boolean;
  };
}

declare module "@factory3d/sync_l0_meshes.js" {
  export function syncL0Meshes(...args: unknown[]): void;
}

declare module "@factory3d/bay_panel_paint.js" {
  export function panelSwordAnimating(...args: unknown[]): boolean;
  export function panelComboAnimating(...args: unknown[]): boolean;
  export function bayPanelNeedsAnimFlush(...args: unknown[]): boolean;
  export function paintBayActivityPanel(...args: unknown[]): void;
}

declare module "@factory3d/faceplate_render.js" {
  export function faceplateLightSignature(...args: unknown[]): string;
  export function sheetFocusIdFromCrumb(...args: unknown[]): string | null;
  export function resolveEvalFocusSheetId(...args: unknown[]): string | null;
  export function cycleEvalFocusSheetId(...args: unknown[]): string | null;
  export function buildFaceplateHeaderBits(...args: unknown[]): string[];
  export function faceplateChildrenHtml(...args: unknown[]): string;
  export function wireFaceplateChildrenClicks(...args: unknown[]): void;
  export function captureFaceplateScroll(...args: unknown[]): unknown;
  export function restoreFaceplateScroll(...args: unknown[]): void;
  export function scrollEvalSheetTableByRows(...args: unknown[]): number | null;
}

declare module "@factory3d/plant_animate.js" {
  export function beltAnimRate(...args: unknown[]): number;
  export function beltDeckBounds(...args: unknown[]): unknown;
  export function flushBayPanelsNeedingAnim(...args: unknown[]): number;
  export function anyIngressScanActive(...args: unknown[]): boolean;
  export function tickRootPlantOverlays(...args: unknown[]): boolean;
}
