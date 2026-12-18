/**
 * Factory3d playground runtime (extracted from factory3d-playground.html).
 * Call mountFactoryPlayground() after the expected DOM ids exist under document.
 * Returns a demo API; caller decides when to loadCatalog().
 */
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import {
  SINK_STATION_IDS,
  STAGE_BAYS,
  bayForKind as bayForKindFromRules,
  collectJunctionIds,
  isCollectorBay,
  isFieldsBay,
  locatedBay as locatedBayFromAttrs,
  normalizeFieldsBay,
  sampleHasEvaluation,
  wallBayIds,
} from "./plant_bays.js";
import { PLANT_LAYOUT, disposeSprite } from "./plant_theme.js";
import {
  EMPTY_BAY_ACTIVITY_HOST,
  createBayActivityDriver,
  evaluateHudSummary as summarizeEvaluateHud,
} from "./bay_activity.js";
import {
  createPreviewImageCache,
  latestPreprocessorPreviewsByBay,
  paintPreprocessorPreviewCanvas,
} from "./preprocessor_preview.js";
import { collectEvaluateWorkerPanels } from "./evaluate_scoreboard.js";
import {
  collectFieldStringStreams,
  collectPresentKindTracks,
} from "./kind_tracks.js";
import {
  LATCH_OPTION_HELP,
  applyPresentationLatch,
  expandSheetPlacements,
  filterEdgeStreamsForLatch,
  occupancyFromPlacements,
} from "./fe_latch.js";
import { tickBeltZebra } from "./belt_zebra.js";
import {
  INGRESS_SCAN_MS,
  applyIngressScanHold,
  ingressBeamTravel,
} from "./ingress_scan.js";

import { packetColorForRoute } from "./route_encoding.js";
import { clamp, durationToIntensity } from "./plant_timing.js";
import { parseNdjson, uniquifySpans } from "./ndjson_spans.js";
import { buildSpanIndex } from "./span_index.js";
import { projectL0 as projectL0FromEvents } from "./project_l0.js";
import {
  SHEET_HIST_EDGES,
  SHEET_HIST_LABELS,
  bucketCounts,
  fillSpark,
} from "./hud_hist.js";
import { sheetConfidenceSummary } from "./detect_bay_paint.js";
import { runHasEnteredAnswers as sheetEnteredCollector } from "./wall_entry.js";
import {
  buildFieldFlipbook as buildFieldFlipbookModel,
  flipbookHintText as flipbookHintTextFor,
  flipbookJumpSeq,
  flipbookOnGlobalPage as flipbookOnGlobalPageFor,
  flipbookPageCount as flipbookPageCountFor,
  paintFieldFlipbookPage as paintFieldFlipbookPageMod,
} from "./field_flipbook.js";
import {
  badgeSprite as makeBadgeSprite,
  boxMesh,
  colorForId as colorForStationId,
  edgeSegmentMesh,
  labelSprite as makeLabelSprite,
  meshMaterial,
  roleForId as roleForStationId,
  shortStationLabel as shortStationLabelFor,
  sizeForRole as sizeForStationRole,
} from "./plant_meshes.js";
import {
  createFieldStringLabelSprite,
  flightUserData,
  pruneFieldFlightsPastCursor,
  streamKey as fieldStreamKey,
  tickFieldStringFlights as tickFieldFlightsMod,
} from "./field_flights.js";
import {
  roomPoseForEntity as roomPoseForEntityMod,
  roomPoseForStation as roomPoseForStationMod,
  setRoomFaceplateClass,
  tickCameraTween as tickCameraTweenMod,
} from "./camera_room.js";
import {
  computeEventLogWindow,
  eventLogAnimDotTitle,
  eventLogMetaText,
  eventLogRowClassName,
  eventLogRowInnerHtml,
  eventLogRowTitle,
  formatStepMs as formatStepMsMod,
  formatWallClock as formatWallClockMod,
  maxWallTs as maxWallTsMod,
  shortKind as shortKindMod,
} from "./event_log_dom.js";
import {
  areaPadSpecs,
  beltDeckSpec,
  beltStationPlan,
  divertHubBlockSpec,
  divertPathSpecs,
  stationsToClearOnRebuild,
} from "./belt_layout.js";
import { faceplateHintText } from "./faceplate_html.js";
import { pickDblclickHit as pickDblclickHitMod } from "./plant_pick.js";
import {
  animIdleLabel,
  animIdleTitle,
  clampPlaySpeed,
  entitiesStillMoving,
  playStartCursor,
  playTickIntervalMs,
  stepCursor,
  tickDurationRainChips,
  tickEntityLerp,
} from "./playback_seek.js";
import {
  applyHoverVisual as applyHoverVisualMod,
  clearHoverVisual as clearHoverVisualMod,
  clickableRaycastObjects as clickableRaycastObjectsMod,
  pointerFromClient,
} from "./plant_hover.js";
import {
  bayActivityHostUrls,
  catalogJsonUrls,
  catalogMissingMessage,
  catalogOptionsHtml,
  fetchFirstOk,
  fetchJsonIfOk,
  fetchTextIfOk,
  findCatalogSample,
  initialSampleId,
  sampleLoadFailedMessage,
  sampleNdjsonUrls,
  sourceStatusSummary,
} from "./catalog_load.js";
import {
  clampEventLogHeightPx,
  clampFaceplateWidthPx,
  faceplateBesideRightCss,
  keyboardTargetIsEditable as keyboardTargetIsEditableMod,
  resolvePlantKeyAction,
} from "./ui_chrome.js";
import { bayWallPanelPose } from "./l0_packets.js";
import { isHelpOpen, wireHelpOverlay } from "./help_overlay.js";
import { syncL0Meshes as syncL0MeshesMod } from "./sync_l0_meshes.js";
import {
  paintBayActivityPanel as paintBayActivityPanelMod,
  panelComboAnimating as panelComboAnimatingMod,
  panelSwordAnimating as panelSwordAnimatingMod,
} from "./bay_panel_paint.js";
import {
  buildFaceplateHeaderBits,
  captureFaceplateScroll,
  cycleEvalFocusSheetId,
  faceplateChildrenHtml,
  faceplateLightSignature,
  restoreFaceplateScroll,
  scrollEvalSheetTableByRows,
  sheetFocusIdFromCrumb,
  wireFaceplateChildrenClicks,
} from "./faceplate_render.js";
import {
  beltAnimRate,
  beltDeckBounds,
  tickRootPlantOverlays,
} from "./plant_animate.js";

export function mountFactoryPlayground() {
  // Flex-like plant layout: one config drives spacing for any pp.* template variant.
  // Main row = ingress → junctions → detect → collector → [evaluate?] → chutes.
  // Kind tracks (bubbles/OCR/barcode) fan out between detect and collector.
  // Evaluate is omitted when the sample has no omr.file.evaluation.* events.
  const PACKET_Y = PLANT_LAYOUT.packetY;
  const LAYOUT = PLANT_LAYOUT;
  const plantStations = {};
  const divertHubOrigin = new THREE.Vector3(0, 0.08, 0);
  let activeKindTracks = [];
  const kindTrackEdgeMeshes = [];
  const fieldStringSprites = [];
  /** @type {Set<string>} */
  const spawnedFieldStringKeys = new Set();
  let beltDeck = null;
  let beltRails = [];
  const beltMarks = [];

  const viewport = document.getElementById("viewport");
  const sourceStatusEl = document.getElementById("source");
  const sampleSelectEl = document.getElementById("sample");
  const seqClockEl = document.getElementById("clock");
  const seekSlider = document.getElementById("seek");
  const feLatchSelect = document.getElementById("fe-latch");
  const breadcrumbEl = document.getElementById("crumbs");
  const faceplateTitleEl = document.getElementById("face-title");
  const faceplateHintEl = document.getElementById("face-hint");
  const childrenListEl = document.getElementById("children");
  const controlsIds = ["play", "pause", "step", "seek"];

  let catalog = { default: "", samples: [] };
  let events = [];
  let maxSeq = 0;
  let cursor = 0;
  /** @type {"off"|"rendezvous"|"reduce"|"on"} */
  let feLatchMode = "on";
  let playing = false;
  let followLatestLog = true;
  /** requestAnimationFrame id for scrub playback (cancel on stop). */
  let playFrameRequestId = null;
  let lastPlayTs = 0;
  let speed = 1;
  let crumbStack = [{ id: null, label: "run", kind: "omr.directory.process" }];
  let indexCache = { cursor: -1, bySpan: new Map(), children: new Map() };
  let lastFaceplateSignature = "";
  const entityMeshes = new Map();
  const stationMeshes = new Map();
  const stationLabels = new Map();
  const stationBadges = new Map();
  const chuteFlashUntil = { Results: 0, MultiMarked: 0, Errors: 0 };
  const durationRainChips = [];
  let beltIntensity = 1;
  let bayLoad = {
    detect: 0,
    collector: 0,
    fields: 0,
    answers: 0,
    interpret: 0,
    evaluate: 0,
  };
  let junctionIds = [];
  let selectedBayId = null;
  /** Focused evaluate worker sheet (faceplate table); null → latest panel. */
  let evalFocusSheetId = null;
  let evalTableScrollTop = 0;
  // Fields-room flipbook: one field at a time (Python plot_field_local_threshold).
  let fieldFlipbook = null;
  const bayActivityPanels = new Map(); // detect | collector | evaluate → canvas panel
  const ppPreviewPanels = new Map(); // pp.* → side-by-side pre|post panel
  const preprocessorPreviewCache = createPreviewImageCache({ maxEntries: 64 });
  // Re-paint bay canvases when preview JPEGs finish decoding (avoid stuck gray / stale pre).
  if (typeof preprocessorPreviewCache.onUpdate === "function") {
    preprocessorPreviewCache.onUpdate(() => {
      for (const panel of ppPreviewPanels.values()) {
        if (panel.texture) panel.texture.needsUpdate = true;
      }
    });
  }
  /** When false, evaluate station/panel/HUD are absent (no evaluation.json in sample). */
  let plantIncludesEvaluate = false;
  const innerGroup = new THREE.Group();
  innerGroup.visible = false;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xc9cbcb);
  scene.fog = new THREE.Fog(0xc9cbcb, 20, 48);
  const OVERVIEW_CAM = new THREE.Vector3(-3.2, 10.2, 12.4);
  const OVERVIEW_TARGET = new THREE.Vector3(0.4, 0.3, 0);
  const OVERVIEW_FOV = 42;
  const camera = new THREE.PerspectiveCamera(OVERVIEW_FOV, 1, 0.1, 100);
  camera.position.copy(OVERVIEW_CAM);
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  viewport.appendChild(renderer.domElement);
  const orbit = new OrbitControls(camera, renderer.domElement);
  orbit.target.copy(OVERVIEW_TARGET);
  orbit.enableDamping = true;
  orbit.maxPolarAngle = Math.PI * 0.48;
  let cameraTween = null; // { t0, duration, fromPos, toPos, fromTarget, toTarget, fromFov, toFov }
  scene.add(new THREE.AmbientLight(0xffffff, 0.72));
  const key = new THREE.DirectionalLight(0xffffff, 0.9);
  key.position.set(-5, 12, 7);
  scene.add(key);
  scene.add(innerGroup);

  function box(w, h, d, color, pos, parent = scene) {
    return boxMesh(w, h, d, color, pos, parent);
  }
  function labelSprite(text, color = "#1f2a33") {
    return makeLabelSprite(text, color);
  }
  function badgeSprite(text, color = "#1f4e79") {
    return makeBadgeSprite(text, color);
  }

  box(28, 0.08, 12, 0xb6b8b8, new THREE.Vector3(0, -0.04, 0));

  function shortStationLabel(id) {
    return shortStationLabelFor(id);
  }
  function roleForId(id) {
    return roleForStationId(id);
  }
  function sizeForRole(role) {
    return sizeForStationRole(role, LAYOUT);
  }
  function collectorSelected() {
    return isCollectorBay(selectedBayId);
  }
  /** @deprecated use collectorSelected */
  function answersSelected() {
    return collectorSelected();
  }
  function colorForId(id) {
    return colorForStationId(id, LAYOUT);
  }
  let ingressScanner = null;
  /** @type {Map<string, { t0: number, done: boolean }>} */
  const ingressScanBySheet = new Map();
  let ingressScanPrevCursor = -1;
  let ingressScanBeamT = 0;
  let ingressScanActive = false;
  function clearIngressScanner() {
    if (!ingressScanner) return;
    ingressScanner.group.parent &&
      ingressScanner.group.parent.remove(ingressScanner.group);
    ingressScanner = null;
    ingressScanBySheet.clear();
    ingressScanPrevCursor = -1;
    ingressScanBeamT = 0;
    ingressScanActive = false;
  }
  function ensureIngressScanner(pos, size) {
    clearIngressScanner();
    const group = new THREE.Group();
    group.position.set(pos.x, 0, pos.z);
    // Flatbed / laser OMR scanner hood over the ingress pad.
    const hood = box(
      size.w * 0.92,
      0.12,
      size.d * 0.55,
      0x334155,
      new THREE.Vector3(0, size.h + 0.55, -size.d * 0.05),
      group,
    );
    hood.userData = { kind: "prop", stationId: "ingress" };
    const arm = box(
      0.08,
      0.55,
      0.08,
      0x475569,
      new THREE.Vector3(-size.w * 0.35, size.h + 0.28, -size.d * 0.15),
      group,
    );
    arm.userData = { kind: "prop", stationId: "ingress" };
    const beam = new THREE.Mesh(
      new THREE.BoxGeometry(size.w * 0.78, 0.03, 0.06),
      new THREE.MeshBasicMaterial({
        color: 0xef4444,
        transparent: true,
        opacity: 0.85,
      }),
    );
    beam.position.set(0, size.h + 0.08, size.d * 0.15);
    beam.userData = { kind: "prop", stationId: "ingress" };
    group.add(beam);
    scene.add(group);
    ingressScanner = { group, beam, size, birth: performance.now() };
  }
  /** One-shot beam sweep (0→1); held sheets keep scanning until INGRESS_SCAN_MS. */
  function tickIngressScanner(beamT, scanning) {
    if (!ingressScanner) return;
    ingressScanner.beam.visible = Boolean(scanning);
    if (!scanning) return;
    const t = clamp(Number(beamT) || 0, 0, 1);
    ingressScanner.beam.position.z = ingressBeamTravel(
      t,
      ingressScanner.size.d,
    );
    ingressScanner.beam.material.opacity = 0.45 + 0.4 * Math.sin(t * Math.PI);
  }
  function addStation(id, pos, role = roleForId(id), size = sizeForRole(role)) {
    if (stationMeshes.has(id)) removeStation(id);
    const color = colorForId(id);
    const mesh = box(
      size.w,
      size.h,
      size.d,
      color,
      new THREE.Vector3(pos.x, size.h * 0.5, pos.z),
    );
    mesh.userData = { kind: "station", stationId: id, role, size };
    stationMeshes.set(id, mesh);
    const tag = labelSprite(shortStationLabel(id));
    tag.position.set(pos.x, size.h + 0.72, pos.z);
    scene.add(tag);
    stationLabels.set(id, tag);
    const badge = badgeSprite("0");
    badge.position.set(pos.x, size.h + 0.42, pos.z + size.d * 0.52);
    badge.visible = false;
    badge.userData.count = 0;
    scene.add(badge);
    stationBadges.set(id, badge);
    if (id === "ingress") ensureIngressScanner(pos, size);
  }
  function removeStation(id) {
    const mesh = stationMeshes.get(id);
    if (mesh) {
      mesh.parent && mesh.parent.remove(mesh);
      stationMeshes.delete(id);
    }
    const tag = stationLabels.get(id);
    if (tag) {
      tag.parent && tag.parent.remove(tag);
      stationLabels.delete(id);
    }
    const badge = stationBadges.get(id);
    if (badge) {
      badge.parent && badge.parent.remove(badge);
      stationBadges.delete(id);
    }
    if (id === "ingress") clearIngressScanner();
  }
  function setBadgeCount(id, count) {
    const badge = stationBadges.get(id);
    if (!badge) return;
    const previous = badge.userData.count;
    if (previous === count) {
      badge.visible = count > 0;
      return;
    }
    if (count <= 0) {
      badge.userData.count = 0;
      badge.visible = false;
      return;
    }
    const next = badgeSprite(String(count));
    next.position.copy(badge.position);
    next.visible = true;
    next.userData.count = count;
    badge.parent && badge.parent.remove(badge);
    scene.add(next);
    stationBadges.set(id, next);
  }

  const divertMeshes = [];
  const areaPadMeshes = [];
  const areaPadHitMeshes = [];
  function clearAreaPads() {
    while (areaPadMeshes.length) {
      const mesh = areaPadMeshes.pop();
      mesh.parent && mesh.parent.remove(mesh);
    }
    while (areaPadHitMeshes.length) {
      const mesh = areaPadHitMeshes.pop();
      mesh.parent && mesh.parent.remove(mesh);
    }
  }
  function addAreaPad(label, center, size, color, stationId = null) {
    const pad = box(
      size.w,
      0.02,
      size.d,
      color,
      new THREE.Vector3(center.x, 0.01, center.z),
    );
    pad.material.transparent = true;
    pad.material.opacity = 0.22;
    areaPadMeshes.push(pad);
    const tag = labelSprite(label, "#334155");
    tag.position.set(center.x, 0.28, center.z - size.d * 0.42);
    tag.scale.set(1.35, 0.42, 1);
    scene.add(tag);
    areaPadMeshes.push(tag);
    // Invisible volume so DETECT/EVALUATE pads beat nearby pp.* junctions.
    if (stationId) {
      const hit = box(
        size.w,
        1.15,
        size.d,
        0xffffff,
        new THREE.Vector3(center.x, 0.58, center.z),
      );
      hit.material.transparent = true;
      hit.material.opacity = 0;
      hit.material.depthWrite = false;
      hit.userData = { kind: "station", stationId, role: "bayPad", size };
      areaPadHitMeshes.push(hit);
    }
  }
  function rebuildAreaPads() {
    clearAreaPads();
    for (const pad of areaPadSpecs(plantStations, plantIncludesEvaluate)) {
      addAreaPad(
        pad.label,
        new THREE.Vector3(pad.x, 0, pad.z),
        { w: pad.w, d: pad.d },
        pad.color,
        pad.stationId,
      );
    }
  }
  function clearDivertPaths() {
    while (divertMeshes.length) {
      const mesh = divertMeshes.pop();
      mesh.parent && mesh.parent.remove(mesh);
    }
  }
  function rebuildDivertPaths() {
    clearDivertPaths();
    const xAxis = new THREE.Vector3(1, 0, 0);
    for (const path of divertPathSpecs(plantStations, divertHubOrigin)) {
      for (const [a0, b0] of path.segments) {
        const a = new THREE.Vector3(a0.x, a0.y, a0.z);
        const b = new THREE.Vector3(b0.x, b0.y, b0.z);
        const delta = new THREE.Vector3().subVectors(b, a);
        const length = Math.max(delta.length(), 0.2);
        const mesh = box(
          length,
          0.1,
          0.55,
          colorForId(path.sinkId),
          a.clone().add(b).multiplyScalar(0.5),
        );
        mesh.quaternion.setFromUnitVectors(xAxis, delta.clone().normalize());
        divertMeshes.push(mesh);
      }
    }
    const hub = divertHubBlockSpec(divertHubOrigin);
    divertMeshes.push(
      box(
        hub.w,
        hub.h,
        hub.d,
        hub.color,
        new THREE.Vector3(hub.x, hub.y, hub.z),
      ),
    );
  }
  function rebuildBeltDeck(xMin, xMax) {
    const deck = beltDeckSpec(xMin, xMax, LAYOUT);
    if (beltDeck) {
      beltDeck.parent && beltDeck.parent.remove(beltDeck);
      beltDeck = null;
    }
    for (const rail of beltRails) rail.parent && rail.parent.remove(rail);
    beltRails = [];
    while (beltMarks.length) {
      const mark = beltMarks.pop();
      mark.parent && mark.parent.remove(mark);
    }
    beltDeck = box(
      deck.length,
      0.16,
      1.4,
      0x8d9296,
      new THREE.Vector3(deck.mid, 0.08, 0),
    );
    beltRails.push(
      box(
        deck.length,
        0.22,
        0.08,
        0x6c7175,
        new THREE.Vector3(deck.mid, 0.22, 0.74),
      ),
    );
    beltRails.push(
      box(
        deck.length,
        0.22,
        0.08,
        0x6c7175,
        new THREE.Vector3(deck.mid, 0.22, -0.74),
      ),
    );
    for (const x of deck.zebra.markXs) {
      beltMarks.push(
        box(0.32, 0.04, 1.15, 0x74797d, new THREE.Vector3(x, 0.17, 0)),
      );
    }
    beltDeck.userData.xMin = deck.zebra.xMin;
    beltDeck.userData.xMax = deck.zebra.xMax;
    beltDeck.userData.span = deck.zebra.span;
  }

  function canGoUp() {
    return crumbStack.length > 1 || selectedBayId != null;
  }
  function setEnabled(on) {
    for (const id of controlsIds) document.getElementById(id).disabled = !on;
    document.getElementById("up").disabled = !on || !canGoUp();
  }
  function stopPlay() {
    playing = false;
    if (playFrameRequestId != null) {
      cancelAnimationFrame(playFrameRequestId);
      playFrameRequestId = null;
    }
    lastPlayTs = 0;
  }
  function shortKind(kind) {
    return shortKindMod(kind);
  }
  function bayForKind(kind) {
    return bayForKindFromRules(
      kind,
      bayActivityHost && bayActivityHost.plant_bays,
    );
  }
  function clearKindTrackEdges() {
    while (kindTrackEdgeMeshes.length) {
      const mesh = kindTrackEdgeMeshes.pop();
      mesh.parent && mesh.parent.remove(mesh);
    }
    clearFieldStringSprites();
  }

  function addTrackEdgeSegment(from, to, color) {
    kindTrackEdgeMeshes.push(
      edgeSegmentMesh(from, to, color, { parent: scene, opacity: 0.55 }),
    );
  }

  function rebuildKindTrackEdges(tracks) {
    clearKindTrackEdges();
    const detect = plantStations.detect;
    const answers = plantStations.collector;
    if (!detect || !answers) return;
    for (const id of tracks) {
      const track = plantStations[id];
      if (!track) continue;
      const color = colorForId(id);
      addTrackEdgeSegment(detect, track, color);
      addTrackEdgeSegment(track, answers, color);
    }
  }

  function streamKey(token) {
    return fieldStreamKey(token);
  }

  function fieldStringLabelSprite(text, seed) {
    return createFieldStringLabelSprite(text, seed, LAYOUT);
  }

  function clearFieldStringSprites() {
    while (fieldStringSprites.length) {
      disposeSprite(fieldStringSprites.pop());
    }
    spawnedFieldStringKeys.clear();
  }

  /** Seek-safe GPU/CPU cleanup: sprites + preview LRU (does not drop the ndjson). */
  function clearSeekEphemeralMemory() {
    clearFieldStringSprites();
    if (typeof preprocessorPreviewCache.clear === "function")
      preprocessorPreviewCache.clear();
  }

  /**
   * Spawn field-string flights at bubbles/OCR tracks; animate() flies them
   * on a noisy parabola into the fields collector, then removes them.
   */
  function syncFieldStringStreams(eventsUpTo) {
    const answers = plantStations.collector;
    if (!answers || !activeKindTracks.length) {
      clearFieldStringSprites();
      return;
    }
    // Scrub rewind: forget spawns past the cursor so flights can reappear.
    pruneFieldFlightsPastCursor(
      fieldStringSprites,
      spawnedFieldStringKeys,
      cursor,
    );
    const rawTokens = collectFieldStringStreams(eventsUpTo, { limit: 16 });
    const tokens = filterEdgeStreamsForLatch(rawTokens, eventsUpTo, {
      mode: feLatchMode,
      cursorSeq: cursor,
    });
    // Only spawn tokens near the scrub tip so the edge does not fill with sticky labels.
    const recent = tokens.filter((token) => (token.seq || 0) > cursor - 40);
    const cfg = LAYOUT.streams || {};
    const maxActive = cfg.maxActive ?? 18;
    for (const token of recent) {
      const key = streamKey(token);
      if (spawnedFieldStringKeys.has(key)) continue;
      const trackPos = plantStations[token.track];
      if (!trackPos) continue;
      if (fieldStringSprites.length >= maxActive) break;
      // Detected value only (A/B/C… or OCR text) — no field_id labels.
      const label = String(token.text || "");
      const seedKey = `${token.track}|${token.text}`;
      const sprite = fieldStringLabelSprite(label, seedKey);
      const start = trackPos.clone();
      start.y = PACKET_Y + 0.55;
      const end = answers.clone();
      end.y = PACKET_Y + 0.42;
      sprite.position.copy(start);
      sprite.material.opacity = 0.95;
      sprite.userData = flightUserData(token, start, end, LAYOUT);
      scene.add(sprite);
      fieldStringSprites.push(sprite);
      spawnedFieldStringKeys.add(key);
    }
  }

  function tickFieldStringFlights(dt) {
    tickFieldFlightsMod(fieldStringSprites, spawnedFieldStringKeys, dt, LAYOUT);
  }

  function rebuildBeltLayout(
    nextJunctionIds,
    { includeEvaluate = false, kindTracks = null } = {},
  ) {
    const tracks = kindTracks || activeKindTracks || [];
    for (const id of stationsToClearOnRebuild(
      Object.keys(plantStations),
      includeEvaluate,
    )) {
      removeStation(id);
      delete plantStations[id];
    }
    plantIncludesEvaluate = includeEvaluate;
    if (!includeEvaluate && selectedBayId === STAGE_BAYS.evaluate) {
      selectedBayId = null;
      fieldFlipbook = null;
    }
    if (
      selectedBayId === "interpret" ||
      selectedBayId === "answers" ||
      selectedBayId === "fields"
    )
      selectedBayId = STAGE_BAYS.collector;
    junctionIds = [...nextJunctionIds];
    const plan = beltStationPlan(junctionIds, {
      includeEvaluate,
      kindTracks: tracks,
      layout: LAYOUT,
      packetY: PACKET_Y,
    });
    activeKindTracks = [...plan.trackIds];
    for (const station of plan.stations) {
      const pos = new THREE.Vector3(station.x, station.y, station.z);
      plantStations[station.id] = pos;
      if (String(station.id).startsWith("track.")) {
        addStation(station.id, pos, "track", LAYOUT.tracks.size);
      } else {
        addStation(station.id, pos);
      }
    }
    divertHubOrigin.set(plan.divertHub.x, plan.divertHub.y, plan.divertHub.z);
    rebuildKindTrackEdges(plan.trackIds);
    rebuildBeltDeck(plan.xMin, plan.xMax);
    rebuildDivertPaths();
    rebuildAreaPads();
    placeBayActivityPanels();
  }
  // Initial empty-junction plant so the scene is usable before a sample loads.
  rebuildBeltLayout([], {
    includeEvaluate: false,
    kindTracks: ["track.bubbles"],
  });
  function locatedBay(event) {
    return locatedBayFromAttrs(event);
  }
  function laneForSheet(sheetId) {
    return (hash(sheetId) % 5) - 2;
  }
  function innerSlotForKind(kind, attrs) {
    const bay = attrs && attrs.bay != null ? String(attrs.bay) : null;
    // Located markers carry the bay explicitly; never dump them at the origin.
    if (kind === "omr.file.process.located") {
      if (bay === "ingress") return { x: -3.2, z: 0, color: 0x57534e };
      if (bay && bay.startsWith("pp."))
        return { x: -0.8, z: 0, color: 0x1d4e89 };
      if (bay === "detect") return { x: 0.8, z: 0, color: 0x365314 };
      if (isFieldsBay(bay)) return { x: 2.0, z: 0, color: 0x166534 };
      if (bay && String(bay).startsWith("track.")) {
        return { x: 1.2, z: 0, color: colorForId(bay) };
      }
      if (bay === "evaluate") return { x: 3.4, z: 0.9, color: 0x6b21a8 };
      if (bay === "Results" || bay === "MultiMarked" || bay === "Errors") {
        return { x: 4.2, z: 0, color: 0x0f766e };
      }
      return { x: 0, z: 1.4, color: 0x64748b };
    }
    if (kind === "omr.file.read_image")
      return { x: -2.4, z: 0, color: 0x334155 };
    if (
      kind.startsWith("omr.file.preprocessor") ||
      kind === "omr.file.preprocessing"
    ) {
      return { x: -0.8, z: 0, color: 0x1d4e89 };
    }
    if (kind.startsWith("omr.file.detection"))
      return { x: 0.8, z: 0, color: 0x365314 };
    if (kind.includes("threshold_calculation"))
      return { x: 1.6, z: -1.1, color: 0x854d0e };
    if (kind.startsWith("omr.file.interpretation"))
      return { x: 2.4, z: 0, color: 0x166534 };
    if (kind.startsWith("omr.file.evaluation"))
      return { x: 3.4, z: 0.9, color: 0x6b21a8 };
    if (kind.startsWith("omr.file.output_generation"))
      return { x: 3.4, z: -0.9, color: 0x0f766e };
    if (
      kind === "omr.directory.setup" ||
      kind.startsWith("omr.directory.setup.")
    ) {
      return { x: -3.2, z: 0, color: 0x57534e };
    }
    return { x: 0, z: 1.4, color: 0x64748b };
  }

  function buildIndex(cursorSeq) {
    indexCache = buildSpanIndex(events, cursorSeq, indexCache);
    return indexCache;
  }
  function projectL0(cursorSeq) {
    return projectL0FromEvents(events, cursorSeq, {
      locatedBay,
      bayForKind,
      activeKindTracks,
    });
  }

  function renderHudMetrics(state) {
    const sheetSpark = document.getElementById("hud-sheet-spark");
    if (sheetSpark) {
      fillSpark(
        sheetSpark,
        document.getElementById("hud-sheet-labels"),
        bucketCounts(state.sheetDurations, SHEET_HIST_EDGES),
        SHEET_HIST_LABELS,
      );
    }
  }

  function isBayCrumb(crumb) {
    return crumb && typeof crumb.id === "string" && crumb.id.startsWith("bay:");
  }
  function focusParent() {
    // Bay-room crumbs stay on the L0 plant; only span drills leave root.
    for (let i = crumbStack.length - 1; i >= 0; i -= 1) {
      const crumb = crumbStack[i];
      if (crumb.id != null && !isBayCrumb(crumb)) return crumb.id;
    }
    return null;
  }
  function atRoot() {
    return focusParent() == null;
  }

  function sheetsAtBay(state, bayId) {
    const want = normalizeFieldsBay(bayId) || bayId;
    return Object.entries(state.locations || {})
      .filter(([, nodeId]) => (normalizeFieldsBay(nodeId) || nodeId) === want)
      .map(([sheetId]) => sheetId)
      .sort();
  }

  function peakOccupancySeq(bayId) {
    /** Seek to the earliest seq where this bay held the most sheets. */
    let bestSeq = cursor;
    let bestCount = -1;
    const locations = {};
    const explicit = new Set();
    for (const event of events) {
      const seq = event.seq || 0;
      const kind = event.kind || "";
      const sheetId = event.sheet_id || "";
      if (
        kind === "omr.file.process" &&
        event.status === "started" &&
        sheetId
      ) {
        locations[sheetId] = "ingress";
      } else if (kind === "omr.file.process.located") {
        const bay = locatedBay(event);
        if (bay && sheetId) {
          locations[sheetId] = normalizeFieldsBay(bay);
          explicit.add(sheetId);
        }
      } else if (kind === "omr.file.process.routed") {
        const dest =
          event.destination ||
          (event.attrs && event.attrs.destination) ||
          "Results";
        if (sheetId) {
          locations[sheetId] = dest;
          explicit.add(sheetId);
        }
      } else {
        const bay = bayForKind(kind);
        if (bay && sheetId && !explicit.has(sheetId)) {
          locations[sheetId] = normalizeFieldsBay(bay);
        }
      }
      let count = 0;
      const want = normalizeFieldsBay(bayId) || bayId;
      for (const nodeId of Object.values(locations)) {
        if ((normalizeFieldsBay(nodeId) || nodeId) === want) count += 1;
      }
      if (count > bestCount) {
        bestCount = count;
        bestSeq = seq;
      }
    }
    return { seq: bestSeq, count: Math.max(bestCount, 0) };
  }

  function flyCameraTo(toPos, toTarget, { duration = 780, fov = null } = {}) {
    cameraTween = {
      t0: performance.now(),
      duration,
      fromPos: camera.position.clone(),
      toPos: toPos.clone(),
      fromTarget: orbit.target.clone(),
      toTarget: toTarget.clone(),
      fromFov: camera.fov,
      toFov: fov == null ? camera.fov : fov,
    };
    orbit.enabled = false;
  }
  function flyToOverview({ duration = 720 } = {}) {
    flyCameraTo(OVERVIEW_CAM, OVERVIEW_TARGET, { duration, fov: OVERVIEW_FOV });
  }
  function roomPoseForStation(stationId) {
    const mesh = stationMeshes.get(stationId);
    const panel = bayActivityPanels.get(stationId);
    return roomPoseForStationMod({
      meshPos: mesh ? mesh.position : null,
      meshSize: mesh && mesh.userData.size,
      fallbackPos: plantStations[stationId] || null,
      panelPos: panel ? panel.mesh.position : null,
      stationId,
      plantIncludesEvaluate,
      layout: LAYOUT,
    });
  }
  function roomPoseForEntity(mesh) {
    return roomPoseForEntityMod(mesh.position);
  }
  function setRoomFaceplate(on) {
    setRoomFaceplateClass(on);
  }
  function enterBayRoom(stationId) {
    const pose = roomPoseForStation(stationId);
    setRoomFaceplate(true);
    flyCameraTo(pose.cam, pose.lookAt, { duration: 860, fov: pose.fov });
  }
  function exitRoomView() {
    selectedBayId = null;
    evalFocusSheetId = null;
    evalTableScrollTop = 0;
    fieldFlipbook = null;
    crumbStack = [{ id: null, label: "run", kind: "omr.directory.process" }];
    setRoomFaceplate(false);
    flyToOverview();
  }
  function tickCameraTween(now) {
    if (!cameraTween) return;
    const still = tickCameraTweenMod(cameraTween, camera, orbit, now);
    if (!still) cameraTween = null;
  }

  function selectBay(stationId) {
    if (stationId === "evaluate" && !plantIncludesEvaluate) return;
    if (isFieldsBay(stationId)) stationId = STAGE_BAYS.collector;
    // Keep playback running — dblclick enters the room without pausing.
    selectedBayId = stationId;
    fieldFlipbook = null;
    const peak = peakOccupancySeq(stationId);
    if (peak.count > 0) cursor = peak.seq;
    crumbStack = [
      { id: null, label: "run", kind: "omr.directory.process" },
      {
        id: `bay:${stationId}`,
        label: shortStationLabel(stationId),
        kind: `bay.${stationId}`,
      },
    ];
    lastFaceplateSignature = "";
    if (answersSelected()) {
      fieldFlipbook = buildFieldFlipbook(events, cursor);
      if (fieldFlipbook && fieldFlipbook.entries.length) {
        applyFlipbookIndex(fieldFlipbook.index);
      }
    }
    renderFrame();
    faceplateTitleEl.textContent = `Bay · ${shortStationLabel(stationId)}`;
    if (answersSelected() && fieldFlipbook && fieldFlipbook.entries.length) {
      faceplateHintEl.textContent =
        flipbookHintText() +
        " · Play/Step advances fields → global. Up leaves the room.";
    } else if (stationId === "detect") {
      faceplateHintEl.textContent = peak.count
        ? `Inside detect · peak ${peak.count} @ seq ${peak.seq}. Field means + gap annotation; c=confidence; thr/local at interpret. Up leaves.`
        : "Inside detect · waiting for detection means (gap + c after field finish). Up leaves the room.";
    } else if (stationId === "evaluate") {
      faceplateHintEl.textContent = peak.count
        ? `Inside evaluate · peak ${peak.count} @ seq ${peak.seq}. ↑↓ scroll sheet table; [/] cycle sheets; Backspace leaves.`
        : "Inside evaluate · waiting for question_scored. ↑↓ scroll table when rows appear; Backspace leaves.";
    } else {
      faceplateHintEl.textContent = peak.count
        ? `Inside ${shortStationLabel(stationId)} · peak occupancy ${peak.count} at seq ${peak.seq}. Open a sheet below, or Up to leave the room.`
        : `Inside ${shortStationLabel(stationId)} · no sheets visited yet. Up leaves the room.`;
    }
    enterBayRoom(stationId);
    document.getElementById("up").disabled = !canGoUp();
  }

  function applyFlipbookIndex(index) {
    if (!fieldFlipbook || !fieldFlipbook.entries.length) return;
    const pages = flipbookPageCount();
    const clamped = ((index % pages) + pages) % pages;
    fieldFlipbook.index = clamped;
    if (clamped >= fieldFlipbook.entries.length) {
      const fallback = fieldFlipbook.entries[fieldFlipbook.entries.length - 1];
      cursor = Math.min(
        maxSeq,
        fieldFlipbook.globalSeq != null
          ? fieldFlipbook.globalSeq
          : flipbookJumpSeq(fallback),
      );
      return;
    }
    const entry = fieldFlipbook.entries[clamped];
    cursor = Math.min(maxSeq, flipbookJumpSeq(entry));
  }

  function advanceFieldFlipbook(delta) {
    if (!fieldFlipbook || !fieldFlipbook.entries.length) return false;
    const next = fieldFlipbook.index + delta;
    if (next < 0 || next >= flipbookPageCount()) return false;
    applyFlipbookIndex(next);
    faceplateHintEl.textContent = `${flipbookHintText()} · Up leaves the room.`;
    return true;
  }

  function fileSpanForSheet(sheetId, cursorSeq) {
    const { bySpan } = buildIndex(cursorSeq);
    for (const node of bySpan.values()) {
      if (node.kind === "omr.file.process" && node.sheet_id === sheetId)
        return node;
    }
    return null;
  }
  function firstSpanOfKind(kindPrefix, cursorSeq, parentId = null) {
    const { bySpan, children } = buildIndex(cursorSeq);
    const ids = children.get(parentId) || [];
    for (const id of ids) {
      const node = bySpan.get(id);
      if (node && String(node.kind).startsWith(kindPrefix)) return node;
    }
    return null;
  }

  function findKindUnder(kindPrefix, cursorSeq, startParent) {
    const direct = firstSpanOfKind(kindPrefix, cursorSeq, startParent);
    if (direct) return direct;
    const { bySpan, children } = buildIndex(cursorSeq);
    const queue = [...(children.get(startParent) || [])];
    const visited = new Set();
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

  function hash(text) {
    let value = 0;
    for (let i = 0; i < text.length; i += 1)
      value = (value * 31 + text.charCodeAt(i)) | 0;
    return Math.abs(value);
  }

  function clearEntities() {
    for (const mesh of entityMeshes.values()) {
      mesh.parent && mesh.parent.remove(mesh);
    }
    entityMeshes.clear();
  }

  function ensureEntity(id, color, size, parent) {
    if (entityMeshes.has(id)) return entityMeshes.get(id);
    const mesh = new THREE.Mesh(
      new THREE.BoxGeometry(size.x, size.y, size.z),
      meshMaterial(color, { roughness: 0.55, metalness: 0.08 }),
    );
    mesh.userData = { kind: "entity", entityId: id };
    parent.add(mesh);
    entityMeshes.set(id, mesh);
    return mesh;
  }

  function sinkApproach(nodeId, lane) {
    const sink = plantStations[nodeId];
    if (!sink) return null;
    if (
      nodeId === "Results" ||
      nodeId === "MultiMarked" ||
      nodeId === "Errors"
    ) {
      // Follow divert: sorter hub → branch mid → chute (matches rebuildDivertPaths).
      const mid = new THREE.Vector3(
        divertHubOrigin.x + (sink.x - divertHubOrigin.x) * 0.45,
        PACKET_Y,
        sink.z * 0.35,
      );
      return [
        divertHubOrigin.clone().setY(PACKET_Y),
        mid,
        sink.clone().add(new THREE.Vector3(0, 0.15, lane * 0.25)),
      ];
    }
    // Sit on top of the block (PACKET_Y), not inside the mesh volume.
    return [sink.clone().add(new THREE.Vector3(0, 0, lane * 0.42))];
  }

  // Bay activity: paint rules from Python bay_activity_host.json (oracle).
  let bayActivityHost = { ...EMPTY_BAY_ACTIVITY_HOST };
  let bayActivityDriver = createBayActivityDriver(bayActivityHost);
  const DEFAULT_LOW_CONFIDENCE_BELOW = () =>
    bayActivityDriver.defaultLowConfidenceBelow;

  function ensureBayActivityPanel(bayId) {
    if (bayActivityPanels.has(bayId)) return bayActivityPanels.get(bayId);
    const canvas = document.createElement("canvas");
    // Evaluate scoreboard is the outside wall — larger canvas + plane so lanes fit.
    const isEvaluate = bayId === "evaluate";
    canvas.width = isEvaluate ? 860 : 520;
    canvas.height = isEvaluate ? 580 : 360;
    const texture = new THREE.CanvasTexture(canvas);
    texture.minFilter = THREE.LinearFilter;
    texture.magFilter = THREE.LinearFilter;
    const mesh = new THREE.Mesh(
      new THREE.PlaneGeometry(
        isEvaluate ? 3.55 : 2.35,
        isEvaluate ? 2.55 : 1.7,
      ),
      new THREE.MeshBasicMaterial({
        map: texture,
        transparent: true,
        side: THREE.DoubleSide,
        depthWrite: false,
      }),
    );
    mesh.renderOrder = 3;
    mesh.userData = { kind: "bayPanel", stationId: bayId };
    scene.add(mesh);
    const panel = {
      bayId,
      canvas,
      ctx: canvas.getContext("2d"),
      texture,
      mesh,
      slashes: [],
      lastCursor: -1,
      lastSignalCount: 0,
      lastPaintAt: 0,
      paintTimer: null,
      pendingEvents: null,
      pendingCursor: -1,
      thrSwipeKey: "",
      thrSwipeBirth: 0,
      thr2SwipeBirth: 0,
      comboBirth: 0,
      comboDelta: null,
      comboSeq: -1,
      scoreboardKey: "",
    };
    bayActivityPanels.set(bayId, panel);
    return panel;
  }

  function placeBayActivityPanels() {
    const activeWalls = new Set(
      wallBayIds({ includeEvaluate: plantIncludesEvaluate }),
    );
    for (const bayId of ["detect", "collector", "evaluate"]) {
      const station = plantStations[bayId];
      if (!activeWalls.has(bayId)) {
        const existing = bayActivityPanels.get(bayId);
        if (existing) existing.mesh.visible = false;
        continue;
      }
      const panel = ensureBayActivityPanel(bayId);
      if (!station) {
        panel.mesh.visible = false;
        continue;
      }
      panel.mesh.visible = true;
      // Slightly higher + further out so room zoom does not clip top/bottom edges.
      const pose = bayWallPanelPose(bayId, station);
      panel.mesh.position.set(pose.x, pose.y, pose.z);
      panel.mesh.rotation.set(pose.rotX, 0, 0);
    }
    placePreprocessorPreviews();
  }

  function ensurePpPreviewPanel(bayId) {
    let panel = ppPreviewPanels.get(bayId);
    if (panel) return panel;
    const canvas = document.createElement("canvas");
    canvas.width = 360;
    canvas.height = 200;
    const texture = new THREE.CanvasTexture(canvas);
    texture.colorSpace = THREE.SRGBColorSpace;
    const mesh = new THREE.Mesh(
      new THREE.PlaneGeometry(1.45, 0.82),
      new THREE.MeshBasicMaterial({ map: texture, transparent: true }),
    );
    mesh.userData = { kind: "bayPanel", stationId: bayId };
    scene.add(mesh);
    panel = {
      bayId,
      canvas,
      ctx: canvas.getContext("2d"),
      texture,
      mesh,
      birth: performance.now(),
      activeKey: "",
      animActive: false,
      room: false,
    };
    ppPreviewPanels.set(bayId, panel);
    return panel;
  }

  function placePreprocessorPreviews() {
    const known = new Set(junctionIds || []);
    for (const [bayId, panel] of ppPreviewPanels) {
      const station = plantStations[bayId];
      if (!station || !known.has(bayId)) {
        panel.mesh.visible = false;
        continue;
      }
      const inRoom = selectedBayId === bayId;
      panel.room = inRoom;
      panel.mesh.visible = !selectedBayId || inRoom;
      if (inRoom) {
        panel.canvas.width = 520;
        panel.canvas.height = 320;
        panel.mesh.scale.set(1.55, 1.55, 1);
        panel.mesh.position.set(station.x, 1.85, station.z + 0.35);
        panel.mesh.rotation.set(-0.35, 0, 0);
      } else {
        if (panel.canvas.width !== 360 || panel.canvas.height !== 200) {
          panel.canvas.width = 360;
          panel.canvas.height = 200;
        }
        panel.mesh.scale.set(1, 1, 1);
        panel.mesh.position.set(station.x, 1.42, station.z + 1.02);
        panel.mesh.rotation.set(-0.2, 0, 0);
      }
    }
  }

  function paintPreprocessorPreviews(locations, eventsUpTo) {
    const byBay = latestPreprocessorPreviewsByBay(eventsUpTo || []);
    const occupied = new Set(
      Object.values(locations || {}).filter((bay) =>
        String(bay).startsWith("pp."),
      ),
    );
    // Ensure panels exist for junctions that already emitted previews.
    for (const bayId of byBay.keys()) {
      if ((junctionIds || []).includes(bayId)) ensurePpPreviewPanel(bayId);
    }
    for (const bayId of junctionIds || []) {
      if (!byBay.has(bayId) && !ppPreviewPanels.has(bayId)) continue;
      const panel = ensurePpPreviewPanel(bayId);
      if (!panel.mesh.visible && selectedBayId !== bayId) continue;
      // Latch latest finished pre|post until a newer finish overrides — do not
      // clear when the sheet leaves after apply_transform / next preprocessor.
      const preview = byBay.get(bayId) || null;
      const activeKey = preview
        ? `${preview.sheetId}|${preview.seq}|${preview.steps.length}`
        : "empty";
      if (panel.activeKey !== activeKey) {
        panel.activeKey = activeKey;
        panel.birth = performance.now();
      }
      const active = occupied.has(bayId);
      panel.animActive = active;
      paintPreprocessorPreviewCanvas(panel.ctx, panel.canvas, {
        preview,
        cache: preprocessorPreviewCache,
        active,
        room: selectedBayId === bayId,
        birth: panel.birth,
      });
      panel.texture.needsUpdate = true;
    }
  }

  function runHasEnteredAnswers(eventsUpTo) {
    return sheetEnteredCollector(eventsUpTo, { locatedBay });
  }

  function buildFieldFlipbook(events, cursorSeq) {
    return buildFieldFlipbookModel(events, cursorSeq);
  }
  function flipbookPageCount() {
    return flipbookPageCountFor(fieldFlipbook);
  }
  function flipbookOnGlobalPage() {
    return flipbookOnGlobalPageFor(fieldFlipbook);
  }
  function flipbookHintText() {
    return flipbookHintTextFor(fieldFlipbook);
  }
  function paintFieldFlipbookPage(ctx, panel, plot, eventsUpTo) {
    return paintFieldFlipbookPageMod(ctx, panel, plot, eventsUpTo, {
      book: fieldFlipbook,
      cursor,
      layersForBay: (ev, bay) => bayActivityDriver.layersForBay(ev, bay),
      meanBarBinSize: bayActivityDriver.meanBarBinSize,
    });
  }

  function paintBayActivityPanel(panel, eventsUpTo, cursorSeq) {
    paintBayActivityPanelMod(panel, eventsUpTo, cursorSeq, {
      bayActivityDriver,
      events,
      activeKindTracks,
      answersSelected,
      fieldFlipbook,
      paintFieldFlipbookPage,
      runHasEnteredAnswers,
      projectL0,
      defaultLowConfidenceBelow: DEFAULT_LOW_CONFIDENCE_BELOW,
    });
  }

  function evaluateHudSummary(eventsUpTo) {
    return summarizeEvaluateHud(bayActivityDriver, eventsUpTo);
  }

  function panelSwordAnimating(panel) {
    return panelSwordAnimatingMod(panel);
  }

  function panelComboAnimating(panel) {
    return panelComboAnimatingMod(panel);
  }

  function flushBayPanelPaint(panel) {
    if (!panel.pendingEvents) return;
    paintBayActivityPanel(panel, panel.pendingEvents, panel.pendingCursor);
    panel.lastPaintAt = performance.now();
  }

  function scheduleBayPanelPaint(panel, { force = false } = {}) {
    const debounce = bayActivityDriver.plotDebounceMs;
    const now = performance.now();
    if (force || debounce <= 0 || now - panel.lastPaintAt >= debounce) {
      if (panel.paintTimer != null) {
        clearTimeout(panel.paintTimer);
        panel.paintTimer = null;
      }
      flushBayPanelPaint(panel);
      return;
    }
    if (panel.paintTimer != null) return;
    const wait = Math.max(0, debounce - (now - panel.lastPaintAt));
    panel.paintTimer = setTimeout(() => {
      panel.paintTimer = null;
      flushBayPanelPaint(panel);
    }, wait);
  }

  function syncBayActivityPanels(
    eventsUpTo,
    cursorSeq,
    { force = false } = {},
  ) {
    if (!atRoot()) {
      for (const panel of bayActivityPanels.values()) {
        panel.mesh.visible = false;
        if (panel.paintTimer != null) {
          clearTimeout(panel.paintTimer);
          panel.paintTimer = null;
        }
      }
      return;
    }
    placeBayActivityPanels();
    for (const bayId of wallBayIds({
      includeEvaluate: plantIncludesEvaluate,
    })) {
      const panel = ensureBayActivityPanel(bayId);
      // Room mode: only the entered bay's wall stays lit.
      panel.mesh.visible = !selectedBayId || selectedBayId === bayId;
      panel.pendingEvents = eventsUpTo;
      panel.pendingCursor = cursorSeq;
      const layers = bayActivityDriver.layersForBay(eventsUpTo, bayId);
      const signalCount = layers.reduce(
        (n, layer) => n + layer.signals.length,
        0,
      );
      const hasThr = layers.some((layer) =>
        layer.cuts.some((cut) => cut.label === "thr"),
      );
      const grew =
        signalCount !== panel.lastSignalCount ||
        Boolean(hasThr) !== Boolean(panel.thrSwipeKey);
      // Seek/step and plot growth paint immediately; idle scrub can debounce.
      scheduleBayPanelPaint(panel, { force: force || !playing || grew });
    }
  }

  const l0MeshLaneSlots = { _laneSlots: 3 };
  function syncL0Meshes(placements, routedMeta = {}, eventsUpTo = []) {
    syncL0MeshesMod(placements, routedMeta, eventsUpTo, {
      THREE,
      innerGroup,
      entityMeshes,
      plantStations,
      scene,
      packetColorForRoute,
      ensureEntity,
      sheetConfidenceSummary,
      defaultLowConfidenceBelow: DEFAULT_LOW_CONFIDENCE_BELOW,
      laneForSheet,
      sinkApproach,
      laneSlotHost: l0MeshLaneSlots,
    });
  }

  function syncOccupancyBadges(occupancy) {
    for (const id of stationMeshes.keys()) {
      setBadgeCount(id, occupancy[id] || 0);
    }
  }

  function syncInnerMeshes(nodes, { light = false } = {}) {
    innerGroup.visible = true;
    const capped = nodes.length > 48 ? nodes.slice(0, 48) : nodes;
    const live = new Set(capped.map((node) => node.span_id));
    for (const [id, mesh] of [...entityMeshes.entries()]) {
      if (!live.has(id) && !id.startsWith("rain:")) {
        mesh.parent && mesh.parent.remove(mesh);
        entityMeshes.delete(id);
      }
    }
    // Drop leftover sprites (labels) once when membership changes.
    if (!light) {
      for (let i = innerGroup.children.length - 1; i >= 0; i -= 1) {
        const child = innerGroup.children[i];
        if (child.isSprite) innerGroup.remove(child);
      }
    }
    const counts = {};
    capped.forEach((node) => {
      const slot = innerSlotForKind(node.kind, node.attrs || {});
      counts[slot.x] = (counts[slot.x] || 0) + 1;
      const stack = counts[slot.x] - 1;
      const intensity = durationToIntensity(Number(node.duration_s) || 0);
      const target = new THREE.Vector3(
        slot.x,
        0.4 + (node.status === "finished" ? 0 : 0.15) + intensity * 0.08,
        slot.z + (stack % 6) * 0.22 - 0.4,
      );
      let mesh = entityMeshes.get(node.span_id);
      if (!mesh) {
        mesh = ensureEntity(
          node.span_id,
          slot.color,
          node.field_id
            ? { x: 0.28, y: 0.12, z: 0.28 }
            : { x: 0.7, y: 0.22, z: 0.7 },
          innerGroup,
        );
        mesh.position.copy(target);
        if (!light && !node.field_id) {
          const tag = labelSprite(
            shortKind(node.kind).split(".").slice(-2).join("."),
          );
          tag.position.set(target.x, target.y + 0.55, target.z);
          tag.userData.forSpan = node.span_id;
          innerGroup.add(tag);
        }
        if (node.field_id && node.status === "finished") {
          spawnFieldRain(slot, node);
        }
      }
      mesh.userData.target = target;
      mesh.userData.node = node;
      const scale =
        (node.status === "started" ? 1.12 : 1) * (1 + intensity * 0.35);
      mesh.scale.setScalar(scale);
    });
  }

  function spawnFieldRain(slot, node) {
    if (durationRainChips.length > 48) {
      const old = durationRainChips.shift();
      if (old && old.parent) old.parent.remove(old);
      entityMeshes.delete(old.userData.rainId);
    }
    const rainId = `rain:${node.span_id}:${durationRainChips.length}`;
    const chip = ensureEntity(
      rainId,
      slot.color,
      { x: 0.14, y: 0.08, z: 0.14 },
      innerGroup,
    );
    chip.position.set(
      slot.x,
      1.4 + Math.random() * 0.4,
      slot.z + (Math.random() - 0.5),
    );
    chip.userData.rainId = rainId;
    chip.userData.target = new THREE.Vector3(slot.x, 0.2, slot.z);
    chip.userData.ttl = 1.2 + durationToIntensity(Number(node.duration_s) || 0);
    durationRainChips.push(chip);
  }

  function renderCrumbs() {
    breadcrumbEl.innerHTML = crumbStack
      .map((crumb, index) => {
        if (index === crumbStack.length - 1)
          return `<span>${crumb.label}</span>`;
        return `<button type="button" data-depth="${index}">${crumb.label}</button><span> / </span>`;
      })
      .join("");
    breadcrumbEl.querySelectorAll("button[data-depth]").forEach((button) => {
      button.onclick = () => drillTo(Number(button.dataset.depth));
    });
    document.getElementById("up").disabled = !canGoUp();
  }

  function formatDurationEdge(seconds) {
    if (!(seconds > 0)) return "0";
    if (seconds < 0.001) return `${Math.round(seconds * 1e6)}µs`;
    if (seconds < 1) {
      const ms = seconds * 1e3;
      return ms < 10 ? `${ms.toFixed(1)}ms` : `${Math.round(ms)}ms`;
    }
    return seconds < 10 ? `${seconds.toFixed(2)}s` : `${Math.round(seconds)}s`;
  }

  /** Log-spaced edges from observed field durations (sub-ms aware). */
  function buildFieldDurationHistBins(durations, binCount = 8) {
    if (!durations.length) {
      const edges = [5e-5, 1e-4, 2.5e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2];
      return {
        edges,
        labels: [...edges.map(formatDurationEdge), "+∞"],
      };
    }
    const sorted = [...durations].sort((a, b) => a - b);
    let lo = Math.max(sorted[0], 1e-7);
    let hi = Math.max(sorted[sorted.length - 1], lo * 1.01);
    if (hi <= lo) {
      lo = Math.max(lo * 0.5, 1e-7);
      hi = lo * 4;
    }
    const logLo = Math.log(lo);
    const logHi = Math.log(hi);
    const edges = [];
    for (let i = 1; i <= binCount; i += 1) {
      edges.push(Math.exp(logLo + ((logHi - logLo) * i) / binCount));
    }
    edges[edges.length - 1] = Math.max(edges[edges.length - 1], hi);
    return {
      edges,
      labels: [...edges.map(formatDurationEdge), "+∞"],
    };
  }

  function histogramSpark(eventsUpTo) {
    const durations = [];
    for (const event of eventsUpTo) {
      if (event.status !== "finished" || typeof event.duration_s !== "number")
        continue;
      if (!event.field_id && !(event.attrs && event.attrs.field_id)) continue;
      durations.push(event.duration_s);
    }
    const { edges, labels } = buildFieldDurationHistBins(durations);
    const buckets = labels.map(() => 0);
    for (const duration of durations) {
      let idx = edges.findIndex((edge) => duration <= edge);
      if (idx < 0) idx = edges.length; // +Inf
      buckets[idx] += 1;
    }
    const total = buckets.reduce((sum, count) => sum + count, 0);
    const max = Math.max(1, ...buckets);
    const rangeHint = durations.length
      ? ` · ${formatDurationEdge(Math.min(...durations))}–${formatDurationEdge(Math.max(...durations))}`
      : "";
    const bars = buckets
      .map((count, index) => {
        const height =
          total === 0 ? 2 : Math.max(4, Math.round((count / max) * 100));
        const label = labels[index];
        return `<span style="height:${height}%" title="${label}: ${count}"></span>`;
      })
      .join("");
    const labelHtml = labels.map((label) => `<span>${label}</span>`).join("");
    return `<div class="hist">
      <div class="hist-title">field duration${total ? ` · n=${total}${rangeHint}` : " · no field leaves yet"}</div>
      <div class="spark">${bars}</div>
      <div class="spark-labels">${labelHtml}</div>
    </div>`;
  }

  function topSlowFields(eventsUpTo, sheetId, limit = 6) {
    const rows = [];
    for (const event of eventsUpTo) {
      if (event.status !== "finished" || typeof event.duration_s !== "number")
        continue;
      const fieldId = event.field_id || (event.attrs && event.attrs.field_id);
      if (!fieldId) continue;
      if (sheetId && event.sheet_id && event.sheet_id !== sheetId) continue;
      rows.push({
        fieldId,
        kind: shortKind(event.kind),
        duration_s: event.duration_s,
      });
    }
    rows.sort((a, b) => b.duration_s - a.duration_s);
    return rows.slice(0, limit);
  }

  function latestSignalCentrePoints(eventsUpTo) {
    const layers = wallBayIds({
      includeEvaluate: plantIncludesEvaluate,
    }).flatMap((bayId) => bayActivityDriver.layersForBay(eventsUpTo, bayId));
    const byCode = new Map();
    for (const layer of layers) {
      const lastSignal = layer.signals[layer.signals.length - 1];
      if (lastSignal) {
        byCode.set(`${layer.strategyId}.last`, {
          code: `${layer.strategyId}.last`,
          value: lastSignal.value,
          unit: lastSignal.unit,
        });
      }
      for (const cut of layer.cuts) {
        byCode.set(`${layer.strategyId}.${cut.label}`, {
          code: `${layer.strategyId}.${cut.label}`,
          value: cut.value,
          unit: cut.unit,
        });
      }
    }
    return [...byCode.values()].slice(0, 10);
  }

  /**
   * Latest emit-time wall clock among events at/before the scrub cursor.
   * Lexicographic max works for UTC ISO-8601 ``…Z`` with fixed precision.
   * Challenges: parallel sheets can reorder wall ``ts`` vs ``seq``; unfinished
   * spans still stamp at emit; host clock skew / NTP steps affect absolute time.
   */
  function maxWallTs(eventsUpTo) {
    return maxWallTsMod(eventsUpTo);
  }

  /** Local HH:MM:SS.mmm for HUD; full ISO stays in the title attribute. */
  function formatWallClock(iso) {
    return formatWallClockMod(iso);
  }

  /**
   * Step duration from finished ``duration_s`` (perf_counter delta). Wall clock
   * lives on ``ts`` / ``ps-clock``; this readout stays relative span length.
   */
  function currentStepDuration(eventsUpTo) {
    const focus = focusParent();
    let best = null;
    for (const event of eventsUpTo || []) {
      if (event.status !== "finished") continue;
      if (typeof event.duration_s !== "number") continue;
      if (focus) {
        if (event.span_id !== focus && event.parent_id !== focus) continue;
      }
      if (!best || (event.seq || 0) >= (best.seq || 0)) best = event;
    }
    if (!best && (eventsUpTo || []).length) {
      for (let i = eventsUpTo.length - 1; i >= 0; i -= 1) {
        const event = eventsUpTo[i];
        if (
          event.status === "finished" &&
          typeof event.duration_s === "number"
        ) {
          best = event;
          break;
        }
      }
    }
    if (!best) return null;
    return {
      ms: Math.round(Number(best.duration_s) * 1000),
      kind: shortKind(best.kind),
      fieldId: best.field_id || (best.attrs && best.attrs.field_id) || null,
      seq: best.seq || 0,
    };
  }

  function formatStepMs(step) {
    return formatStepMsMod(step);
  }

  function updatePlantChrome(state, eventsUpTo) {
    const finishedSheets = Object.values(state.processed || {}).reduce(
      (sum, n) => sum + Number(n || 0),
      0,
    );
    const cycle =
      finishedSheets > 0 && cursor > 0
        ? (cursor / finishedSheets).toFixed(1)
        : "—";
    document.getElementById("ps-run").textContent = String(finishedSheets || 0);
    const workersEl = document.getElementById("ps-workers");
    if (workersEl) {
      const cfg = state.maxParallelWorkers || 1;
      const live = state.sheetWorkers || cfg;
      const fields = state.maxParallelFields || 1;
      const rendezvous = state.rendezvousAtDetect ? " · rendezvous" : "";
      workersEl.textContent =
        live === cfg
          ? `${live} sheet · ${fields} field${rendezvous}`
          : `${live}/${cfg} sheet · ${fields} field${rendezvous}`;
    }
    const wallIso = maxWallTs(eventsUpTo);
    const seqClockEl = document.getElementById("ps-clock");
    if (seqClockEl) {
      seqClockEl.textContent = formatWallClock(wallIso);
      const mode = playing ? "realtime" : "scrub";
      seqClockEl.title = wallIso
        ? `max(ts) at cursor · ${wallIso} · ${mode}`
        : `No event.ts yet (re-export ndjson) · ${mode}`;
    }
    document.getElementById("ps-speed").textContent = `${speed}×`;
    document.getElementById("ps-state").textContent = playing
      ? "running"
      : cursor >= maxSeq && maxSeq > 0
        ? "complete"
        : "paused";
    document.getElementById("ps-cycle").textContent =
      cycle === "—" ? "—" : `${cycle} seq/sheet`;
    const latchTag = document.getElementById("ps-latch");
    if (latchTag) latchTag.textContent = feLatchMode;
    const step = currentStepDuration(eventsUpTo);
    const stepEl = document.getElementById("ps-step-ms");
    if (stepEl) {
      stepEl.textContent = formatStepMs(step);
      stepEl.title = step
        ? `${step.kind}${step.fieldId ? ` · ${step.fieldId}` : ""} · seq ${step.seq} · duration_s from perf_counter`
        : "No finished span with duration_s at this cursor";
    }

    const alarm = document.getElementById("alarm-banner");
    const lowSheets = [];
    const sheets = new Set(
      eventsUpTo.map((event) => event.sheet_id).filter(Boolean),
    );
    for (const sheetId of sheets) {
      const summary = sheetConfidenceSummary(eventsUpTo, sheetId);
      const floor = summary.lowBelow ?? DEFAULT_LOW_CONFIDENCE_BELOW();
      if (summary.sheetConfidence != null && summary.sheetConfidence < floor) {
        lowSheets.push(`${sheetId} (${summary.sheetConfidence.toFixed(2)})`);
      }
    }
    if (lowSheets.length) {
      alarm.textContent = `Low sheet confidence · ${lowSheets.join(", ")}`;
      alarm.classList.add("on");
    } else {
      alarm.textContent = "";
      alarm.classList.remove("on");
    }
  }

  function renderFaceplate(nodes, state, { light = false } = {}) {
    renderHudMetrics(state);
    seqClockEl.textContent = `seq ${cursor} / ${maxSeq} · ${nodes.length} at this level · intensity ${state.intensity.toFixed(2)}`;
    seekSlider.value = String(cursor);
    const eventsUpTo = events.filter((event) => (event.seq || 0) <= cursor);
    updatePlantChrome(state, eventsUpTo);
    const sig = faceplateLightSignature({
      focusParent: focusParent(),
      selectedBayId,
      nodes,
      intensity: state.intensity,
    });
    if (light && sig === lastFaceplateSignature) return;
    lastFaceplateSignature = sig;
    const focus = crumbStack[crumbStack.length - 1];
    faceplateTitleEl.textContent = focus.label;
    const sheetFocus = sheetFocusIdFromCrumb(focus, eventsUpTo);
    faceplateHintEl.textContent = faceplateHintText({
      selectedBayId,
      atRoot: atRoot(),
    });
    const headerBits = buildFaceplateHeaderBits({
      state,
      eventsUpTo,
      selectedBayId,
      plantIncludesEvaluate,
      activeKindTracks,
      answersSelected: answersSelected(),
      sheetFocus,
      evalFocusSheetId,
      setEvalFocusSheetId: (id) => {
        evalFocusSheetId = id;
      },
      evaluateHudSummary,
      topSlowFields,
      sheetsAtBay,
      sheetConfidenceSummary,
      latestSignalCentrePoints,
      histogramSpark,
      currentStepDuration,
      maxWallTs,
    });
    const faceplateEl = document.getElementById("faceplate");
    const captured = captureFaceplateScroll(faceplateEl, childrenListEl);
    if (captured.evalTableScrollTop != null) {
      evalTableScrollTop = captured.evalTableScrollTop;
    }

    childrenListEl.innerHTML = faceplateChildrenHtml(headerBits, nodes, cursor);
    wireFaceplateChildrenClicks(childrenListEl, {
      onSheet: (sheetId) => {
        const node = fileSpanForSheet(sheetId, cursor);
        if (node) drillInto(node);
      },
      onEvalSheet: (sheetId) => {
        evalFocusSheetId = sheetId;
        evalTableScrollTop = 0;
        renderFrame({ force: true });
      },
      onSpan: (spanId) => {
        const node = nodes.find((n) => n.span_id === spanId);
        if (node) drillInto(node);
      },
    });
    restoreFaceplateScroll(
      faceplateEl,
      childrenListEl,
      {
        faceScrollTop: captured.faceScrollTop,
        evalTableScrollTop,
      },
      (scrollTop) => {
        evalTableScrollTop = scrollTop;
      },
    );
  }

  function scrollEvalSheetTable(deltaRows) {
    const next = scrollEvalSheetTableByRows(childrenListEl, deltaRows);
    if (next == null) return false;
    evalTableScrollTop = next;
    return true;
  }

  function cycleEvalFocusSheet(delta) {
    if (selectedBayId !== "evaluate") return false;
    const eventsUpTo = events.filter((event) => (event.seq || 0) <= cursor);
    const l0 = projectL0(cursor);
    const configuredWorkers =
      Number(l0.sheetWorkers || 0) || Number(l0.maxParallelWorkers || 0) || 4;
    const panels = collectEvaluateWorkerPanels(eventsUpTo, {
      maxWorkers: Math.max(1, Math.min(8, configuredWorkers)),
      inFlightOnly: false,
    });
    const next = cycleEvalFocusSheetId(
      evalFocusSheetId,
      panels.boards.map((board) => board.sheetId),
      delta,
    );
    if (next == null) return false;
    evalFocusSheetId = next;
    evalTableScrollTop = 0;
    renderFrame({ force: true });
    return true;
  }

  function applyBayAndChuteVisuals(state) {
    beltIntensity = state.beltScale;
    bayLoad = state.bayLoad;
    const occupancy = state.occupancy || {};
    for (const [id, mesh] of stationMeshes.entries()) {
      const inside = occupancy[id] || 0;
      const loadKey = isCollectorBay(id) ? "collector" : id;
      const fieldLoad =
        id === "detect" || isFieldsBay(id) || id === "evaluate"
          ? bayLoad[loadKey] || bayLoad[id] || 0
          : 0;
      const inRoom =
        selectedBayId === id || (isFieldsBay(id) && answersSelected());
      const dimOthers = selectedBayId && !inRoom;
      if (
        id === "detect" ||
        isFieldsBay(id) ||
        id === "evaluate" ||
        id.startsWith("pp.") ||
        id.startsWith("track.") ||
        id === "ingress"
      ) {
        const pulse =
          1 +
          Math.min(inside + fieldLoad * 0.05, 8) * 0.04 +
          state.intensity * 0.06;
        mesh.scale.set(
          pulse * (inRoom ? 1.08 : 1),
          (1 + Math.min(inside, 4) * 0.06 + state.intensity * 0.12) *
            (inRoom ? 1.12 : 1),
          pulse * (inRoom ? 1.08 : 1),
        );
        if (id === "detect") {
          mesh.material.emissive = new THREE.Color(0x1d4e89);
        } else if (isFieldsBay(id)) {
          mesh.material.emissive = new THREE.Color(0x166534);
        } else if (id === "evaluate") {
          mesh.material.emissive = new THREE.Color(0x5b21b6);
        } else if (id.startsWith("track.")) {
          mesh.material.emissive = new THREE.Color(colorForId(id));
        } else if (id.startsWith("pp.")) {
          mesh.material.emissive = new THREE.Color(0x334155);
        } else {
          mesh.material.emissive = new THREE.Color(0x57534e);
        }
        let intensity = Math.min(
          0.65,
          0.05 + inside * 0.18 + fieldLoad * 0.008 + state.intensity * 0.12,
        );
        if (inRoom) intensity = Math.min(0.95, intensity + 0.35);
        if (dimOthers) intensity *= 0.25;
        mesh.material.emissiveIntensity = intensity;
        mesh.material.opacity = dimOthers ? 0.45 : 1;
        mesh.material.transparent = dimOthers;
      } else if (dimOthers) {
        mesh.material.opacity = 0.4;
        mesh.material.transparent = true;
        mesh.material.emissiveIntensity = 0.02;
      } else {
        mesh.material.opacity = 1;
        mesh.material.transparent = false;
      }
    }
    for (const [id, panel] of bayActivityPanels.entries()) {
      if (!panel.mesh) continue;
      panel.mesh.visible = atRoot() && (!selectedBayId || selectedBayId === id);
      if (selectedBayId === id) {
        panel.mesh.scale.set(1.12, 1.12, 1);
      } else {
        panel.mesh.scale.set(1, 1, 1);
      }
    }
    if (state.lastRouted && state.lastRouted.seq === cursor) {
      const dest = state.lastRouted.destination;
      if (chuteFlashUntil[dest] !== undefined) {
        chuteFlashUntil[dest] = performance.now() + 650;
      }
    }
    const now = performance.now();
    for (const sink of SINK_STATION_IDS) {
      const mesh = stationMeshes.get(sink);
      if (!mesh) continue;
      const flashing = now < chuteFlashUntil[sink];
      const inside = occupancy[sink] || 0;
      mesh.material.emissive = new THREE.Color(
        sink === "Results"
          ? 0x2f5d50
          : sink === "MultiMarked"
            ? 0x8a5a12
            : 0x8b2e2e,
      );
      mesh.material.emissiveIntensity = flashing
        ? 0.85
        : Math.min(0.45, 0.05 + inside * 0.2);
      mesh.scale.setScalar(flashing ? 1.12 : 1 + Math.min(inside, 4) * 0.04);
    }
    syncOccupancyBadges(occupancy);
  }

  function renderFrame({ light = false, force = false } = {}) {
    if (!events.length) return;
    const state = projectL0(cursor);
    const { children, bySpan } = buildIndex(cursor);
    const ids = children.get(focusParent()) || [];
    const nodes = ids.map((id) => bySpan.get(id)).filter(Boolean);
    const eventsUpTo = events.filter((event) => (event.seq || 0) <= cursor);
    // Presentation latch: visual hold only; state.locations / seq stay truthful.
    const latchedLocations = applyPresentationLatch(
      state.locations,
      eventsUpTo,
      {
        mode: feLatchMode,
        rendezvousAtDetect: state.rendezvousAtDetect,
        cursorSeq: cursor,
      },
    );
    // Ingress scan: one beam sweep before the sheet may leave ingress visually.
    const ingressHold = applyIngressScanHold(
      latchedLocations,
      ingressScanBySheet,
      {
        now: performance.now(),
        cursorSeq: cursor,
        prevCursorSeq: ingressScanPrevCursor,
        playing,
        scanMs: INGRESS_SCAN_MS,
      },
    );
    ingressScanPrevCursor = cursor;
    ingressScanBeamT = ingressHold.beamT;
    ingressScanActive = ingressHold.scanningSheetIds.length > 0;
    const viewLocations = ingressHold.locations;
    const placements = expandSheetPlacements(viewLocations, eventsUpTo, {
      mode: feLatchMode,
    });
    const viewOccupancy = {
      ...state.occupancy,
      ...occupancyFromPlacements(placements),
    };
    const viewState = {
      ...state,
      locations: viewLocations,
      occupancy: viewOccupancy,
    };
    if (atRoot()) {
      l0MeshLaneSlots._laneSlots =
        Number(state.sheetWorkers || 0) ||
        Number(state.maxParallelWorkers || 0) ||
        Object.keys(viewLocations).length ||
        3;
      syncL0Meshes(placements, state.routedMeta || {}, eventsUpTo);
    } else syncInnerMeshes(nodes, { light });
    applyBayAndChuteVisuals(viewState);
    syncBayActivityPanels(eventsUpTo, cursor, { force });
    paintPreprocessorPreviews(viewLocations, eventsUpTo);
    if (atRoot()) syncFieldStringStreams(eventsUpTo);
    if (!light) renderCrumbs();
    renderFaceplate(nodes, viewState, { light });
    syncEventLog(eventsUpTo);
  }

  function isPpPreviewBusy() {
    const now = performance.now();
    for (const panel of ppPreviewPanels.values()) {
      // Sheet still in a pp.* bay → wipe / processing animation is live.
      if (panel.animActive) return true;
      // Fresh pre|post latch runs one intro wipe (~1.3s) even after leave.
      if (panel.birth && now - panel.birth < 1320) return true;
    }
    return false;
  }

  function isPlantAnimBusy() {
    if (cameraTween) return true;
    if (ingressScanActive) return true;
    if (fieldStringSprites.length) return true;
    if (durationRainChips.length) return true;
    if (isPpPreviewBusy()) return true;
    for (const panel of bayActivityPanels.values()) {
      if (panelSwordAnimating(panel) || panelComboAnimating(panel)) return true;
    }
    return entitiesStillMoving(entityMeshes);
  }

  let lastAnimLabel = "";
  function updateAnimIdleChrome() {
    const busy = isPlantAnimBusy();
    const label = animIdleLabel(playing, busy);
    const el = document.getElementById("ps-anim");
    if (el && lastAnimLabel !== label) {
      lastAnimLabel = label;
      el.textContent = label;
      el.classList.toggle("idle", label === "idle");
      el.classList.toggle("busy", label !== "idle");
      el.title = animIdleTitle(label);
    }
    const root = document.getElementById("event-log");
    if (!root) return;
    for (const row of root.querySelectorAll(".event-log-row.current")) {
      row.classList.toggle("anim-idle", label === "idle");
    }
  }

  function syncEventLog(eventsUpTo) {
    const root = document.getElementById("event-log");
    const meta = document.getElementById("event-log-meta");
    if (!root) return;
    const window = computeEventLogWindow(eventsUpTo, {
      cursorSeq: cursor,
      followLatest: followLatestLog,
      playing,
      viewH: root.clientHeight || 220,
    });
    if (meta) meta.textContent = eventLogMetaText(cursor, window);
    const animIdle = !playing && !isPlantAnimBusy();
    root.innerHTML = "";
    const spacerTop = document.createElement("div");
    spacerTop.style.height = `${window.padTop}px`;
    root.appendChild(spacerTop);
    for (const event of window.slice) {
      const row = document.createElement("div");
      row.className = eventLogRowClassName(event, cursor, animIdle);
      // Full kind string so long preprocessor / detection leaves stay readable
      // when the faceplate is widened.
      row.innerHTML = eventLogRowInnerHtml(event);
      const dot = row.querySelector(".anim-dot");
      if (dot) {
        dot.title = eventLogAnimDotTitle(event, cursor, animIdle);
      }
      row.title = eventLogRowTitle(event);
      row.onclick = () => {
        if (event.seq == null) return;
        stopPlay();
        cursor = Number(event.seq);
        seekSlider.value = String(cursor);
        const followEl = document.getElementById("follow-latest");
        if (followEl instanceof HTMLInputElement) {
          followEl.checked = false;
          followLatestLog = false;
        }
        renderFrame({ force: true });
      };
      root.appendChild(row);
    }
    const spacerBottom = document.createElement("div");
    spacerBottom.style.height = `${window.padBottom}px`;
    root.appendChild(spacerBottom);
    if (followLatestLog || playing) {
      root.scrollTop = root.scrollHeight;
    }
  }

  function spanStartSeq(spanId) {
    for (const event of events) {
      if (event.span_id === spanId) return event.seq || 0;
    }
    return cursor;
  }

  function drillInto(node, { pause = true } = {}) {
    if (!node) return;
    if (pause) stopPlay();
    const start = spanStartSeq(node.span_id);
    if (cursor < start) cursor = start;
    const { bySpan } = buildIndex(Math.max(cursor, start));
    const latest = bySpan.get(node.span_id) || node;
    const kids = (latest.child_ids || []).length;
    if (!kids) {
      faceplateHintEl.textContent = `${shortKind(latest.kind)} has no nested spans yet — step or Play to emit children.`;
      return;
    }
    // Span drill leaves bay-room crumbs; keep the run root only.
    crumbStack = crumbStack.filter((crumb) => !isBayCrumb(crumb));
    if (!crumbStack.length || crumbStack[0].id != null) {
      crumbStack = [{ id: null, label: "run", kind: "omr.directory.process" }];
    }
    crumbStack.push({
      id: latest.span_id,
      label:
        shortKind(latest.kind) +
        (latest.sheet_id ? ` (${latest.sheet_id})` : ""),
      kind: latest.kind,
    });
    selectedBayId = null;
    fieldFlipbook = null;
    setRoomFaceplate(true);
    const entity =
      entityMeshes.get(latest.span_id) ||
      (latest.sheet_id && entityMeshes.get(latest.sheet_id));
    if (entity) {
      const pose = roomPoseForEntity(entity);
      flyCameraTo(pose.cam, pose.lookAt, { duration: 720, fov: pose.fov });
    } else {
      flyCameraTo(
        new THREE.Vector3(-1.6, 5.2, 7.2),
        new THREE.Vector3(0.2, 0.8, 0),
        { duration: 720, fov: 36 },
      );
    }
    renderFrame();
  }
  function drillTo(depth) {
    stopPlay();
    crumbStack = crumbStack.slice(0, depth + 1);
    const top = crumbStack[crumbStack.length - 1];
    if (depth <= 0) {
      selectedBayId = null;
      fieldFlipbook = null;
      setRoomFaceplate(false);
      flyToOverview();
    } else if (isBayCrumb(top)) {
      selectedBayId = String(top.id).slice("bay:".length);
      fieldFlipbook = null;
      setRoomFaceplate(true);
      enterBayRoom(selectedBayId);
    } else {
      selectedBayId = null;
      setRoomFaceplate(true);
    }
    renderFrame();
  }

  function adoptEvents(text, label) {
    events = uniquifySpans(parseNdjson(text));
    indexCache = { cursor: -1, bySpan: new Map(), children: new Map() };
    lastFaceplateSignature = "";
    maxSeq = events.reduce((m, e) => Math.max(m, e.seq || 0), 0);
    seekSlider.max = String(maxSeq);
    cursor = 0;
    crumbStack = [{ id: null, label: "run", kind: "omr.directory.process" }];
    selectedBayId = null;
    fieldFlipbook = null;
    setRoomFaceplate(false);
    cameraTween = null;
    orbit.enabled = true;
    camera.position.copy(OVERVIEW_CAM);
    orbit.target.copy(OVERVIEW_TARGET);
    camera.fov = OVERVIEW_FOV;
    camera.updateProjectionMatrix();
    stopPlay();
    clearSeekEphemeralMemory();
    clearEntities();
    while (innerGroup.children.length)
      innerGroup.remove(innerGroup.children[0]);
    for (const panel of bayActivityPanels.values()) {
      panel.lastSignalCount = 0;
      panel.lastCursor = -1;
      panel.slashes = [];
      panel.lastPaintAt = 0;
      panel.pendingEvents = null;
      panel.pendingCursor = -1;
      panel.thrSwipeKey = "";
      panel.thrSwipeBirth = 0;
      panel.thr2SwipeBirth = 0;
      if (panel.paintTimer != null) {
        clearTimeout(panel.paintTimer);
        panel.paintTimer = null;
      }
    }
    // Pre-place every pp.* junction from the full trace so they exist at seq 0.
    // Omit evaluate when the sample has no evaluation.json / evaluation events.
    const kindTracks = collectPresentKindTracks(events);
    rebuildBeltLayout(collectJunctionIds(events), {
      includeEvaluate: sampleHasEvaluation(events),
      kindTracks: kindTracks.length ? kindTracks : ["track.bubbles"],
    });
    setEnabled(true);
    sourceStatusEl.textContent = sourceStatusSummary({
      eventCount: events.length,
      label,
      junctionIds,
      activeKindTracks,
      shortStationLabel,
    });
    renderFrame();
  }

  async function loadBayActivityHost(catalogHint) {
    const host = await fetchFirstOk(
      bayActivityHostUrls(catalogHint),
      fetchJsonIfOk,
    );
    if (!host) return false;
    bayActivityHost = host;
    bayActivityDriver = createBayActivityDriver(bayActivityHost);
    return true;
  }

  async function loadCatalog() {
    const loaded = await fetchFirstOk(catalogJsonUrls(), fetchJsonIfOk);
    if (!loaded) {
      sourceStatusEl.textContent = catalogMissingMessage();
      return;
    }
    catalog = loaded;
    await loadBayActivityHost(catalog);
    sampleSelectEl.innerHTML = catalogOptionsHtml(catalog.samples);
    const initial = initialSampleId(catalog);
    if (initial) {
      sampleSelectEl.value = initial;
      await loadSample(initial);
    }
  }

  async function loadSample(sampleId) {
    const sample = findCatalogSample(catalog, sampleId);
    if (!sample) return;
    const textBody = await fetchFirstOk(
      sampleNdjsonUrls(sample),
      fetchTextIfOk,
    );
    if (textBody == null) {
      sourceStatusEl.textContent = sampleLoadFailedMessage(sample);
      return;
    }
    adoptEvents(textBody, sample.label);
  }

  function resize() {
    const { clientWidth: w, clientHeight: h } = viewport;
    camera.aspect = w / Math.max(h, 1);
    camera.updateProjectionMatrix();
    renderer.setSize(w, h, false);
  }

  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  function mainBayIdSet() {
    const ids = [
      "ingress",
      "detect",
      "collector",
      ...activeKindTracks,
      ...SINK_STATION_IDS,
    ];
    if (plantIncludesEvaluate) ids.push("evaluate");
    return new Set(ids);
  }

  function pickDblclickHit(hits) {
    return pickDblclickHitMod(hits, {
      atRoot: atRoot(),
      mainBayIds: mainBayIdSet(),
    });
  }

  renderer.domElement.addEventListener("dblclick", (event) => {
    event.preventDefault();
    const rect = renderer.domElement.getBoundingClientRect();
    pointerFromClient(event.clientX, event.clientY, rect, pointer);
    raycaster.setFromCamera(pointer, camera);
    const objects = [
      ...[...bayActivityPanels.values()].map((panel) => panel.mesh),
      ...areaPadHitMeshes,
      ...stationMeshes.values(),
      ...entityMeshes.values(),
    ];
    const hits = raycaster.intersectObjects(objects, false);
    const hit = pickDblclickHit(hits);
    if (!hit) return;
    const data = hit.object.userData;
    if (data.kind === "bayPanel" && data.stationId) {
      if (atRoot()) {
        selectBay(data.stationId);
        return;
      }
    }
    if (data.kind === "entity" && data.node) {
      drillInto(data.node, { pause: false });
      return;
    }
    if (data.kind === "entity" && data.sheetId) {
      const node = fileSpanForSheet(data.sheetId, cursor);
      drillInto(node, { pause: false });
      return;
    }
    if (data.kind === "station") {
      // L0: double-click bay/chute → peak occupancy + sheet list / flipbook.
      if (atRoot()) {
        selectBay(data.stationId);
        return;
      }
      const locations = projectL0(cursor).locations;
      const sheetId = Object.keys(locations)[0];
      const fileNode = fileSpanForSheet(sheetId, cursor);
      const parent = focusParent();
      if (
        data.stationId === "ingress" ||
        String(data.stationId).startsWith("pp.")
      ) {
        drillInto(
          firstSpanOfKind("omr.directory.setup", cursor, null) ||
            findKindUnder("omr.file.preprocessing", cursor, parent) ||
            findKindUnder("omr.file.read_image", cursor, parent) ||
            findKindUnder(
              `omr.file.preprocessor.${String(data.stationId).slice(3)}`,
              cursor,
              parent,
            ) ||
            fileNode,
          { pause: false },
        );
        return;
      }
      if (data.stationId === "detect") {
        drillInto(
          findKindUnder("omr.file.detection", cursor, parent) || fileNode,
          { pause: false },
        );
        return;
      }
      if (
        isFieldsBay(data.stationId) ||
        String(data.stationId).startsWith("track.")
      ) {
        drillInto(
          findKindUnder("omr.file.interpretation", cursor, parent) || fileNode,
          { pause: false },
        );
        return;
      }
      if (data.stationId === "evaluate" && plantIncludesEvaluate) {
        drillInto(
          findKindUnder("omr.file.evaluation", cursor, parent) ||
            findKindUnder("omr.file.output_generation", cursor, parent) ||
            fileNode,
          { pause: false },
        );
      }
    }
  });

  let hoveredMesh = null;
  function clickableRaycastObjects() {
    return clickableRaycastObjectsMod({
      bayActivityPanels,
      areaPadHitMeshes,
      stationMeshes,
      entityMeshes,
    });
  }
  function clearHoverVisual(mesh) {
    clearHoverVisualMod(mesh, { selectedBayId });
  }
  function applyHoverVisual(mesh) {
    applyHoverVisualMod(mesh);
  }
  function setHoveredMesh(mesh) {
    if (hoveredMesh === mesh) return;
    clearHoverVisual(hoveredMesh);
    hoveredMesh = mesh || null;
    if (hoveredMesh) applyHoverVisual(hoveredMesh);
    viewport.classList.toggle("hover-clickable", Boolean(hoveredMesh));
  }
  function refreshHoverPick(clientX, clientY) {
    const rect = renderer.domElement.getBoundingClientRect();
    pointerFromClient(clientX, clientY, rect, pointer);
    raycaster.setFromCamera(pointer, camera);
    const hits = raycaster.intersectObjects(clickableRaycastObjects(), false);
    const hit = pickDblclickHit(hits);
    setHoveredMesh(hit ? hit.object : null);
  }
  renderer.domElement.addEventListener("pointermove", (event) => {
    if (event.buttons) return; // dragging orbit
    refreshHoverPick(event.clientX, event.clientY);
  });
  renderer.domElement.addEventListener("pointerleave", () =>
    setHoveredMesh(null),
  );

  sampleSelectEl.onchange = () => loadSample(sampleSelectEl.value);
  document.getElementById("file").onchange = async (ev) => {
    const file = ev.target.files && ev.target.files[0];
    if (!file) return;
    adoptEvents(await file.text(), file.name);
  };
  function playTick(ts) {
    if (!playing) {
      playFrameRequestId = null;
      return;
    }
    playFrameRequestId = requestAnimationFrame(playTick);
    const flipbookMode =
      answersSelected() && fieldFlipbook && fieldFlipbook.entries.length;
    // Field pages are short; give each a readable beat in the room.
    const interval = playTickIntervalMs(
      flipbookMode,
      speed,
      projectL0(cursor).dwellS,
    );
    if (ts - lastPlayTs < interval) return;
    lastPlayTs = ts;
    if (flipbookMode) {
      if (!advanceFieldFlipbook(1)) {
        stopPlay();
        renderFrame({ force: true });
        return;
      }
      renderFrame({ light: true, force: true });
      return;
    }
    if (cursor >= maxSeq) {
      stopPlay();
      renderFrame();
      return;
    }
    cursor = stepCursor(cursor, maxSeq, 1);
    renderFrame({ light: true });
  }
  function startPlay() {
    const flipbookActive =
      answersSelected() && fieldFlipbook && fieldFlipbook.entries.length;
    if (flipbookActive) {
      if (flipbookOnGlobalPage()) {
        applyFlipbookIndex(0);
      }
    } else {
      cursor = playStartCursor(cursor, maxSeq);
    }
    if (playing) return;
    playing = true;
    lastPlayTs = 0;
    playFrameRequestId = requestAnimationFrame(playTick);
    renderFrame({ force: true });
  }
  function togglePlay() {
    if (playing) stopPlay();
    else startPlay();
  }
  function stepForward() {
    stopPlay();
    if (answersSelected() && fieldFlipbook && fieldFlipbook.entries.length) {
      if (!advanceFieldFlipbook(1)) applyFlipbookIndex(0);
      renderFrame({ force: true });
      return;
    }
    cursor = stepCursor(cursor, maxSeq, 1);
    renderFrame();
  }
  function stepBackward() {
    stopPlay();
    if (answersSelected() && fieldFlipbook && fieldFlipbook.entries.length) {
      if (!advanceFieldFlipbook(-1))
        applyFlipbookIndex(flipbookPageCount() - 1);
      renderFrame({ force: true });
      return;
    }
    cursor = stepCursor(cursor, maxSeq, -1);
    renderFrame();
  }
  function bumpSpeed(delta) {
    speed = clampPlaySpeed(speed, delta);
    const speedEl = document.getElementById("speed");
    speedEl.value = String(speed);
    document.getElementById("speed-label").textContent = `${speed}×`;
    const psSpeed = document.getElementById("ps-speed");
    if (psSpeed) psSpeed.textContent = `${speed}×`;
    if (playing) {
      stopPlay();
      startPlay();
    }
  }
  function goHome() {
    stopPlay();
    if (answersSelected() && fieldFlipbook && fieldFlipbook.entries.length) {
      applyFlipbookIndex(0);
      renderFrame({ force: true });
      return;
    }
    cursor = 0;
    renderFrame({ force: true });
  }
  function goEnd() {
    stopPlay();
    if (answersSelected() && fieldFlipbook && fieldFlipbook.entries.length) {
      applyFlipbookIndex(flipbookPageCount() - 1);
      renderFrame({ force: true });
      return;
    }
    cursor = maxSeq;
    renderFrame({ force: true });
  }
  function goUpLevel() {
    if (crumbStack.length > 1) {
      drillTo(crumbStack.length - 2);
      return;
    }
    if (selectedBayId) {
      stopPlay();
      exitRoomView();
      lastFaceplateSignature = "";
      renderFrame();
    }
  }
  const helpOverlay = document.getElementById("help-overlay");
  const helpApi = wireHelpOverlay({
    overlay: helpOverlay,
    openBtn: document.getElementById("help-btn"),
    closeBtn: document.getElementById("help-close"),
  });
  function closeHelp() {
    helpApi.close();
  }
  function toggleHelp() {
    helpApi.toggle();
  }

  document.getElementById("play").onclick = () => startPlay();
  document.getElementById("pause").onclick = () => stopPlay();
  document.getElementById("step").onclick = () => stepForward();
  document.getElementById("up").onclick = () => goUpLevel();
  seekSlider.oninput = () => {
    stopPlay();
    const next = Number(seekSlider.value);
    // Large rewind/jump: drop stream sprites + preview LRU so GPU memory stays bounded.
    if (Math.abs(next - cursor) > 40 || next < cursor) {
      clearSeekEphemeralMemory();
    }
    cursor = next;
    if (collectorSelected()) {
      fieldFlipbook = buildFieldFlipbook(events, cursor);
    }
    renderFrame({ force: true });
  };
  document.getElementById("speed").oninput = (ev) => {
    speed = Number(ev.target.value);
    document.getElementById("speed-label").textContent = `${speed}×`;
    if (playing) {
      stopPlay();
      startPlay();
    }
  };
  if (feLatchSelect) {
    feLatchMode = /** @type {"off"|"rendezvous"|"reduce"|"on"} */ (
      feLatchSelect.value || "on"
    );
    feLatchSelect.title =
      LATCH_OPTION_HELP[feLatchMode] || LATCH_OPTION_HELP.on;
    feLatchSelect.onchange = () => {
      feLatchMode = /** @type {"off"|"rendezvous"|"reduce"|"on"} */ (
        feLatchSelect.value || "on"
      );
      feLatchSelect.title =
        LATCH_OPTION_HELP[feLatchMode] || LATCH_OPTION_HELP.on;
      renderFrame({ force: true });
    };
  }

  const followLatestEl = document.getElementById("follow-latest");
  if (followLatestEl) {
    followLatestLog = Boolean(followLatestEl.checked);
    followLatestEl.onchange = () => {
      followLatestLog = Boolean(followLatestEl.checked);
      syncEventLog(events.filter((event) => (event.seq || 0) <= cursor));
    };
  }

  function layoutBesideFaceplate(widthPx) {
    const right = faceplateBesideRightCss(widthPx);
    const metrics = document.getElementById("hud-metrics");
    if (metrics) metrics.style.right = right;
    const crumbs = document.getElementById("crumbs");
    if (crumbs) crumbs.style.right = right;
  }

  function wireFaceplateResizers() {
    const face = document.getElementById("faceplate");
    const widthHandle = document.getElementById("faceplate-resize");
    const heightHandle = document.getElementById("event-log-resize");
    if (!face) return;

    const applyWidth = (px) => {
      const clamped = clampFaceplateWidthPx(px, window.innerWidth);
      face.style.setProperty("--faceplate-width", `${clamped}px`);
      layoutBesideFaceplate(clamped);
      return clamped;
    };
    const applyLogHeight = (px) => {
      const clamped = clampEventLogHeightPx(px, window.innerHeight);
      face.style.setProperty("--event-log-height", `${clamped}px`);
      return clamped;
    };

    if (widthHandle) {
      widthHandle.addEventListener("pointerdown", (event) => {
        event.preventDefault();
        face.classList.add("resizing");
        widthHandle.setPointerCapture(event.pointerId);
        const onMove = (ev) => {
          applyWidth(window.innerWidth - ev.clientX - 10);
        };
        const onUp = (ev) => {
          face.classList.remove("resizing");
          try {
            widthHandle.releasePointerCapture(ev.pointerId);
          } catch (_err) {
            /* ignore */
          }
          widthHandle.removeEventListener("pointermove", onMove);
          widthHandle.removeEventListener("pointerup", onUp);
          widthHandle.removeEventListener("pointercancel", onUp);
          syncEventLog(events.filter((e) => (e.seq || 0) <= cursor));
        };
        widthHandle.addEventListener("pointermove", onMove);
        widthHandle.addEventListener("pointerup", onUp);
        widthHandle.addEventListener("pointercancel", onUp);
      });
    }

    if (heightHandle) {
      heightHandle.addEventListener("pointerdown", (event) => {
        event.preventDefault();
        face.classList.add("resizing");
        heightHandle.setPointerCapture(event.pointerId);
        const log = document.getElementById("event-log");
        const startY = event.clientY;
        const startH = log ? log.clientHeight : 184;
        const onMove = (ev) => {
          // Drag handle sits above the log; drag down grows height.
          applyLogHeight(startH + (ev.clientY - startY));
        };
        const onUp = (ev) => {
          face.classList.remove("resizing");
          try {
            heightHandle.releasePointerCapture(ev.pointerId);
          } catch (_err) {
            /* ignore */
          }
          heightHandle.removeEventListener("pointermove", onMove);
          heightHandle.removeEventListener("pointerup", onUp);
          heightHandle.removeEventListener("pointercancel", onUp);
          syncEventLog(events.filter((e) => (e.seq || 0) <= cursor));
        };
        heightHandle.addEventListener("pointermove", onMove);
        heightHandle.addEventListener("pointerup", onUp);
        heightHandle.addEventListener("pointercancel", onUp);
      });
    }
  }
  wireFaceplateResizers();

  function keyboardTargetIsEditable(target) {
    return keyboardTargetIsEditableMod(target);
  }
  window.addEventListener("keydown", (event) => {
    if (keyboardTargetIsEditable(event.target)) return;
    const action = resolvePlantKeyAction(event.key, {
      helpOpen: isHelpOpen(helpOverlay),
      evaluateSelected: selectedBayId === "evaluate",
    });
    if (!action) return;
    // Note: help text lists H for back; avoid clashing with ? help — use comma/arrows.
    if (action === "toggleHelp") {
      event.preventDefault();
      toggleHelp();
      return;
    }
    if (action === "closeHelp") {
      event.preventDefault();
      closeHelp();
      return;
    }
    if (action === "togglePlay") {
      event.preventDefault();
      togglePlay();
      return;
    }
    if (action === "stepForward") {
      event.preventDefault();
      stepForward();
      return;
    }
    if (action === "stepBackward") {
      event.preventDefault();
      stepBackward();
      return;
    }
    if (action === "evalScrollDown") {
      if (scrollEvalSheetTable(3)) event.preventDefault();
      return;
    }
    if (action === "evalScrollUp") {
      if (scrollEvalSheetTable(-3)) {
        event.preventDefault();
        return;
      }
      event.preventDefault();
      goUpLevel();
      return;
    }
    if (action === "evalFocusPrev") {
      if (cycleEvalFocusSheet(-1)) event.preventDefault();
      return;
    }
    if (action === "evalFocusNext") {
      if (cycleEvalFocusSheet(1)) event.preventDefault();
      return;
    }
    if (action === "goUp") {
      event.preventDefault();
      goUpLevel();
      return;
    }
    if (action === "goHome") {
      event.preventDefault();
      goHome();
      return;
    }
    if (action === "goEnd") {
      event.preventDefault();
      goEnd();
      return;
    }
    if (action === "speedUp") {
      event.preventDefault();
      bumpSpeed(0.25);
      return;
    }
    if (action === "speedDown") {
      event.preventDefault();
      bumpSpeed(-0.25);
      return;
    }
    if (action === "escapeUp") {
      event.preventDefault();
      if (canGoUp()) goUpLevel();
    }
  });

  window.addEventListener("resize", resize);
  resize();
  const clock = new THREE.Clock();
  let rafId = 0;
  let disposed = false;
  function animate() {
    if (disposed) return;
    rafId = requestAnimationFrame(animate);
    const dt = clock.getDelta();
    tickBeltZebra(
      beltMarks,
      beltDeckBounds(beltDeck),
      dt,
      beltAnimRate(speed, beltIntensity),
    );
    tickDurationRainChips(durationRainChips, entityMeshes, dt);
    if (atRoot()) tickFieldStringFlights(dt);
    for (const mesh of entityMeshes.values()) {
      tickEntityLerp(mesh, dt);
    }
    if (atRoot()) {
      tickRootPlantOverlays({
        bayActivityPanels,
        flushBayPanelPaint,
        ppPreviewPanels,
        events,
        cursor,
        projectL0,
        paintPreprocessorPreviews,
        ingressScanBySheet,
        renderFrameLight: () => renderFrame({ light: true }),
        tickIngressScanner,
        ingressScanBeamT,
      });
    }
    // Re-apply hover after bay visuals overwrite emissive each scrub frame.
    if (hoveredMesh) applyHoverVisual(hoveredMesh);
    tickCameraTween(performance.now());
    updateAnimIdleChrome();
    orbit.update();
    renderer.render(scene, camera);
  }
  animate();

  function dispose() {
    disposed = true;
    if (rafId) cancelAnimationFrame(rafId);
    stopPlay();
    try {
      orbit.dispose();
    } catch (_e) {
      /* ignore */
    }
    try {
      renderer.dispose();
      if (renderer.domElement && renderer.domElement.parentNode) {
        renderer.domElement.parentNode.removeChild(renderer.domElement);
      }
    } catch (_e) {
      /* ignore */
    }
    if (window.__factory3dDemo === demoApi) {
      delete window.__factory3dDemo;
    }
  }

  const demoApi = {
    selectBay,
    exitRoomView,
    enterBayRoom,
    flyToOverview,
    loadCatalog,
    loadSample,
    dispose,
  };
  window.__factory3dDemo = demoApi;
  return demoApi;
}
