/** Canvas wall panels above the kind, collector and evaluate bays. */
import {
  atRoot,
  inBubblesRoom,
  selectedBayId,
  PLANT_LOCATION,
  type Location,
} from "../../domain/location.ts";
import { paintFieldFlipbookPage } from "../../paint/fieldFlipbook.ts";
import type { BayActivityDriver } from "../../domain/bayActivity.ts";
import type { ProjectedL0State } from "../../types/index.ts";
import type { FrameView } from "../pool.ts";
import type { PlantLayout } from "../plantLayout.ts";
import * as THREE from "three";
import { createAnimLedger } from "../../domain/animClock.ts";
import { evaluateHudSummary } from "../../domain/bayActivity.ts";
import {
  paintBayActivityPanel,
  panelAnimating,
  type BayPanel,
} from "../../paint/bayPanelPaint.ts";
import { createCanvasPanelSet } from "../canvasPanelSet.ts";
import type { PanelMesh, SceneRegistry } from "../sceneRegistry.ts";
import type { FactoryEvent } from "../../types/index.ts";
import type { PreviewWalls } from "./previewWalls.ts";
import {
  bayWallLabelPose,
  bayWallPanelHeight,
  bayWallPanelPose,
} from "../../domain/l0Packets.ts";
import { STAGE_BAYS, locatedBay, wallBayIds } from "../../domain/plantBays.ts";
import { runHasEnteredKindBays } from "../../domain/wallEntry.ts";

/** Paint state of one wall plus its plane and debounce timer. */
type WallPanel = BayPanel & {
  mesh: PanelMesh;
  texture: THREE.CanvasTexture;
  lastPaintAt: number;
  paintTimer: ReturnType<typeof setTimeout> | null;
  pendingCursor: number;
};

/** Paint state of one wall; the scene renders the plane showing its texture. */
function createPanel(bayId: string): Omit<WallPanel, "mesh"> {
  const canvas = document.createElement("canvas");
  // Evaluate scoreboard is the outside wall — larger canvas + plane so lanes fit.
  const isEvaluate = bayId === "evaluate";
  canvas.width = isEvaluate ? 860 : 520;
  canvas.height = isEvaluate ? 580 : 360;
  const texture = new THREE.CanvasTexture(canvas);
  texture.minFilter = THREE.LinearFilter;
  texture.magFilter = THREE.LinearFilter;
  return {
    bayId,
    canvas,
    ctx: canvas.getContext("2d")!,
    texture,
    slashes: [],
    lastCursor: -1,
    lastSignalCount: 0,
    lastPaintAt: 0,
    paintTimer: null,
    pendingEvents: null,
    pendingCursor: -1,
    thrSwipeKey: "",
    anim: createAnimLedger(),
    comboDelta: null,
    comboSeq: -1,
    scoreboardKey: "",
  };
}

function cancelPendingPaint(panel: WallPanel) {
  if (panel.paintTimer == null) return;
  clearTimeout(panel.paintTimer);
  panel.paintTimer = null;
}

export function createBayWalls({
  registry,
  layout,
  stationLabels,
  previews,
  projectL0,
  activity,
  lowConfidenceBelow,
}: {
  registry: Pick<SceneRegistry, "content" | "commit" | "walls" | "previews">;
  layout: Pick<PlantLayout, "positions" | "kindTracks" | "includesEvaluate">;
  stationLabels: ReadonlyMap<string, THREE.Object3D>;
  previews: Pick<PreviewWalls, "place">;
  projectL0: (seq: number) => ProjectedL0State;
  /** The bay paint rules in force; they load after the plant mounts. */
  activity: () => BayActivityDriver;
  lowConfidenceBelow: () => number;
}) {
  /** The last view, for paints that run between repaints. */
  let view: FrameView | null = null;
  const { panels, ensure } = createCanvasPanelSet(
    registry,
    "walls",
    createPanel,
    (bayId) => ({
      plane: [bayId === "evaluate" ? 3.55 : 2.35, bayWallPanelHeight(bayId)],
      side: THREE.DoubleSide,
      depthWrite: false,
      renderOrder: 3,
    }),
  );
  const wallIds = () =>
    wallBayIds({
      includeEvaluate: layout.includesEvaluate,
      kindTracks: layout.kindTracks,
    });

  function place(location: Location = view?.location ?? PLANT_LOCATION) {
    const active = new Set(wallIds());
    const candidates = new Set([
      ...panels.keys(),
      ...layout.kindTracks,
      STAGE_BAYS.collector,
      STAGE_BAYS.evaluate,
    ]);
    for (const bayId of candidates) {
      if (!active.has(bayId)) {
        const existing = panels.get(bayId);
        if (existing) existing.mesh.visible = false;
        continue;
      }
      const panel = ensure(bayId);
      const station = layout.positions[bayId];
      panel.mesh.visible = Boolean(station);
      if (!station) continue;
      // Slightly higher + further out so room zoom does not clip top/bottom edges.
      // Every wall bay has a pose.
      const pose = bayWallPanelPose(bayId, station)!;
      panel.mesh.position.set(pose.x, pose.y, pose.z);
      panel.mesh.rotation.set(pose.rotX, 0, 0);
      const tag = stationLabels.get(bayId);
      const labelPose = bayWallLabelPose(bayId, station);
      if (tag && labelPose) tag.position.set(labelPose.x, labelPose.y, labelPose.z);
    }
    previews.place(location);
  }

  function flush(panel: WallPanel) {
    if (!panel.pendingEvents || !view) return;
    const { events, location, cursor, roomBook } = view;
    const driver = activity();
    paintBayActivityPanel(panel, panel.pendingEvents, panel.pendingCursor, {
      bayActivityDriver: driver,
      events,
      activeKindTracks: layout.kindTracks,
      bubblesRoomSelected: () => inBubblesRoom(location),
      fieldFlipbook: roomBook,
      paintFieldFlipbookPage: (ctx, page, plot, eventsUpTo) =>
        paintFieldFlipbookPage(ctx, page, plot, eventsUpTo, {
          book: roomBook,
          cursor,
          layersForBay: (upTo, bay) => driver.layersForBay(upTo, bay),
          meanBarBinSize: driver.meanBarBinSize,
        }),
      runHasEnteredKindBays: (eventsUpTo: readonly FactoryEvent[]) =>
        runHasEnteredKindBays(eventsUpTo, { locatedBay }),
      projectL0,
      defaultLowConfidenceBelow: lowConfidenceBelow,
    });
    panel.lastPaintAt = performance.now();
  }

  /** Paint now, or once the host's plot debounce has passed. */
  function schedule(panel: WallPanel, { force = false }: { force?: boolean } = {}) {
    const debounce = activity().plotDebounceMs;
    const now = performance.now();
    if (force || debounce <= 0 || now - panel.lastPaintAt >= debounce) {
      cancelPendingPaint(panel);
      flush(panel);
      return;
    }
    if (panel.paintTimer != null) return;
    const wait = Math.max(0, debounce - (now - panel.lastPaintAt));
    panel.paintTimer = setTimeout(() => {
      panel.paintTimer = null;
      flush(panel);
    }, wait);
  }

  function sync({ location, shownEvents, cursor, playing, force }: FrameView) {
    if (!atRoot(location)) {
      for (const panel of panels.values()) {
        panel.mesh.visible = false;
        cancelPendingPaint(panel);
      }
      return;
    }
    place(location);
    for (const bayId of wallIds()) {
      const panel = ensure(bayId);
      // Room mode: only the entered bay's wall stays lit.
      const selected = selectedBayId(location);
      panel.mesh.visible = !selected || selected === bayId;
      panel.pendingEvents = shownEvents;
      panel.pendingCursor = cursor;
      const layers = activity().layersForBay(shownEvents, bayId);
      const signalCount = layers.reduce((n, layer) => n + layer.signals.length, 0);
      const hasThr = layers.some((layer) =>
        layer.cuts.some((cut) => cut.label === "thr"),
      );
      const grew =
        signalCount !== panel.lastSignalCount ||
        Boolean(hasThr) !== Boolean(panel.thrSwipeKey);
      // Seek/step and plot growth paint immediately; idle scrub can debounce.
      schedule(panel, { force: force || !playing || grew });
    }
  }

  function applyRoomFocus(location: Location) {
    const selected = selectedBayId(location);
    for (const [id, panel] of panels) {
      panel.mesh.visible = atRoot(location) && (!selected || selected === id);
      const scale = selected === id ? 1.12 : 1;
      panel.mesh.scale.set(scale, scale, 1);
    }
  }

  return {
    panels,
    place,
    flush,
    apply(next: FrameView) {
      view = next;
      applyRoomFocus(next.location);
      sync(next);
    },
    clear() {
      view = null;
      for (const panel of panels.values()) {
        panel.lastSignalCount = 0;
        panel.lastCursor = -1;
        panel.slashes = [];
        panel.lastPaintAt = 0;
        panel.pendingEvents = null;
        panel.pendingCursor = -1;
        panel.thrSwipeKey = "";
        panel.anim.clear();
        cancelPendingPaint(panel);
      }
    },
    signalLayers(eventsUpTo: readonly FactoryEvent[]) {
      return wallIds().flatMap((bayId) => activity().layersForBay(eventsUpTo, bayId));
    },
    hudSummary(eventsUpTo: readonly FactoryEvent[]) {
      return evaluateHudSummary(activity(), eventsUpTo);
    },
    get busy() {
      return [...panels.values()].some(panelAnimating);
    },
  };
}

export type BayWalls = ReturnType<typeof createBayWalls>;
