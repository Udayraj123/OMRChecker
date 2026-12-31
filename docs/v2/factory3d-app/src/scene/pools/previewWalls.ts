/** Side-by-side pre|post image panels above the preprocessor junctions. */
import { PLANT_LOCATION, selectedBayId, type Location } from "../../domain/location.ts";
import type { FrameView } from "../pool.ts";
import type { PlantLayout } from "../plantLayout.ts";
import * as THREE from "three";
import { createAnimLedger } from "../../domain/animClock.ts";
import {
  createPreviewImageCache,
  latestPreprocessorPreviewsByBay,
  paintPreprocessorPreviewCanvas,
} from "../../paint/preprocessorPreview.ts";
import { createCanvasPanelSet } from "../canvasPanelSet.ts";
import type { PanelMesh, SceneRegistry } from "../sceneRegistry.ts";
import type { FactoryEvent, ProjectedLocations } from "../../types/index.ts";

const BELT_CANVAS = { width: 360, height: 200 };
const ROOM_CANVAS = { width: 520, height: 320 };

function createPanel(bayId: string) {
  const canvas = document.createElement("canvas");
  Object.assign(canvas, BELT_CANVAS);
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  return {
    bayId,
    canvas,
    ctx: canvas.getContext("2d")!,
    texture,
    anim: createAnimLedger(),
    activeKey: "",
    paintedKey: "",
    animActive: false,
    room: false,
  };
}

type PreviewPanel = ReturnType<typeof createPanel> & { mesh: PanelMesh };

function pose(panel: PreviewPanel, station: THREE.Vector3, inRoom: boolean) {
  const size = inRoom ? ROOM_CANVAS : BELT_CANVAS;
  const resized =
    panel.canvas.width !== size.width || panel.canvas.height !== size.height;
  if (resized) {
    Object.assign(panel.canvas, size);
    // A texture keeps the size of its first upload, so it is uploaded afresh.
    panel.texture.dispose();
    panel.paintedKey = "";
  }
  if (inRoom) {
    panel.mesh.scale.set(1.55, 1.55, 1);
    panel.mesh.position.set(station.x, 1.85, station.z + 0.35);
    panel.mesh.rotation.set(-0.35, 0, 0);
  } else {
    panel.mesh.scale.set(1, 1, 1);
    panel.mesh.position.set(station.x, 1.42, station.z + 1.02);
    panel.mesh.rotation.set(-0.2, 0, 0);
  }
}

export function createPreviewWalls({
  registry,
  layout,
}: {
  registry: Pick<SceneRegistry, "content" | "commit" | "walls" | "previews">;
  layout: Pick<PlantLayout, "junctionIds" | "positions">;
}) {
  const { panels, ensure } = createCanvasPanelSet(
    registry,
    "previews",
    createPanel,
    () => ({ plane: [1.45, 0.82] }),
  );
  const cache = createPreviewImageCache({ maxEntries: 64 });
  let shownLocation: Location = PLANT_LOCATION;
  let imageReady: (() => void) | null = null;
  // Re-paint when preview JPEGs finish decoding (avoid stuck gray / stale pre).
  cache.onUpdate?.(() => {
    for (const panel of panels.values()) panel.paintedKey = "";
    imageReady?.();
  });

  function place(location: Location) {
    shownLocation = location;
    const known = new Set(layout.junctionIds);
    for (const [bayId, panel] of panels) {
      const station = layout.positions[bayId];
      if (!station || !known.has(bayId)) {
        panel.mesh.visible = false;
        continue;
      }
      const inRoom = selectedBayId(shownLocation) === bayId;
      panel.room = inRoom;
      panel.mesh.visible = !selectedBayId(shownLocation) || inRoom;
      pose(panel, station, inRoom);
    }
  }

  function paint(locations: ProjectedLocations, eventsUpTo: readonly FactoryEvent[]) {
    const byBay = latestPreprocessorPreviewsByBay(eventsUpTo || []);
    const occupied = new Set(
      Object.values(locations || {}).filter((bay) => String(bay).startsWith("pp.")),
    );
    // Ensure panels exist for junctions that already emitted previews.
    for (const bayId of byBay.keys()) {
      if (layout.junctionIds.includes(bayId)) ensure(bayId);
    }
    for (const bayId of layout.junctionIds) {
      if (!byBay.has(bayId) && !panels.has(bayId)) continue;
      const panel = ensure(bayId);
      if (!panel.mesh.visible && selectedBayId(shownLocation) !== bayId) continue;
      // Latch latest finished pre|post until a newer finish overrides — do not
      // clear when the sheet leaves after apply_transform / next preprocessor.
      const preview = byBay.get(bayId) || null;
      panel.activeKey = preview
        ? `${preview.sheetId}|${preview.seq}|${preview.steps.length}`
        : "empty";
      panel.animActive = occupied.has(bayId);
      const inRoom = selectedBayId(shownLocation) === bayId;
      const paintKey = `${panel.activeKey}|${inRoom}|${panel.animActive}`;
      // A live wipe moves every frame; an idle panel only needs one paint.
      if (!panel.animActive && paintKey === panel.paintedKey) continue;
      panel.paintedKey = paintKey;
      paintPreprocessorPreviewCanvas(panel.ctx, panel.canvas, {
        preview,
        cache,
        active: panel.animActive,
        room: inRoom,
        birth: panel.anim.birthOf("previewIntro", panel.activeKey),
      });
      panel.texture.needsUpdate = true;
    }
  }

  return {
    panels,
    cache,
    place,
    paint,
    apply({ location, locations, shownEvents }: FrameView) {
      // Walls do not place while drilled in, so the location is taken here too.
      shownLocation = location;
      paint(locations, shownEvents);
    },
    release() {
      cache.clear?.();
    },
    onImageReady(listener: () => void) {
      imageReady = listener;
    },
    /** A wipe is live: a sheet sits in a pp.* bay, or an intro is running. */
    get busy() {
      return [...panels.values()].some(
        (panel) => panel.animActive || panel.anim.isAnimating(),
      );
    },
  };
}

export type PreviewWalls = ReturnType<typeof createPreviewWalls>;
