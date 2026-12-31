/** Pointer picking on the canvas: hover highlight and double-click to open. */
import * as THREE from "three";
import {
  atRoot,
  focusParent,
  selectedBayId,
  type Location,
} from "../domain/location.ts";
import { SINK_STATION_IDS, STAGE_BAYS } from "../domain/plantBays.ts";
import { pickDblclickHit, resolveDblclickTarget } from "../domain/plantPick.ts";
import type { ProjectedL0State, SpanNode } from "../types/index.ts";
import {
  applyHoverVisual,
  clearHoverVisual,
  clickableRaycastObjects,
  pointerFromClient,
} from "./plantHover.ts";
import type { CameraRigHandle } from "./sceneRegistry.ts";
import type { BayWalls } from "./pools/bayWalls.ts";
import type { SheetPackets } from "./pools/sheetPackets.ts";
import type { Stations } from "./pools/stations.ts";
import type { PlantLayout } from "./plantLayout.ts";

type FoundSpan = SpanNode | null | undefined;

export type PickEvent = Pick<
  MouseEvent,
  "clientX" | "clientY" | "buttons" | "preventDefault"
>;

/** The part of the canvas picking listens on. */
export interface PickCanvas {
  addEventListener(
    type: "dblclick" | "pointermove" | "pointerleave",
    listener: (event: PickEvent) => void,
    options: AddEventListenerOptions,
  ): void;
  getBoundingClientRect(): Pick<DOMRect, "left" | "top" | "width" | "height">;
}

export function wirePicking({
  stage,
  cursor: currentCursor,
  location,
  layout,
  walls,
  stations,
  entities,
  queries,
  onOpenBay,
  onOpenSpan,
  onHover,
}: {
  stage: { canvas: PickCanvas; camera: CameraRigHandle["camera"] };
  cursor: () => number;
  location: () => Location;
  layout: Pick<PlantLayout, "kindTracks" | "includesEvaluate" | "hitMeshes">;
  walls: Pick<BayWalls, "panels">;
  stations: Pick<Stations, "meshes">;
  entities: Pick<SheetPackets, "meshes">;
  queries: {
    fileSpanForSheet: (sheetId: string | undefined, cursor: number) => FoundSpan;
    firstSpanOfKind: (kind: string, cursor: number, parent: null) => FoundSpan;
    findKindUnder: (kind: string, cursor: number, parent: string | null) => FoundSpan;
    projectL0: (cursor: number) => Pick<ProjectedL0State, "locations">;
  };
  onOpenBay: (bayId: string) => void;
  onOpenSpan: (node: FoundSpan) => void;
  onHover: (clickable: boolean) => void;
}) {
  const { canvas } = stage;
  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  let hovered: THREE.Object3D | null = null;

  function mainBayIds() {
    const ids = [
      "ingress",
      STAGE_BAYS.split,
      "collector",
      ...layout.kindTracks,
      ...SINK_STATION_IDS,
    ];
    if (layout.includesEvaluate) ids.push("evaluate");
    return new Set(ids);
  }

  function hitAt({ clientX, clientY }: PickEvent, objects: THREE.Object3D[]) {
    pointerFromClient(clientX, clientY, canvas.getBoundingClientRect(), pointer);
    raycaster.setFromCamera(pointer, stage.camera);
    return pickDblclickHit(raycaster.intersectObjects(objects, false), {
      atRoot: atRoot(location()),
      mainBayIds: mainBayIds(),
    });
  }

  function setHovered(mesh: THREE.Object3D | null) {
    if (hovered === mesh) return;
    clearHoverVisual(hovered, { selectedBayId: selectedBayId(location()) });
    hovered = mesh || null;
    if (hovered) applyHoverVisual(hovered);
    onHover(Boolean(hovered));
  }

  function open(event: PickEvent) {
    event.preventDefault();
    const hit = hitAt(event, [
      ...[...walls.panels.values()].map((panel) => panel.mesh),
      ...layout.hitMeshes,
      ...stations.meshes.values(),
      ...entities.meshes.values(),
    ]);
    if (!hit) return;
    const parent = focusParent(location());
    const cursor = currentCursor();
    const target = resolveDblclickTarget(hit.object.userData, {
      atRoot: atRoot(location()),
      plantIncludesEvaluate: layout.includesEvaluate,
      fileNodeForSheet: (sheetId) => queries.fileSpanForSheet(sheetId, cursor),
      firstSpan: (kind) => queries.firstSpanOfKind(kind, cursor, null),
      spanUnderFocus: (kind) => queries.findKindUnder(kind, cursor, parent),
      firstSheetId: () => Object.keys(queries.projectL0(cursor).locations)[0],
    });
    if (!target) return;
    if (target.action === "selectBay") onOpenBay(target.stationId!);
    else onOpenSpan(target.node);
  }

  const listeners = new AbortController();
  const { signal } = listeners;
  canvas.addEventListener("dblclick", open, { signal });
  canvas.addEventListener(
    "pointermove",
    (event) => {
      if (event.buttons) return; // dragging orbit
      const hit = hitAt(
        event,
        clickableRaycastObjects({
          bayActivityPanels: walls.panels,
          areaPadHitMeshes: layout.hitMeshes,
          stationMeshes: stations.meshes,
          entityMeshes: entities.meshes,
        }),
      );
      setHovered(hit ? hit.object : null);
    },
    { signal },
  );
  canvas.addEventListener(
    "pointerleave",
    () => {
      setHovered(null);
    },
    { signal },
  );

  return {
    /** Station paint overwrites emissive on every scrub frame. */
    reapplyHover() {
      if (hovered) applyHoverVisual(hovered);
    },
    dispose() {
      listeners.abort();
    },
  };
}

export type Picking = ReturnType<typeof wirePicking>;
