/** Joins scene and plant: what to render, the refs it mutates, per-frame steps. */
import { flushSync } from "@react-three/fiber";
import type * as THREE from "three";
import type { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { createStore } from "zustand/vanilla";
import type { createFreeFly } from "./freeFly.ts";
import type { Topology } from "./topology.ts";

export type BoxMesh = THREE.Mesh<THREE.BoxGeometry, THREE.MeshStandardMaterial>;
export type PanelMesh = THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>;
export type BeamMesh = THREE.Mesh<THREE.BoxGeometry, THREE.MeshBasicMaterial>;

/** A canvas-textured plane, listed once and kept for the life of the canvas. */
export interface PanelSpec {
  bayId: string;
  texture: THREE.CanvasTexture;
  plane: [number, number];
  side?: THREE.Side;
  depthWrite?: boolean;
  renderOrder?: number;
}

export interface SceneContent {
  topology: Topology | null;
  walls: readonly PanelSpec[];
  previews: readonly PanelSpec[];
}

export interface BadgeHandle {
  sprite: THREE.Sprite;
  count: number;
  paint(text: string): void;
}

export interface CameraRigHandle {
  camera: THREE.PerspectiveCamera;
  canvas: HTMLCanvasElement;
  orbit: OrbitControls;
  freeFly: ReturnType<typeof createFreeFly>;
  overview: { position: THREE.Vector3; target: THREE.Vector3; fov: number };
  /** Snap back to the overview without a tween. */
  resetView(): void;
}

/** Per-frame work of the plant, by the component that runs it. */
export interface FrameSteps {
  packets(dt: number): void;
  room(dt: number, elapsed: number): void;
  flights(dt: number): void;
  overlays(): void;
  hover(): void;
  camera(): void;
  indicator(): void;
}

export function createSceneRegistry() {
  const content = createStore<SceneContent>()(() => ({
    topology: null,
    walls: [],
    previews: [],
  }));
  return {
    content,
    /** Render a content change now, so its refs are registered on return. */
    commit(patch: Partial<SceneContent>) {
      flushSync(() => {
        content.setState(patch);
      });
    },
    stations: new Map<string, BoxMesh>(),
    stationLabels: new Map<string, THREE.Sprite>(),
    badges: new Map<string, BadgeHandle>(),
    areaHits: new Map<string, BoxMesh>(),
    walls: new Map<string, PanelMesh>(),
    previews: new Map<string, PanelMesh>(),
    scanner: null as { beam: BeamMesh; depth: number } | null,
    /** Holds the meshes of a drilled span level. */
    innerLayer: null as THREE.Group | null,
    flightLayer: null as THREE.Group | null,
    roomLayer: null as THREE.Group | null,
    rig: null as CameraRigHandle | null,
    beltIntensity: 1,
    steps: null as FrameSteps | null,
  };
}

export type SceneRegistry = ReturnType<typeof createSceneRegistry>;
