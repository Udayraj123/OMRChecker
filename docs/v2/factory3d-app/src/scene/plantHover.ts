/**
 * Hover highlight for plant meshes / bay panels.
 * Boot owns hoveredMesh state and raycaster; this module mutates materials.
 */
import * as THREE from "three";

const PANEL_HOVER_HEX = 0xbfdbfe;
const PANEL_REST_HEX = 0xffffff;
const EMISSIVE_HOVER_HEX = 0x38bdf8;

/** The `userData` keys hovering reads and writes. */
interface HoverData {
  kind?: unknown;
  stationId?: unknown;
  _hoverLit?: boolean;
  _hoverBaseEmissive?: number;
  _hoverBaseEmissiveColor?: number;
}

type EmissiveMaterial = Pick<
  THREE.MeshStandardMaterial,
  "emissive" | "emissiveIntensity"
>;

function materialOf(mesh: THREE.Object3D): unknown {
  return "material" in mesh ? mesh.material : null;
}

function hasColor(material: unknown): material is { color: THREE.Color } {
  return (
    typeof material === "object" &&
    material !== null &&
    "color" in material &&
    Boolean(material.color)
  );
}

function isEmissive(material: unknown): material is EmissiveMaterial {
  return (
    typeof material === "object" &&
    material !== null &&
    "emissive" in material &&
    Boolean(material.emissive)
  );
}

export function clearHoverVisual(
  mesh: THREE.Object3D | null | undefined,
  { selectedBayId = null }: { selectedBayId?: string | null } = {},
) {
  if (!mesh?.userData) return;
  const data: HoverData = mesh.userData;
  const kind = data.kind;
  const material = materialOf(mesh);
  if (kind === "bayPanel") {
    const inRoom = selectedBayId === data.stationId;
    mesh.scale.set(inRoom ? 1.12 : 1, inRoom ? 1.12 : 1, 1);
    if (hasColor(material)) material.color.setHex(PANEL_REST_HEX);
  } else if (data._hoverLit && isEmissive(material)) {
    material.emissiveIntensity = data._hoverBaseEmissive || 0;
    if (data._hoverBaseEmissiveColor != null) {
      material.emissive.setHex(data._hoverBaseEmissiveColor);
    }
    data._hoverLit = false;
  }
}

export function applyHoverVisual(mesh: THREE.Object3D | null | undefined) {
  if (!mesh?.userData) return;
  const data: HoverData = mesh.userData;
  const kind = data.kind;
  const material = materialOf(mesh);
  if (kind === "bayPanel") {
    mesh.scale.set(1.1, 1.1, 1);
    if (hasColor(material)) material.color.setHex(PANEL_HOVER_HEX);
    return;
  }
  if (isEmissive(material)) {
    if (!data._hoverLit) {
      data._hoverBaseEmissive = material.emissiveIntensity || 0;
      data._hoverBaseEmissiveColor = material.emissive.getHex();
      data._hoverLit = true;
    }
    material.emissive.setHex(EMISSIVE_HOVER_HEX);
    material.emissiveIntensity = Math.max(data._hoverBaseEmissive || 0, 0.75);
  }
}

/** NDC pointer from a client pixel over the canvas. */
export function pointerFromClient<T extends { x: number; y: number }>(
  clientX: number,
  clientY: number,
  rect: Pick<DOMRect, "left" | "top" | "width" | "height">,
  out: T,
): T {
  out.x = ((clientX - rect.left) / rect.width) * 2 - 1;
  out.y = -((clientY - rect.top) / rect.height) * 2 + 1;
  return out;
}

/** Collect clickable plant meshes for raycasts. */
export function clickableRaycastObjects({
  bayActivityPanels,
  areaPadHitMeshes,
  stationMeshes,
  entityMeshes,
}: {
  bayActivityPanels: ReadonlyMap<string, { mesh: THREE.Object3D }>;
  areaPadHitMeshes: readonly THREE.Object3D[];
  stationMeshes: ReadonlyMap<string, THREE.Object3D>;
  entityMeshes: ReadonlyMap<string, THREE.Object3D>;
}): THREE.Object3D[] {
  return [
    ...[...bayActivityPanels.values()].map((panel) => panel.mesh),
    ...areaPadHitMeshes,
    ...stationMeshes.values(),
    ...entityMeshes.values(),
  ];
}
