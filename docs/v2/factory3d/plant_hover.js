/**
 * Hover highlight for plant meshes / bay panels.
 * Boot owns hoveredMesh state and raycaster; this module mutates materials.
 */

const PANEL_HOVER_HEX = 0xbfdbfe;
const PANEL_REST_HEX = 0xffffff;
const EMISSIVE_HOVER_HEX = 0x38bdf8;

export function clearHoverVisual(mesh, { selectedBayId = null } = {}) {
  if (!mesh || !mesh.userData) return;
  const kind = mesh.userData.kind;
  if (kind === "bayPanel") {
    const inRoom = selectedBayId === mesh.userData.stationId;
    mesh.scale.set(inRoom ? 1.12 : 1, inRoom ? 1.12 : 1, 1);
    if (mesh.material && mesh.material.color)
      mesh.material.color.setHex(PANEL_REST_HEX);
  } else if (
    mesh.userData._hoverLit &&
    mesh.material &&
    mesh.material.emissive
  ) {
    mesh.material.emissiveIntensity = mesh.userData._hoverBaseEmissive || 0;
    if (mesh.userData._hoverBaseEmissiveColor != null) {
      mesh.material.emissive.setHex(mesh.userData._hoverBaseEmissiveColor);
    }
    mesh.userData._hoverLit = false;
  }
}

export function applyHoverVisual(mesh) {
  if (!mesh || !mesh.userData) return;
  const kind = mesh.userData.kind;
  if (kind === "bayPanel") {
    mesh.scale.set(1.1, 1.1, 1);
    if (mesh.material && mesh.material.color)
      mesh.material.color.setHex(PANEL_HOVER_HEX);
    return;
  }
  if (mesh.material && mesh.material.emissive) {
    if (!mesh.userData._hoverLit) {
      mesh.userData._hoverBaseEmissive = mesh.material.emissiveIntensity || 0;
      mesh.userData._hoverBaseEmissiveColor = mesh.material.emissive.getHex();
      mesh.userData._hoverLit = true;
    }
    mesh.material.emissive.setHex(EMISSIVE_HOVER_HEX);
    mesh.material.emissiveIntensity = Math.max(
      mesh.userData._hoverBaseEmissive || 0,
      0.75,
    );
  }
}

/** NDC pointer from a client pixel over the canvas. */
export function pointerFromClient(clientX, clientY, rect, out) {
  out.x = ((clientX - rect.left) / rect.width) * 2 - 1;
  out.y = -((clientY - rect.top) / rect.height) * 2 + 1;
  return out;
}

/**
 * Collect clickable plant meshes for raycasts.
 * @param {{ bayActivityPanels: Map, areaPadHitMeshes: unknown[], stationMeshes: Map, entityMeshes: Map }} deps
 */
export function clickableRaycastObjects({
  bayActivityPanels,
  areaPadHitMeshes,
  stationMeshes,
  entityMeshes,
}) {
  return [
    ...[...bayActivityPanels.values()].map((panel) => panel.mesh),
    ...areaPadHitMeshes,
    ...stationMeshes.values(),
    ...entityMeshes.values(),
  ];
}
