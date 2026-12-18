/**
 * Scrub / play timing helpers — pure interval and cursor math.
 * Boot owns rAF, flipbook advance, and renderFrame side effects.
 */

/** Play-tick interval (ms) for scrub vs field-flipbook room mode. */
export function playTickIntervalMs(flipbookMode, speed, dwellS) {
  const s = Math.max(Number(speed) || 0.25, 0.25);
  if (flipbookMode) return Math.max(90, 420 / s);
  return Math.max(28, (120 * (Number(dwellS) || 1)) / s);
}

/** Clamp playback speed to 0.25…4 in quarter steps. */
export function clampPlaySpeed(speed, delta = 0) {
  const next = Math.max(0.25, Math.min(4, Number(speed) + Number(delta || 0)));
  return Math.round(next * 4) / 4;
}

export function stepCursor(cursor, maxSeq, delta) {
  const next = Number(cursor) + Number(delta);
  return Math.max(0, Math.min(Number(maxSeq) || 0, next));
}

/** When starting play at EOF, wrap to 0 unless flipbook mode handles it. */
export function playStartCursor(
  cursor,
  maxSeq,
  { flipbookActive = false } = {},
) {
  if (flipbookActive) return cursor;
  if (Number(cursor) >= Number(maxSeq) && Number(maxSeq) > 0) return 0;
  return cursor;
}

/**
 * HUD label for plant motion chrome.
 * @returns {"play" | "settling" | "idle"}
 */
export function animIdleLabel(playing, busy) {
  if (playing) return "play";
  if (busy) return "settling";
  return "idle";
}

export function animIdleTitle(label) {
  if (label === "idle") {
    return "Plant motion settled (packets, ingress scan, PP wipe, flights, swords, camera)";
  }
  if (label === "play") return "Playback running";
  return "Packets / ingress scan / PP wipe / flights / swords still moving";
}

/** Advance mesh along multi-point divert path when near the current target. */
export function advanceEntityPathTarget(mesh, near = 0.12) {
  const path = mesh && mesh.userData && mesh.userData.path;
  if (!path || path.length <= 1 || !mesh.userData.target) return false;
  const idx = mesh.userData.pathIndex || 0;
  if (idx >= path.length - 1) return false;
  if (mesh.position.distanceTo(mesh.userData.target) >= near) return false;
  mesh.userData.pathIndex = idx + 1;
  mesh.userData.target = path[idx + 1].clone();
  return true;
}

/** Lerp one entity toward its target; returns true if still moving. */
export function tickEntityLerp(
  mesh,
  dt,
  { rainLerp = 6, packetLerp = 9 } = {},
) {
  if (!mesh || !mesh.userData || !mesh.userData.target) return false;
  const lerpRate = mesh.userData.rainId ? rainLerp : packetLerp;
  mesh.position.lerp(mesh.userData.target, 1 - Math.exp(-lerpRate * dt));
  advanceEntityPathTarget(mesh);
  return mesh.position.distanceTo(mesh.userData.target) > 0.08;
}

/**
 * Tick duration-rain chips; removes expired ones from `chips` and `entityMeshes`.
 */
export function tickDurationRainChips(chips, entityMeshes, dt) {
  for (let i = chips.length - 1; i >= 0; i -= 1) {
    const chip = chips[i];
    chip.userData.ttl -= dt;
    if (chip.userData.target) {
      chip.position.lerp(chip.userData.target, 1 - Math.exp(-6 * dt));
    }
    if (chip.userData.ttl <= 0) {
      chip.parent && chip.parent.remove(chip);
      if (entityMeshes && chip.userData.rainId) {
        entityMeshes.delete(chip.userData.rainId);
      }
      chips.splice(i, 1);
    }
  }
}

/** True if any entity still has unfinished path / distant target. */
export function entitiesStillMoving(entityMeshes, near = 0.08) {
  for (const mesh of entityMeshes.values()) {
    const target = mesh.userData && mesh.userData.target;
    if (!target) continue;
    if (mesh.position.distanceTo(target) > near) return true;
    const path = mesh.userData.path;
    if (path && (mesh.userData.pathIndex || 0) < path.length - 1) return true;
  }
  return false;
}
