/**
 * Scrub / play timing helpers — pure interval and cursor math.
 * Boot owns rAF, flipbook advance, and renderFrame side effects.
 */

import type { Vector3 } from "three";

interface EntityUserData {
  path?: Vector3[];
  pathIndex?: number;
  target?: Vector3;
  rainId?: string;
}

export interface MovingEntity {
  position: Pick<Vector3, "distanceTo" | "lerp">;
  userData: EntityUserData;
}

/** Short-lived duration marker; `ttl` is its remaining seconds. */
export interface RainChip extends MovingEntity {
  userData: EntityUserData & { ttl?: number };
  parent?: { remove(child: RainChip): unknown } | null;
}

export type AnimIdleState = "play" | "settling" | "idle";

/** Play-tick interval (ms) while scrubbing the plant; rooms pace per step. */
export function playTickIntervalMs(speed: number, dwellS: number): number {
  const s = Math.max(Number(speed) || 0.25, 0.25);
  return Math.max(28, (120 * (Number(dwellS) || 1)) / s);
}

/** Clamp playback speed to 0.25…4 in quarter steps. */
export function clampPlaySpeed(speed: number, delta = 0): number {
  const next = Math.max(0.25, Math.min(4, Number(speed) + Number(delta || 0)));
  return Math.round(next * 4) / 4;
}

export function stepCursor(cursor: number, maxSeq: number, delta: number): number {
  const next = Number(cursor) + Number(delta);
  return Math.max(0, Math.min(Number(maxSeq) || 0, next));
}

/** When starting play at EOF, wrap to 0 unless flipbook mode handles it. */
export function playStartCursor(
  cursor: number,
  maxSeq: number,
  { flipbookActive = false }: { flipbookActive?: boolean } = {},
): number {
  if (flipbookActive) return cursor;
  if (Number(cursor) >= Number(maxSeq) && Number(maxSeq) > 0) return 0;
  return cursor;
}

/**
 * HUD label for plant motion chrome.
 */
export function animIdleLabel(playing: boolean, busy: boolean): AnimIdleState {
  if (playing) return "play";
  if (busy) return "settling";
  return "idle";
}

export function animIdleTitle(label: AnimIdleState): string {
  if (label === "idle") {
    return "Plant motion settled (packets, ingress scan, PP wipe, flights, swords, camera)";
  }
  if (label === "play") return "Playback running";
  return "Packets / ingress scan / PP wipe / flights / swords still moving";
}

/** Advance mesh along multi-point divert path when near the current target. */
function advanceEntityPathTarget(
  mesh: MovingEntity | null | undefined,
  near = 0.12,
): boolean {
  const path = mesh?.userData?.path;
  if (!path || path.length <= 1 || !mesh.userData.target) return false;
  const idx = mesh.userData.pathIndex || 0;
  if (idx >= path.length - 1) return false;
  if (mesh.position.distanceTo(mesh.userData.target) >= near) return false;
  mesh.userData.pathIndex = idx + 1;
  mesh.userData.target = path[idx + 1]!.clone();
  return true;
}

/** Lerp one entity toward its target; returns true if still moving. */
export function tickEntityLerp(
  mesh: MovingEntity | null | undefined,
  dt: number,
  { rainLerp = 6, packetLerp = 9 }: { rainLerp?: number; packetLerp?: number } = {},
): boolean {
  if (!mesh?.userData?.target) return false;
  const lerpRate = mesh.userData.rainId ? rainLerp : packetLerp;
  mesh.position.lerp(mesh.userData.target, 1 - Math.exp(-lerpRate * dt));
  advanceEntityPathTarget(mesh);
  return mesh.position.distanceTo(mesh.userData.target) > 0.08;
}

/**
 * Tick duration-rain chips; removes expired ones from `chips` and `entityMeshes`.
 */
export function tickDurationRainChips(
  chips: RainChip[],
  entityMeshes: { delete(id: string): unknown } | null | undefined,
  dt: number,
): void {
  for (let i = chips.length - 1; i >= 0; i -= 1) {
    const chip = chips[i]!;
    chip.userData.ttl! -= dt;
    if (chip.userData.target) {
      chip.position.lerp(chip.userData.target, 1 - Math.exp(-6 * dt));
    }
    if (chip.userData.ttl! <= 0) {
      if (chip.parent) chip.parent.remove(chip);
      if (entityMeshes && chip.userData.rainId) {
        entityMeshes.delete(chip.userData.rainId);
      }
      chips.splice(i, 1);
    }
  }
}

/** True if any entity still has unfinished path / distant target. */
export function entitiesStillMoving(
  entityMeshes: { values(): Iterable<MovingEntity> },
  near = 0.08,
): boolean {
  for (const mesh of entityMeshes.values()) {
    const target = mesh.userData?.target;
    if (!target) continue;
    if (mesh.position.distanceTo(target) > near) return true;
    const path = mesh.userData.path;
    if (path && (mesh.userData.pathIndex || 0) < path.length - 1) return true;
  }
  return false;
}
