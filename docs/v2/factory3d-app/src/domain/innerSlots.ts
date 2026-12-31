// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

/**
 * Pure placement of a span node inside the plant room: the x/z slot and tint for
 * an event kind. `colorForId` resolves the station tint for located markers.
 */
import type { FactoryEventAttrs } from "../types/index.ts";
import { STAGE_BAYS, isCollectorBay, isKindBay } from "./plantBays.ts";

export interface InnerSlot {
  x: number;
  z: number;
  color: number;
}

export function innerSlotForKind(
  kind: string,
  attrs: Pick<FactoryEventAttrs, "bay"> | null | undefined,
  colorForId: (bayId: string) => number,
): InnerSlot {
  const bay = attrs?.bay != null ? String(attrs.bay) : null;
  // Located markers carry the bay explicitly; never dump them at the origin.
  if (kind === "omr.file.process.located") {
    if (bay === "ingress") return { x: -3.2, z: 0, color: 0x57534e };
    if (bay?.startsWith("pp.")) return { x: -0.8, z: 0, color: 0x1d4e89 };
    if (bay === STAGE_BAYS.split) return { x: 0.8, z: 0, color: 0x365314 };
    if (isCollectorBay(bay)) return { x: 2.0, z: 0, color: 0x166534 };
    if (bay && isKindBay(bay)) {
      return { x: 1.2, z: 0, color: colorForId(bay) };
    }
    if (bay === "evaluate") return { x: 3.4, z: 0.9, color: 0x6b21a8 };
    if (bay === "Results" || bay === "MultiMarked" || bay === "Errors") {
      return { x: 4.2, z: 0, color: 0x0f766e };
    }
    return { x: 0, z: 1.4, color: 0x64748b };
  }
  if (kind === "omr.file.read_image") return { x: -2.4, z: 0, color: 0x334155 };
  if (kind.startsWith("omr.file.preprocessor") || kind === "omr.file.preprocessing") {
    return { x: -0.8, z: 0, color: 0x1d4e89 };
  }
  if (kind.startsWith("omr.file.detection")) return { x: 0.8, z: 0, color: 0x365314 };
  if (kind.includes("threshold_calculation"))
    return { x: 1.6, z: -1.1, color: 0x854d0e };
  if (kind.startsWith("omr.file.interpretation"))
    return { x: 2.4, z: 0, color: 0x166534 };
  if (kind.startsWith("omr.file.evaluation"))
    return { x: 3.4, z: 0.9, color: 0x6b21a8 };
  if (kind.startsWith("omr.file.output_generation"))
    return { x: 3.4, z: -0.9, color: 0x0f766e };
  if (kind === "omr.directory.setup" || kind.startsWith("omr.directory.setup.")) {
    return { x: -3.2, z: 0, color: 0x57534e };
  }
  return { x: 0, z: 1.4, color: 0x64748b };
}
