// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

/**
 * Where each field's bubbles sit on the collector-room floor. Python reports
 * pixel centres on the processed sheet plus the sheet size; this module turns
 * them into sheet fractions so the floor can be any size or texture resolution.
 */

export interface SheetFrame {
  width: number;
  height: number;
}

/** A point on the sheet as fractions of its width (`u`) and height (`v`). */
export interface SheetPoint {
  u: number;
  v: number;
}

export interface FieldBubble extends SheetPoint {
  name: string;
  /** The answer letter the bubble stands for. */
  value: string;
  mean: number;
  /** Footprint as sheet fractions. */
  width: number;
  height: number;
  marked: boolean;
  confused: boolean;
}

export interface FieldGeometry {
  fieldId: string;
  bubbles: FieldBubble[];
  bounds: { uMin: number; uMax: number; vMin: number; vMax: number };
  center: SheetPoint;
}

export interface GeometryInput {
  fieldId: string;
  detectAttrs?: { bubble_items?: unknown };
  interpretAttrs?: { bubble_items?: unknown };
}

/** World height of a tower whose bubble mean is 255 (an unfilled bubble). */
export const MAX_TOWER_HEIGHT = 0.5;

/** Tower height is proportional to the bubble's mean grey level. */
export function towerHeight(mean: number): number {
  const clamped = Math.min(Math.max(mean, 0), 255);
  return (clamped / 255) * MAX_TOWER_HEIGHT;
}

export function parseSheetFrame(raw: unknown): SheetFrame | null {
  if (!Array.isArray(raw) || raw.length !== 2) return null;
  const [width, height] = raw as unknown[];
  if (
    typeof width !== "number" ||
    typeof height !== "number" ||
    !(width > 0) ||
    !(height > 0) ||
    !Number.isFinite(width + height)
  ) {
    return null;
  }
  return { width, height };
}

/** World position on a floor of `floor` size centred on the origin. */
export function floorPoint(
  point: SheetPoint,
  floor: { width: number; depth: number },
): { x: number; z: number } {
  return {
    x: (point.u - 0.5) * floor.width,
    z: (point.v - 0.5) * floor.depth,
  };
}

interface DetectRow {
  name?: unknown;
  bubble?: unknown;
  mean?: unknown;
  center_x_px?: unknown;
  center_y_px?: unknown;
  bubble_width_px?: unknown;
  bubble_height_px?: unknown;
}

interface InterpretRow {
  mark_state?: unknown;
  in_confusion_zone?: unknown;
}

function finite(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function rows<T>(attrs: { bubble_items?: unknown } | undefined): T[] {
  const items = attrs?.bubble_items;
  return Array.isArray(items) ? (items as T[]) : [];
}

function geometryFor(entry: GeometryInput, frame: SheetFrame): FieldGeometry | null {
  const interpretRows = rows<InterpretRow>(entry.interpretAttrs);
  const bubbles: FieldBubble[] = [];
  rows<DetectRow>(entry.detectAttrs).forEach((row, index) => {
    if (!finite(row.center_x_px) || !finite(row.center_y_px) || !finite(row.mean)) {
      return;
    }
    const verdict = interpretRows[index];
    bubbles.push({
      name: typeof row.name === "string" ? row.name : `${entry.fieldId}_${index}`,
      value: typeof row.bubble === "string" ? row.bubble : String(index + 1),
      mean: row.mean,
      u: row.center_x_px / frame.width,
      v: row.center_y_px / frame.height,
      width: (finite(row.bubble_width_px) ? row.bubble_width_px : 0) / frame.width,
      height: (finite(row.bubble_height_px) ? row.bubble_height_px : 0) / frame.height,
      marked: verdict?.mark_state === "marked",
      confused: verdict?.in_confusion_zone === true,
    });
  });
  if (!bubbles.length) return null;
  const bounds = {
    uMin: Math.min(...bubbles.map((b) => b.u - b.width / 2)),
    uMax: Math.max(...bubbles.map((b) => b.u + b.width / 2)),
    vMin: Math.min(...bubbles.map((b) => b.v - b.height / 2)),
    vMax: Math.max(...bubbles.map((b) => b.v + b.height / 2)),
  };
  return {
    fieldId: entry.fieldId,
    bubbles,
    bounds,
    center: {
      u: (bounds.uMin + bounds.uMax) / 2,
      v: (bounds.vMin + bounds.vMax) / 2,
    },
  };
}

/** One geometry per entry, null where the trace carries no bubble positions. */
export function fieldGeometries(
  entries: readonly GeometryInput[],
  frame: SheetFrame | null,
): (FieldGeometry | null)[] {
  return entries.map((entry) => (frame ? geometryFor(entry, frame) : null));
}
