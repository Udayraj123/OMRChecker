/**
 * Pure layout → element specs (no Excalidraw). Groups are keyed by block name.
 */

import type { LayoutFieldBlock, TemplateLayout } from '../types/layout';

export type LayoutElementRole = 'page' | 'frame' | 'scan';

export type LayoutElementSpec = {
  blockName: string | null;
  role: LayoutElementRole;
  groupId: string | null;
  fieldDetectionType: string | null;
  direction: string | null;
  locked: boolean;
  x: number;
  y: number;
  width: number;
  height: number;
  label: string;
};

function blockGroupId(blockName: string): string {
  return `block:${blockName}`;
}

function frameForBlock(block: LayoutFieldBlock): LayoutElementSpec {
  const origin = block.bounding_box_origin ?? [0, 0];
  const dimensions = block.bounding_box_dimensions ?? [0, 0];
  // OCR/QR may lack bounding box; fall back to first scan box.
  if (
    (!block.bounding_box_origin || !block.bounding_box_dimensions) &&
    block.fields[0]?.scan_boxes[0]
  ) {
      const box = block.fields[0].scan_boxes[0];
    return {
      blockName: block.name,
      role: 'frame',
      groupId: blockGroupId(block.name),
      fieldDetectionType: null,
      direction: null,
      locked: false,
      x: box.x,
      y: box.y,
      width: box.dimensions[0],
      height: box.dimensions[1],
      label: block.name,
    };
  }
  return {
    blockName: block.name,
    role: 'frame',
    groupId: blockGroupId(block.name),
    fieldDetectionType: null,
    direction: null,
    // Frame stays unlocked so the group can be dragged; scans are locked.
    locked: false,
    x: origin[0],
    y: origin[1],
    width: dimensions[0],
    height: dimensions[1],
    label: block.name,
  };
}

export function planLayoutElements(layout: TemplateLayout): LayoutElementSpec[] {
  const [pageWidth, pageHeight] = layout.template_dimensions;
  const specs: LayoutElementSpec[] = [
    {
      blockName: null,
      role: 'page',
      groupId: null,
      fieldDetectionType: null,
      direction: null,
      locked: true,
      x: 0,
      y: 0,
      width: pageWidth,
      height: pageHeight,
      label: 'page',
    },
  ];

  for (const block of layout.field_blocks) {
    const groupId = blockGroupId(block.name);
    specs.push(frameForBlock(block));
    for (const field of block.fields) {
      for (const box of field.scan_boxes) {
        const [width, height] = box.dimensions;
        specs.push({
          blockName: block.name,
          role: 'scan',
          groupId,
          fieldDetectionType: field.field_detection_type,
          direction: field.direction ?? null,
          locked: true,
          x: box.x,
          y: box.y,
          width,
          height,
          label: String(box.bubble_value ?? box.field_label),
        });
      }
    }
  }
  return specs;
}

export function groupIdsByBlock(
  specs: LayoutElementSpec[],
): Map<string, string> {
  const map = new Map<string, string>();
  for (const spec of specs) {
    if (spec.blockName && spec.groupId) {
      map.set(spec.blockName, spec.groupId);
    }
  }
  return map;
}
