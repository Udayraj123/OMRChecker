/**
 * Production layout → Excalidraw elements (grouped + locked per field block).
 */

import { convertToExcalidrawElements } from '@excalidraw/excalidraw';
import type { TemplateLayout } from '../types/layout';
import { planLayoutElements } from './planLayoutElements';

export { planLayoutElements } from './planLayoutElements';

export function isFrameTranslationOnly(
  frame: { width: number; height: number; angle?: number },
  expected: { width: number; height: number },
): boolean {
  return (
    frame.width === expected.width &&
    frame.height === expected.height &&
    (frame.angle ?? 0) === 0
  );
}

type PrintableElementLike = {
  id: string;
  type: string;
  x: number;
  y: number;
  width: number;
  height: number;
  containerId?: string | null;
  customData?: Record<string, unknown>;
};

type PrintableMetadata = {
  role?: string;
  sourceRole?: string;
  fieldDetectionType?: string | null;
  direction?: string | null;
};

export function preparePrintableElements<T extends PrintableElementLike>(
  elements: readonly T[],
): T[] {
  const shapesById = new Map(elements.map((element) => [element.id, element]));
  const printable: T[] = [];

  for (const element of elements) {
    const metadata = element.customData as PrintableMetadata | undefined;
    if (metadata?.role === 'frame') continue;
    if (
      metadata?.role === 'scan' &&
      metadata.fieldDetectionType !== 'BUBBLES_THRESHOLD'
    ) {
      continue;
    }
    if (metadata?.role === 'label') {
      if (
        metadata.sourceRole !== 'scan' ||
        metadata.fieldDetectionType !== 'BUBBLES_THRESHOLD'
      ) {
        continue;
      }
      const bubble = element.containerId
        ? shapesById.get(element.containerId)
        : undefined;
      if (!bubble) continue;
      const isVertical = metadata.direction === 'vertical';
      printable.push({
        ...element,
        containerId: null,
        groupIds: [],
        x: isVertical
          ? bubble.x + bubble.width + 2
          : bubble.x + (bubble.width - element.width) / 2,
        y: isVertical
          ? bubble.y + (bubble.height - element.height) / 2
          : bubble.y - element.height - 2,
      } as T);
      continue;
    }
    if (metadata?.role === 'page') {
      printable.push({
        ...element,
        backgroundColor: '#ffffff',
        boundElements: null,
        fillStyle: 'solid',
        groupIds: [],
        strokeColor: '#ffffff',
      } as T);
      continue;
    }
    if (metadata?.role === 'scan') {
      printable.push({
        ...element,
        type: 'ellipse',
        backgroundColor: 'transparent',
        boundElements: null,
        fillStyle: 'solid',
        groupIds: [],
        roughness: 0,
        strokeColor: '#000000',
        strokeWidth: 1,
      } as T);
      continue;
    }
    printable.push({ ...element });
  }
  return printable;
}

export function layoutToExcalidrawElements(layout: TemplateLayout) {
  const specs = planLayoutElements(layout);
  const skeletons = specs.map((spec, index) => {
    const isFrame = spec.role === 'frame';
    const isPage = spec.role === 'page';
    return {
      id: `layout-element-${index}`,
      type: 'rectangle' as const,
      x: spec.x,
      y: spec.y,
      width: spec.width,
      height: spec.height,
      strokeColor: isPage ? '#999999' : isFrame ? '#333333' : '#0066cc',
      backgroundColor: isPage || isFrame ? 'transparent' : '#e6f2ff',
      roughness: 0,
      locked: spec.locked,
      label: {
        text: spec.label,
        fontSize: isFrame ? 16 : 14,
        textAlign: 'center' as const,
        verticalAlign: 'middle' as const,
      },
    };
  });

  const elements = convertToExcalidrawElements(skeletons, {
    regenerateIds: false,
  });
  const specsById = new Map(
    skeletons.map((skeleton, index) => [skeleton.id, specs[index]]),
  );

  return elements.map((element) => {
    const sourceId =
      element.type === 'text' && element.containerId
        ? element.containerId
        : element.id;
    const spec = specsById.get(sourceId);
    if (!spec) return element;
    return {
      ...element,
      locked: spec.locked,
      groupIds: spec.groupId ? [spec.groupId] : [],
      customData: {
        blockName: spec.blockName,
        role: element.type === 'text' ? 'label' : spec.role,
        sourceRole: spec.role,
        groupId: spec.groupId,
        fieldDetectionType: spec.fieldDetectionType,
        direction: spec.direction,
      },
    };
  });
}
