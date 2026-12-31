import { describe, expect, it, vi } from 'vitest';
import {
  isFrameTranslationOnly,
  layoutToExcalidrawElements,
  preparePrintableElements,
} from './scanBoxes';
import type { TemplateLayout } from '../types/layout';

vi.mock('@excalidraw/excalidraw', () => ({
  convertToExcalidrawElements: (
    skeletons: Array<Record<string, unknown>>,
  ): Array<Record<string, unknown>> =>
    skeletons.flatMap((skeleton, index) => {
      const shapeId = String(skeleton.id);
      return [
        skeleton,
        { type: 'text', id: `label-${index}`, containerId: shapeId },
      ];
    }),
}));

const layout: TemplateLayout = {
  template_dimensions: [100, 100],
  field_blocks: [
    {
      name: 'MCQ',
      fields: [
        {
          field_detection_type: 'BUBBLES_THRESHOLD',
          field_label: 'q1',
          id: 'q1',
          scan_boxes: [
            {
              field_label: 'q1',
              bubble_value: 'A',
              name: 'q1_A',
              x: 10,
              y: 20,
              origin: [10, 20],
              dimensions: [12, 12],
            },
          ],
        },
      ],
    },
  ],
};

describe('layoutToExcalidrawElements', () => {
  it('converts labelled boxes into complete Excalidraw elements', () => {
    const elements = layoutToExcalidrawElements(layout);

    expect(elements.length).toBeGreaterThan(0);
    expect(elements.every((element) => element.locked !== undefined)).toBe(
      true,
    );
    expect(
      elements.filter((element) => element.customData?.role === 'frame'),
    ).toHaveLength(1);
    expect(
      elements.some((element) => element.customData?.role === 'label'),
    ).toBe(true);
  });

  it('accepts translation but rejects frame resize and rotation', () => {
    const expected = { width: 80, height: 60 };

    expect(
      isFrameTranslationOnly({ width: 80, height: 60, angle: 0 }, expected),
    ).toBe(true);
    expect(
      isFrameTranslationOnly({ width: 81, height: 60, angle: 0 }, expected),
    ).toBe(false);
    expect(
      isFrameTranslationOnly({ width: 80, height: 60, angle: 0.1 }, expected),
    ).toBe(false);
  });

  it('builds a non-mutating print scene without detector overlays', () => {
    const scene = [
      {
        id: 'page',
        type: 'rectangle',
        x: 0,
        y: 0,
        width: 100,
        height: 100,
        customData: { role: 'page' },
      },
      {
        id: 'frame',
        type: 'rectangle',
        x: 5,
        y: 5,
        width: 40,
        height: 40,
        customData: { role: 'frame' },
      },
      {
        id: 'bubble',
        type: 'rectangle',
        x: 20,
        y: 30,
        width: 12,
        height: 12,
        customData: {
          role: 'scan',
          fieldDetectionType: 'BUBBLES_THRESHOLD',
          direction: 'horizontal',
        },
      },
      {
        id: 'bubble-label',
        type: 'text',
        containerId: 'bubble',
        x: 20,
        y: 30,
        width: 8,
        height: 6,
        customData: {
          role: 'label',
          sourceRole: 'scan',
          fieldDetectionType: 'BUBBLES_THRESHOLD',
          direction: 'horizontal',
        },
      },
      {
        id: 'ocr-zone',
        type: 'rectangle',
        x: 50,
        y: 50,
        width: 20,
        height: 10,
        customData: { role: 'scan', fieldDetectionType: 'OCR' },
      },
      {
        id: 'logo',
        type: 'image',
        x: 70,
        y: 5,
        width: 20,
        height: 20,
      },
    ];

    const printable = preparePrintableElements(scene);

    expect(printable.map((element) => element.id)).toEqual([
      'page',
      'bubble',
      'bubble-label',
      'logo',
    ]);
    expect(printable.find((element) => element.id === 'bubble')?.type).toBe(
      'ellipse',
    );
    expect(printable.find((element) => element.id === 'bubble-label')).toMatchObject(
      {
        containerId: null,
        x: 22,
        y: 22,
      },
    );
    expect(scene[2].type).toBe('rectangle');
    expect(scene[3].containerId).toBe('bubble');
  });
});
