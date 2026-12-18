import { describe, expect, it } from 'vitest';
import { planLayoutElements } from './planLayoutElements';
import type { TemplateLayout } from '../types/layout';

const layout: TemplateLayout = {
  template_dimensions: [200, 300],
  field_blocks: [
    {
      name: 'MCQ',
      bounding_box_origin: [10, 20],
      bounding_box_dimensions: [80, 60],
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
            {
              field_label: 'q1',
              bubble_value: 'B',
              name: 'q1_B',
              x: 30,
              y: 20,
              origin: [30, 20],
              dimensions: [12, 12],
            },
          ],
        },
      ],
    },
    {
      name: 'Other',
      bounding_box_origin: [100, 20],
      bounding_box_dimensions: [40, 40],
      fields: [
        {
          field_detection_type: 'BUBBLES_THRESHOLD',
          field_label: 'q2',
          id: 'q2',
          scan_boxes: [
            {
              field_label: 'q2',
              bubble_value: 'A',
              name: 'q2_A',
              x: 100,
              y: 20,
              origin: [100, 20],
              dimensions: [12, 12],
            },
          ],
        },
      ],
    },
  ],
};

describe('planLayoutElements', () => {
  it('emits a locked page and one group per field block', () => {
    const specs = planLayoutElements(layout);
    const page = specs.find((s) => s.role === 'page');
    expect(page?.locked).toBe(true);
    expect(page?.groupId).toBeNull();

    const mcq = specs.filter((s) => s.blockName === 'MCQ');
    expect(mcq).toHaveLength(3); // frame + 2 scans
    expect(new Set(mcq.map((s) => s.groupId))).toEqual(new Set(['block:MCQ']));
    const frame = mcq.find((s) => s.role === 'frame');
    const scans = mcq.filter((s) => s.role === 'scan');
    expect(frame?.locked).toBe(false);
    expect(scans.every((s) => s.locked)).toBe(true);

    const other = specs.filter((s) => s.blockName === 'Other');
    expect(other).toHaveLength(2);
    expect(other[0].groupId).toBe('block:Other');
    expect(other[0].groupId).not.toBe(mcq[0].groupId);
  });

  it('scan count matches layout scan boxes', () => {
    const scans = planLayoutElements(layout).filter((s) => s.role === 'scan');
    expect(scans).toHaveLength(3);
  });
});
