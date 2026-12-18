import { describe, expect, it } from 'vitest';
import {
  applyBlockOriginDelta,
  applyFieldBlockDraft,
  applyScanZoneDelta,
  buildSequentialFieldLabels,
  missingFieldBlockInputs,
  parseFieldLabelsInput,
  readFieldBlockDraft,
} from './patchTemplate';

const bubbleTemplate: Record<string, unknown> = {
  templateDimensions: [299, 398],
  fieldBlocks: {
    MCQBlock1: {
      fieldDetectionType: 'BUBBLES_THRESHOLD',
      bubbleFieldType: 'QTYPE_MCQ5',
      origin: [65, 79],
      bubblesGap: 43,
      labelsGap: 50,
      fieldLabels: ['q1..6'],
    },
    OtherBlock: {
      fieldDetectionType: 'BUBBLES_THRESHOLD',
      bubbleFieldType: 'QTYPE_MCQ4',
      origin: [200, 100],
      bubblesGap: 30,
      labelsGap: 40,
      fieldLabels: ['q7'],
    },
  },
};

const ocrTemplate: Record<string, unknown> = {
  fieldBlocks: {
    NameField: {
      fieldDetectionType: 'OCR',
      fieldLabels: ['name'],
      scanZone: {
        origin: [10, 20],
        dimensions: [100, 30],
      },
    },
  },
};

function block(
  template: Record<string, unknown>,
  name: string,
): Record<string, unknown> {
  return (template.fieldBlocks as Record<string, Record<string, unknown>>)[name];
}

describe('applyBlockOriginDelta', () => {
  it('shifts only the named bubble block origin', () => {
    const next = applyBlockOriginDelta(bubbleTemplate, 'MCQBlock1', 10, 5);
    expect(block(next, 'MCQBlock1').origin).toEqual([75, 84]);
    expect(block(next, 'OtherBlock').origin).toEqual([200, 100]);
    expect(block(bubbleTemplate, 'MCQBlock1').origin).toEqual([65, 79]);
  });

  it('throws when the block is missing', () => {
    expect(() =>
      applyBlockOriginDelta(bubbleTemplate, 'Missing', 1, 1),
    ).toThrow(/Missing/);
  });
});

describe('field block drafts', () => {
  it('parses compact labels from lines or a JSON array', () => {
    expect(parseFieldLabelsInput('q1..20\nbonus')).toEqual([
      'q1..20',
      'bonus',
    ]);
    expect(parseFieldLabelsInput('["q1..20", "bonus"]')).toEqual([
      'q1..20',
      'bonus',
    ]);
  });

  it('builds a compact sequential label range', () => {
    expect(buildSequentialFieldLabels('q', 1, 20)).toEqual(['q1..20']);
    expect(buildSequentialFieldLabels('q', 7, 1)).toEqual(['q7']);
  });

  it('keeps source settings in the draft but emits only target keys', () => {
    const draft = readFieldBlockDraft(bubbleTemplate, 'MCQBlock1');
    draft.fieldDetectionType = 'OCR';

    expect(missingFieldBlockInputs(draft)).toContain('scanZone.dimensions');

    draft.scanZone = {
      dimensions: [100, 30],
      margins: { top: 5, right: 5, bottom: 5, left: 5 },
    };
    const converted = applyFieldBlockDraft(
      bubbleTemplate,
      'MCQBlock1',
      draft,
    );
    expect(block(converted, 'MCQBlock1')).toMatchObject({
      fieldDetectionType: 'OCR',
      origin: [65, 79],
      fieldLabels: ['q1..6'],
      labelsGap: 50,
      scanZone: {
        dimensions: [100, 30],
        margins: { top: 5, right: 5, bottom: 5, left: 5 },
      },
    });
    expect(block(converted, 'MCQBlock1')).not.toHaveProperty('bubbleFieldType');
    expect(draft.bubbleFieldType).toBe('QTYPE_MCQ5');
  });
});

describe('applyScanZoneDelta', () => {
  it('shifts OCR/QR scanZone origin', () => {
    const next = applyScanZoneDelta(ocrTemplate, 'NameField', 3, -2);
    expect(block(next, 'NameField').scanZone).toEqual({
      origin: [13, 18],
      dimensions: [100, 30],
    });
  });
});
