/**
 * Patch production camelCase template.json field-block params.
 * Layout expansion stays in Python via POST /template/layout.
 */

export type FieldBlocksDict = Record<string, Record<string, unknown>>;

export type TemplateWithFieldBlocks = {
  fieldBlocks: FieldBlocksDict;
  [key: string]: unknown;
};

/** Accept plain editor state objects that carry fieldBlocks. */
export type PatchableTemplate = Record<string, unknown> & {
  fieldBlocks: FieldBlocksDict;
};

function asPatchable(template: Record<string, unknown>): PatchableTemplate {
  if (
    !template.fieldBlocks ||
    typeof template.fieldBlocks !== 'object' ||
    Array.isArray(template.fieldBlocks)
  ) {
    throw new Error('template.fieldBlocks must be a dict');
  }
  return template as PatchableTemplate;
}

export type FieldDetectionType =
  | 'BUBBLES_THRESHOLD'
  | 'OCR'
  | 'BARCODE_QR';

export type ScanZoneDraft = {
  origin?: [number, number];
  dimensions?: [number, number];
  margins?: {
    top?: number;
    right?: number;
    bottom?: number;
    left?: number;
  };
};

export type FieldBlockDraft = {
  fieldDetectionType: FieldDetectionType;
  origin: [number, number];
  fieldLabels: string[];
  emptyValue?: string;
  allowMultiMarked?: boolean;
  alignment?: Record<string, unknown>;
  bubbleFieldType?: string;
  bubblesGap?: number;
  labelsGap?: number;
  bubbleDimensions?: [number, number];
  scanZone?: ScanZoneDraft;
};

function cloneTemplate<T extends TemplateWithFieldBlocks>(template: T): T {
  return structuredClone(template);
}

function requireBlock(
  template: TemplateWithFieldBlocks,
  blockName: string,
): Record<string, unknown> {
  const block = template.fieldBlocks[blockName];
  if (!block) {
    throw new Error(`Unknown field block: ${blockName}`);
  }
  return block;
}

function asOrigin(value: unknown): [number, number] {
  if (
    !Array.isArray(value) ||
    value.length !== 2 ||
    typeof value[0] !== 'number' ||
    typeof value[1] !== 'number'
  ) {
    throw new Error('field block origin must be [x, y]');
  }
  return [value[0], value[1]];
}

function asStringArray(value: unknown, name: string): string[] {
  if (
    !Array.isArray(value) ||
    !value.every((item) => typeof item === 'string')
  ) {
    throw new Error(`${name} must be an array of strings`);
  }
  return value;
}

export function parseFieldLabelsInput(input: string): string[] {
  const trimmed = input.trim();
  if (!trimmed) return [];
  if (trimmed.startsWith('[')) {
    return asStringArray(JSON.parse(trimmed), 'field labels');
  }
  return trimmed
    .split(/\r?\n/)
    .map((label) => label.trim())
    .filter(Boolean);
}

export function buildSequentialFieldLabels(
  prefix: string,
  start: number,
  count: number,
): string[] {
  if (!/^[^.\d]+$/.test(prefix)) {
    throw new Error('label prefix must contain non-numeric characters');
  }
  if (!Number.isInteger(start) || start < 0) {
    throw new Error('label start must be a non-negative integer');
  }
  if (!Number.isInteger(count) || count < 1) {
    throw new Error('label count must be a positive integer');
  }
  const end = start + count - 1;
  return [count === 1 ? `${prefix}${start}` : `${prefix}${start}..${end}`];
}

export function readFieldBlockDraft(
  template: Record<string, unknown>,
  blockName: string,
): FieldBlockDraft {
  const block = structuredClone(
    requireBlock(asPatchable(template), blockName),
  ) as Record<string, unknown>;
  const detectionType = block.fieldDetectionType;
  if (
    detectionType !== 'BUBBLES_THRESHOLD' &&
    detectionType !== 'OCR' &&
    detectionType !== 'BARCODE_QR'
  ) {
    throw new Error(`Unsupported field detection type: ${detectionType}`);
  }
  return {
    ...block,
    fieldDetectionType: detectionType,
    origin: asOrigin(block.origin),
    fieldLabels: asStringArray(block.fieldLabels, 'fieldLabels'),
  } as FieldBlockDraft;
}

function isNonNegativeNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0;
}

function isNonNegativeInteger(value: unknown): value is number {
  return isNonNegativeNumber(value) && Number.isInteger(value);
}

export function missingFieldBlockInputs(draft: FieldBlockDraft): string[] {
  const missing: string[] = [];
  if (!draft.fieldLabels.length) missing.push('fieldLabels');
  if (draft.fieldDetectionType === 'BUBBLES_THRESHOLD') {
    if (!draft.bubbleFieldType) missing.push('bubbleFieldType');
    if (!isNonNegativeNumber(draft.bubblesGap)) missing.push('bubblesGap');
    if (!isNonNegativeNumber(draft.labelsGap)) missing.push('labelsGap');
    return missing;
  }
  const dimensions = draft.scanZone?.dimensions;
  if (
    !dimensions ||
    !isNonNegativeInteger(dimensions[0]) ||
    !isNonNegativeInteger(dimensions[1])
  ) {
    missing.push('scanZone.dimensions');
  }
  const margins = draft.scanZone?.margins;
  for (const side of ['top', 'right', 'bottom', 'left'] as const) {
    if (
      !margins ||
      !isNonNegativeInteger(margins[side])
    ) {
      missing.push(`scanZone.margins.${side}`);
    }
  }
  return missing;
}

export function applyFieldBlockDraft(
  template: Record<string, unknown>,
  blockName: string,
  draft: FieldBlockDraft,
): Record<string, unknown> {
  const missing = missingFieldBlockInputs(draft);
  if (missing.length) {
    throw new Error(`Complete required fields: ${missing.join(', ')}`);
  }
  const next = cloneTemplate(asPatchable(template));
  requireBlock(next, blockName);
  const block: Record<string, unknown> = {
    fieldDetectionType: draft.fieldDetectionType,
    origin: [...draft.origin],
    fieldLabels: [...draft.fieldLabels],
  };
  for (const key of [
    'emptyValue',
    'allowMultiMarked',
    'alignment',
    'labelsGap',
  ] as const) {
    if (draft[key] !== undefined) block[key] = structuredClone(draft[key]);
  }
  if (draft.fieldDetectionType === 'BUBBLES_THRESHOLD') {
    block.bubbleFieldType = draft.bubbleFieldType;
    block.bubblesGap = draft.bubblesGap;
    if (draft.bubbleDimensions) {
      block.bubbleDimensions = [...draft.bubbleDimensions];
    }
  } else {
    block.scanZone = structuredClone(draft.scanZone);
  }
  next.fieldBlocks[blockName] = block;
  return next;
}

/** Shift a bubble or OCR/QR block origin by (dx, dy). */
export function applyBlockOriginDelta(
  template: Record<string, unknown>,
  blockName: string,
  dx: number,
  dy: number,
): Record<string, unknown> {
  const next = cloneTemplate(asPatchable(template));
  const block = requireBlock(next, blockName);
  const [ox, oy] = asOrigin(block.origin);
  block.origin = [ox + dx, oy + dy];
  return next;
}

/**
 * Shift scanZone.origin when present (optional on OCR/QR).
 * Prefer applyBlockOriginDelta for the block origin; this only touches scanZone.
 */
export function applyScanZoneDelta(
  template: Record<string, unknown>,
  blockName: string,
  dx: number,
  dy: number,
): Record<string, unknown> {
  const next = cloneTemplate(asPatchable(template));
  const block = requireBlock(next, blockName);
  const scanZone = block.scanZone;
  if (!scanZone || typeof scanZone !== 'object') {
    throw new Error(`field block ${blockName} has no scanZone`);
  }
  const zone = { ...(scanZone as Record<string, unknown>) };
  const [ox, oy] = asOrigin(zone.origin ?? [0, 0]);
  zone.origin = [ox + dx, oy + dy];
  block.scanZone = zone;
  return next;
}
