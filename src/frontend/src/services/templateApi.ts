/**
 * Client for the production template editor endpoints on src.server.app.
 */

import type { TemplateLayout } from '../types/layout';
import templateSchema from '../generated/template.schema.json';

export interface SheetDiagnosis {
  stage: string;
  code: string;
  message: string;
  suggested_actions: string[];
  details: Record<string, unknown>;
}

export interface ProcessSheetResult {
  file_id: string;
  response: Record<string, unknown>;
  raw_response: Record<string, unknown>;
  score: number | null;
  is_multi_marked: boolean;
  is_identifier_multi_marked: boolean;
  error_code: number | null;
  evaluation_meta: unknown;
  diagnosis: SheetDiagnosis | null;
}

export interface ProcessSheetCallResult {
  result: ProcessSheetResult;
  markedImage: Blob | null;
}

export interface PreviewPngResult {
  blob: Blob;
  serverTiming: string | null;
  totalMs: number;
}

export interface EditorOptions {
  field_detection_types: string[];
  bubble_field_types: Record<
    string,
    { bubbleValues: string[]; direction: 'horizontal' | 'vertical' }
  >;
}

function asFile(
  data: BlobPart,
  filename: string,
  type = 'application/json',
): File {
  return new File([data], filename, { type });
}

function buildTemplateForm(
  templateJson: Record<string, unknown>,
  configJson?: Record<string, unknown> | null,
  assets: File[] = [],
): FormData {
  const form = new FormData();
  form.append(
    'template_json',
    asFile(JSON.stringify(templateJson), 'template.json'),
  );
  if (configJson) {
    form.append('config_json', asFile(JSON.stringify(configJson), 'config.json'));
  }
  for (const asset of assets) {
    form.append('assets', asset, asset.name);
  }
  return form;
}

async function readErrorMessage(response: Response): Promise<string> {
  const text = await response.text();
  try {
    const body = JSON.parse(text);
    if (typeof body.detail === 'string') return body.detail;
    if (
      body.detail &&
      typeof body.detail === 'object' &&
      !Array.isArray(body.detail) &&
      typeof body.detail.message === 'string'
    ) {
      return body.detail.message;
    }
    if (Array.isArray(body.detail)) {
      return body.detail
        .map(
          (
            item:
              | {
                  key?: string;
                  loc?: unknown[];
                  message?: string;
                  msg?: string;
                }
              | string,
          ) =>
            typeof item === 'string'
              ? item
              : `${item.key ?? item.loc?.join('.') ?? '?'}: ${
                  item.message ?? item.msg ?? ''
                }`,
        )
        .join('\n');
    }
  } catch {
    // use raw text
  }
  return text || response.statusText;
}

function indexOfBytes(
  haystack: Uint8Array,
  needle: Uint8Array,
  from: number,
): number {
  const last = haystack.length - needle.length;
  for (let index = from; index <= last; index += 1) {
    let matched = true;
    for (let offset = 0; offset < needle.length; offset += 1) {
      if (haystack[index + offset] !== needle[offset]) {
        matched = false;
        break;
      }
    }
    if (matched) return index;
  }
  return -1;
}

function multipartBoundary(contentType: string): string | null {
  const match = /boundary="?([^";]+)"?/i.exec(contentType);
  return match?.[1] ?? null;
}

function readMultipartParts(
  payload: Uint8Array,
  boundary: string,
): Map<string, Uint8Array> {
  const encoder = new TextEncoder();
  const delimiter = encoder.encode(`--${boundary}`);
  const headerBreak = encoder.encode('\r\n\r\n');
  const parts = new Map<string, Uint8Array>();
  let cursor = 0;
  while (cursor < payload.length) {
    const start = indexOfBytes(payload, delimiter, cursor);
    if (start < 0) break;
    const afterDelimiter = start + delimiter.length;
    if (payload[afterDelimiter] === 45 && payload[afterDelimiter + 1] === 45) {
      break;
    }
    let partStart = afterDelimiter;
    if (payload[partStart] === 13 && payload[partStart + 1] === 10) {
      partStart += 2;
    }
    const next = indexOfBytes(payload, delimiter, partStart);
    if (next < 0) break;
    let partEnd = next;
    if (partEnd >= 2 && payload[partEnd - 2] === 13 && payload[partEnd - 1] === 10) {
      partEnd -= 2;
    }
    const part = payload.subarray(partStart, partEnd);
    const splitAt = indexOfBytes(part, headerBreak, 0);
    if (splitAt < 0) break;
    const header = new TextDecoder().decode(part.subarray(0, splitAt));
    const nameMatch = /name="([^"]+)"/.exec(header);
    if (nameMatch?.[1]) {
      parts.set(nameMatch[1], part.subarray(splitAt + headerBreak.length));
    }
    cursor = next;
  }
  return parts;
}

async function readProcessResponse(
  response: Response,
): Promise<ProcessSheetCallResult> {
  const contentType = response.headers.get('Content-Type') ?? '';
  if (!contentType.includes('multipart/form-data')) {
    return { result: await response.json(), markedImage: null };
  }
  const boundary = multipartBoundary(contentType);
  if (!boundary) {
    throw new Error('Process response is missing a multipart boundary');
  }
  const parts = readMultipartParts(
    new Uint8Array(await response.arrayBuffer()),
    boundary,
  );
  const resultPart = parts.get('result');
  if (!resultPart) throw new Error('Process response is missing the result');
  const marked = parts.get('marked');
  const result = JSON.parse(
    new TextDecoder().decode(resultPart),
  ) as ProcessSheetResult;
  return {
    result,
    markedImage: marked ? blobFromBytes(marked, 'image/png') : null,
  };
}

function blobFromBytes(bytes: Uint8Array, type: string): Blob {
  const copy = new ArrayBuffer(bytes.byteLength);
  new Uint8Array(copy).set(bytes);
  return new Blob([copy], { type });
}

export const templateApi = {
  schema: templateSchema as Record<string, unknown>,

  async fetchEditorOptions(): Promise<EditorOptions> {
    const response = await fetch('/template/editor-options');
    if (!response.ok) {
      throw new Error(await readErrorMessage(response));
    }
    return response.json();
  },

  async processSheet(
    image: File,
    templateJson: Record<string, unknown>,
    configJson?: Record<string, unknown> | null,
    evaluationJson?: Record<string, unknown> | null,
    assets: File[] = [],
    options?: { includeMarkedImage?: boolean },
  ): Promise<ProcessSheetCallResult> {
    const form = buildTemplateForm(templateJson, configJson, assets);
    form.append('image', image, image.name);
    if (evaluationJson) {
      form.append(
        'evaluation_json',
        asFile(JSON.stringify(evaluationJson), 'evaluation.json'),
      );
    }
    if (options?.includeMarkedImage) {
      form.append('include_marked_image', 'true');
    }
    const response = await fetch('/process-sheet', {
      method: 'POST',
      body: form,
    });
    if (!response.ok) {
      throw new Error(await readErrorMessage(response));
    }
    return readProcessResponse(response);
  },

  async fetchLayout(
    templateJson: Record<string, unknown>,
    configJson?: Record<string, unknown> | null,
    assets: File[] = [],
  ): Promise<TemplateLayout> {
    const response = await fetch('/template/layout', {
      method: 'POST',
      body: buildTemplateForm(templateJson, configJson, assets),
    });
    if (!response.ok) {
      throw new Error(await readErrorMessage(response));
    }
    return response.json();
  },

  async fetchPreviewPng(
    image: File,
    templateJson: Record<string, unknown>,
    configJson?: Record<string, unknown> | null,
    assets: File[] = [],
  ): Promise<PreviewPngResult> {
    const form = buildTemplateForm(templateJson, configJson, assets);
    form.append('image', image, image.name);
    const startedAt = performance.now();
    const response = await fetch('/template/preview', {
      method: 'POST',
      body: form,
    });
    if (!response.ok) {
      throw new Error(await readErrorMessage(response));
    }
    const blob = await response.blob();
    return {
      blob,
      serverTiming: response.headers.get('Server-Timing'),
      totalMs: performance.now() - startedAt,
    };
  },

  async generateTemplate(body: {
    questionCount: number;
    questionsPerColumn?: number;
    bubbleFieldType?: string;
  }): Promise<Record<string, unknown>> {
    const response = await fetch('/template/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    if (!response.ok) {
      throw new Error(await readErrorMessage(response));
    }
    return response.json();
  },

  async attachReference(
    reference: File,
    relativePath = 'omr_marker.jpg',
  ): Promise<{
    relative_path: string;
    filename: string;
    width: number;
    height: number;
    bytes: number;
  }> {
    const form = new FormData();
    form.append('reference', reference, reference.name);
    form.append('relative_path', relativePath);
    const response = await fetch('/template/attach-reference', {
      method: 'POST',
      body: form,
    });
    if (!response.ok) {
      throw new Error(await readErrorMessage(response));
    }
    return response.json();
  },
};
