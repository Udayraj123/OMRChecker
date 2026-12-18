/** Small shared helpers for Grade engines and UI. */

export const IMAGE_NAME = /\.(jpe?g|png|webp|bmp|tif{1,2})$/i;

export function basename(relativePath: string): string {
  const parts = relativePath.split(/[/\\]/);
  return parts[parts.length - 1] || relativePath;
}

export function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

/** Reject path traversal and absolute segments in sample / relative paths. */
export function assertSafeRelativePath(relativePath: string, label: string): void {
  const normalized = relativePath.replace(/\\/g, '/');
  if (
    !normalized ||
    normalized.startsWith('/') ||
    normalized.split('/').some((part) => part === '..' || part === '')
  ) {
    throw new Error(`Unsafe ${label}: ${relativePath}`);
  }
}

export function csvEscape(value: unknown): string {
  const text = value == null ? '' : String(value);
  if (/[",\n\r]/.test(text)) return `"${text.split('"').join('""')}"`;
  return text;
}

export interface CsvSheetRow {
  file_id: string;
  score?: number | null;
  response?: Record<string, unknown>;
  error?: string;
}

export function resultsCsvFromSheets(sheets: CsvSheetRow[]): string {
  const keys: string[] = [];
  const seen = new Set<string>();
  for (const sheet of sheets) {
    for (const key of Object.keys(sheet.response ?? {})) {
      if (!seen.has(key)) {
        seen.add(key);
        keys.push(key);
      }
    }
  }
  const hasErrors = sheets.some((sheet) => Boolean(sheet.error));
  const header = [
    'file_id',
    'score',
    ...(hasErrors ? ['error'] : []),
    ...keys,
  ];
  const lines = [header.map(csvEscape).join(',')];
  for (const sheet of sheets) {
    const response = sheet.response ?? {};
    const cells = [
      csvEscape(sheet.file_id),
      csvEscape(sheet.score ?? ''),
      ...(hasErrors ? [csvEscape(sheet.error ?? '')] : []),
      ...keys.map((key) => csvEscape(response[key] ?? '')),
    ];
    lines.push(cells.join(','));
  }
  return `${lines.join('\n')}\n`;
}

export function elapsedMs(started: number): number {
  return Number((performance.now() - started).toFixed(1));
}

export function decodeBase64ToText(base64: string): string {
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index += 1) {
    bytes[index] = binary.charCodeAt(index);
  }
  return new TextDecoder().decode(bytes);
}
