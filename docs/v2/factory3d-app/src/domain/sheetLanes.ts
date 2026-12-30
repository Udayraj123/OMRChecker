import type { ProjectedLocations } from "../types/index.ts";

export function hash(text: string): number {
  let value = 0;
  for (let i = 0; i < text.length; i += 1)
    value = (value * 31 + text.charCodeAt(i)) | 0;
  return Math.abs(value);
}

export function sheetsAtBay(
  state: { locations?: ProjectedLocations },
  bayId: string,
): string[] {
  return Object.entries(state.locations || {})
    .filter(([, nodeId]) => nodeId === bayId)
    .map(([sheetId]) => sheetId)
    .sort();
}
