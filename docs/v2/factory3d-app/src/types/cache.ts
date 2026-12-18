/**
 * Preview image LRU cache keys — must stay stable for scrub/seek reuse.
 * Matches `createPreviewImageCache` in `preprocessor_preview.js`.
 */

export type PreviewSlot = "pre" | "post" | "step";

/**
 * Cache key format: `${bayId}|${sheetId}|${slot}|${path}`.
 * Using a branded string keeps call sites from passing raw URLs by mistake.
 */
export type PreviewCacheKey = string & { readonly __previewCacheKey: unique symbol };

export interface PreviewCacheEntry {
  url: string;
  image: HTMLImageElement;
  ready: boolean;
  failed: boolean;
}

export interface PreviewImageCache {
  get(url: string, cacheKey: PreviewCacheKey | string): PreviewCacheEntry | null;
  /** Drop cached Images (seek rewind / sample reload). */
  clear?: () => void;
  onUpdate?: (fn: () => void) => () => void;
  FALLBACK_URLS: readonly string[];
}

export function makePreviewCacheKey(parts: {
  bayId: string;
  sheetId: string;
  slot: PreviewSlot | string;
  path: string;
}): PreviewCacheKey {
  return `${parts.bayId}|${parts.sheetId}|${parts.slot}|${parts.path}` as PreviewCacheKey;
}
