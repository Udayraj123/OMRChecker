/** Preview image LRU cache; keys stay stable so scrub and seek reuse images. */

export interface PreviewCacheEntry {
  url: string;
  image: HTMLImageElement;
  ready: boolean;
  failed: boolean;
}

export interface PreviewImageCache {
  get(url: string, cacheKey: string): PreviewCacheEntry | null;
  /** Drop cached Images (seek rewind / sample reload). */
  clear?: () => void;
  onUpdate?: (fn: () => void) => () => void;
  FALLBACK_URLS: readonly string[];
}
