/**
 * Catalog / sample / bay-host URL candidates.
 * Boot owns fetch + adoptEvents side effects.
 */

import { decodeTraceText } from "./traceText.ts";
import type { CatalogSample, FactoryCatalog } from "../types/index.ts";

const FACTORY_SAMPLE_PREFIXES = [
  "/samples/factory/",
  "samples/factory/",
  "docs/v2/samples/factory/",
];

type FetchImpl = (
  url: string,
  init?: RequestInit,
) => Promise<Pick<Response, "ok" | "json" | "arrayBuffer">>;

export function catalogJsonUrls(): string[] {
  return FACTORY_SAMPLE_PREFIXES.map((prefix) => `${prefix}catalog.json`);
}

export function bayActivityHostUrls(
  catalogHint?: Pick<FactoryCatalog, "bay_activity_host"> | null,
): string[] {
  const file = catalogHint?.bay_activity_host || "bay_activity_host.json";
  return FACTORY_SAMPLE_PREFIXES.map((prefix) => `${prefix}${file}`);
}

export function sampleNdjsonUrls(sample: CatalogSample | null | undefined): string[] {
  if (!sample) return [];
  const urls = FACTORY_SAMPLE_PREFIXES.map((prefix) => `${prefix}${sample.file}`);
  if (sample.relative) urls.push(sample.relative);
  return urls;
}

export function initialSampleId(
  catalog: FactoryCatalog | null | undefined,
): string | null {
  if (!catalog) return null;
  return catalog.default || catalog.samples![0]?.id || null;
}

export function findCatalogSample(
  catalog: FactoryCatalog | null | undefined,
  sampleId: string,
): CatalogSample | undefined {
  return (catalog?.samples ? catalog.samples : []).find((item) => item.id === sampleId);
}

/**
 * Try URLs in order; return first successful JSON/text body via `loader`.
 */
export async function fetchFirstOk<T>(
  urls: readonly string[] | null | undefined,
  loader: (url: string) => Promise<T | null | undefined>,
): Promise<T | null> {
  for (const url of urls || []) {
    if (!url) continue;
    try {
      const value = await loader(url);
      if (value != null) return value;
    } catch (_error) {
      /* next */
    }
  }
  return null;
}

/** Fetch JSON if response.ok; otherwise null. */
export async function fetchJsonIfOk(
  url: string,
  fetchImpl: FetchImpl = fetch,
): Promise<unknown> {
  const response = await fetchImpl(url, { cache: "no-store" });
  if (!response.ok) return null;
  return response.json();
}

/** Fetch a plain or gzipped text file if response.ok; otherwise null. */
export async function fetchTextIfOk(
  url: string,
  fetchImpl: FetchImpl = fetch,
): Promise<string | null> {
  const response = await fetchImpl(url, { cache: "no-store" });
  if (!response.ok) return null;
  return decodeTraceText(await response.arrayBuffer());
}

export function catalogMissingMessage(): string {
  return "Catalog missing — use the file picker.";
}

export function sampleLoadFailedMessage(
  sample: CatalogSample | null | undefined,
): string {
  return `Could not load ${sample?.label || "sample"}`;
}

export function sourceStatusSummary({
  eventCount,
  label,
  junctionIds = [],
  activeKindTracks = [],
  shortStationLabel,
}: {
  eventCount: number;
  label: string;
  junctionIds?: readonly string[];
  activeKindTracks?: readonly string[];
  shortStationLabel: (bayId: string) => string;
}): string {
  const junctionNote = junctionIds.length
    ? ` · junctions ${junctionIds.map(shortStationLabel).join(", ")}`
    : "";
  const trackNote = activeKindTracks.length
    ? ` · tracks ${activeKindTracks.map((id) => id.replace(/^track\./, "")).join("/")}`
    : "";
  return `${eventCount} events · ${label}${junctionNote}${trackNote}`;
}
