/**
 * Catalog / sample / bay-host URL candidates and select HTML.
 * Boot owns fetch + adoptEvents side effects.
 */

const FACTORY_SAMPLE_PREFIXES = [
  "/samples/factory/",
  "samples/factory/",
  "docs/v2/samples/factory/",
];

export function catalogJsonUrls() {
  return FACTORY_SAMPLE_PREFIXES.map((prefix) => `${prefix}catalog.json`);
}

export function bayActivityHostUrls(catalogHint) {
  const file =
    (catalogHint && catalogHint.bay_activity_host) || "bay_activity_host.json";
  return FACTORY_SAMPLE_PREFIXES.map((prefix) => `${prefix}${file}`);
}

export function sampleNdjsonUrls(sample) {
  if (!sample) return [];
  const urls = FACTORY_SAMPLE_PREFIXES.map(
    (prefix) => `${prefix}${sample.file}`,
  );
  if (sample.relative) urls.push(sample.relative);
  return urls;
}

export function catalogOptionsHtml(samples) {
  return (samples || [])
    .map((sample) => `<option value="${sample.id}">${sample.label}</option>`)
    .join("");
}

export function initialSampleId(catalog) {
  if (!catalog) return null;
  return (
    catalog.default || (catalog.samples[0] && catalog.samples[0].id) || null
  );
}

export function findCatalogSample(catalog, sampleId) {
  return (catalog && catalog.samples ? catalog.samples : []).find(
    (item) => item.id === sampleId,
  );
}

/**
 * Try URLs in order; return first successful JSON/text body via `loader`.
 * @template T
 * @param {string[]} urls
 * @param {(url: string) => Promise<T | null | undefined>} loader
 * @returns {Promise<T | null>}
 */
export async function fetchFirstOk(urls, loader) {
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
export async function fetchJsonIfOk(url, fetchImpl = fetch) {
  const response = await fetchImpl(url, { cache: "no-store" });
  if (!response.ok) return null;
  return response.json();
}

/** Fetch text if response.ok; otherwise null. */
export async function fetchTextIfOk(url, fetchImpl = fetch) {
  const response = await fetchImpl(url, { cache: "no-store" });
  if (!response.ok) return null;
  return response.text();
}

export function catalogMissingMessage() {
  return "Catalog missing — use the file picker.";
}

export function sampleLoadFailedMessage(sample) {
  return `Could not load ${(sample && sample.label) || "sample"}`;
}

export function sourceStatusSummary({
  eventCount,
  label,
  junctionIds = [],
  activeKindTracks = [],
  shortStationLabel,
}) {
  const junctionNote = junctionIds.length
    ? ` · junctions ${junctionIds.map(shortStationLabel).join(", ")}`
    : "";
  const trackNote = activeKindTracks.length
    ? ` · tracks ${activeKindTracks.map((id) => id.replace(/^track\./, "")).join("/")}`
    : "";
  return `${eventCount} events · ${label}${junctionNote}${trackNote}`;
}
