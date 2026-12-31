/** Fetch the sample catalog and traces; hand parsed events to the plant. */
import {
  bayActivityHostUrls,
  catalogJsonUrls,
  catalogMissingMessage,
  fetchFirstOk,
  fetchJsonIfOk,
  fetchTextIfOk,
  findCatalogSample,
  initialSampleId,
  sampleLoadFailedMessage,
  sampleNdjsonUrls,
} from "../../domain/catalogLoad.ts";
import { decodeTraceText } from "../../domain/traceText.ts";
import { publish } from "../../store/plantStore.ts";
import type { FactoryCatalog } from "../../types/index.ts";
import type { ActivityHost } from "../state/activityHost.ts";

import type { Session } from "../state/session.ts";

export function createSampleLoader({
  session,
  activityHost,
  adopt,
  isDisposed = () => false,
}: {
  session: Pick<Session, "catalog">;
  activityHost: Pick<ActivityHost, "use">;
  adopt: (text: string, label: string) => void;
  /** A disposed plant must not write its late downloads into the shared store. */
  isDisposed?: () => boolean;
}) {
  // Only the latest pick may apply its result; slower earlier loads are dropped.
  let latestPick = 0;

  async function loadHostRules(catalogHint: FactoryCatalog) {
    const host = await fetchFirstOk(bayActivityHostUrls(catalogHint), fetchJsonIfOk);
    if (host) activityHost.use(host);
  }

  async function loadSample(sampleId: string) {
    const sample = findCatalogSample(session.catalog, sampleId);
    if (!sample) return;
    const pick = ++latestPick;
    const text = await fetchFirstOk(sampleNdjsonUrls(sample), fetchTextIfOk);
    if (pick !== latestPick || isDisposed()) return;
    if (text == null) {
      publish({ sourceText: sampleLoadFailedMessage(sample) });
      return;
    }
    adopt(text, sample.label);
  }

  async function loadCatalog() {
    const pickAtStart = latestPick;
    const loaded = await fetchFirstOk(catalogJsonUrls(), fetchJsonIfOk);
    if (isDisposed()) return;
    if (!loaded) {
      publish({ sourceText: catalogMissingMessage() });
      return;
    }
    const catalog = loaded as FactoryCatalog;
    session.catalog = catalog;
    await loadHostRules(catalog);
    if (isDisposed()) return;
    const initial = initialSampleId(catalog);
    publish({ samples: catalog.samples ?? [], sampleId: initial ?? "" });
    if (initial && latestPick === pickAtStart) await loadSample(initial);
  }

  async function loadFile(file: File) {
    const pick = ++latestPick;
    const text = await decodeTraceText(await file.arrayBuffer());
    if (pick === latestPick && !isDisposed()) adopt(text, file.name);
  }

  return { loadCatalog, loadSample, loadFile };
}

export type SampleLoader = ReturnType<typeof createSampleLoader>;
