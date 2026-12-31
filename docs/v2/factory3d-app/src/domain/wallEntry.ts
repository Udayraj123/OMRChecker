/**
 * Kind-bay wall presentation gates (when progressive layers may paint).
 */

import type { FactoryEvent } from "../types/index.ts";
import { isKindBay } from "./plantBays.ts";

/** True once a sheet has entered a kind bay (located, or an interpretation leaf). */
export function runHasEnteredKindBays(
  eventsUpTo: readonly FactoryEvent[] | null | undefined,
  deps: { locatedBay: (event: FactoryEvent) => string | null },
): boolean {
  for (const event of eventsUpTo || []) {
    const kind = event.kind || "";
    if (kind.startsWith("omr.file.interpretation")) return true;
    if (kind === "omr.file.process.located") {
      if (isKindBay(deps.locatedBay(event))) return true;
    }
  }
  return false;
}
