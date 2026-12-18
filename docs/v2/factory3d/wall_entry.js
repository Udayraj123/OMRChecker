/**
 * Collector wall presentation gates (when progressive layers may paint).
 */

import { isFieldsBay } from "./plant_bays.js";

/** True once a sheet has entered answers merge (located or interpretation leaf). */
export function runHasEnteredAnswers(eventsUpTo, deps) {
  for (const event of eventsUpTo || []) {
    const kind = event.kind || "";
    if (kind.startsWith("omr.file.interpretation")) return true;
    if (kind === "omr.file.process.located") {
      if (isFieldsBay(deps.locatedBay(event))) return true;
    }
  }
  return false;
}
