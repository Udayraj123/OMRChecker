/**
 * Coarse plant bay ids — mirrors Python `src.core.run_log.plant_bays`.
 */

import type { OpenString } from "./openString.ts";
import { SINK_STATION_IDS, STAGE_BAYS } from "../domain/plantBays.ts";

export { SINK_STATION_IDS, STAGE_BAYS };

export type StageBayId = (typeof STAGE_BAYS)[keyof typeof STAGE_BAYS];

export type SinkStationId = (typeof SINK_STATION_IDS)[number];

/** Preprocessor junction on the belt, e.g. `pp.CropPage`. */
export type PreprocessorBayId = `pp.${string}`;

export type BayId = StageBayId | SinkStationId | PreprocessorBayId | OpenString;
