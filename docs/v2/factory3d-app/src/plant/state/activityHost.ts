/** Bay paint rules published by Python (bay_activity_host.json). */
import {
  EMPTY_BAY_ACTIVITY_HOST,
  createBayActivityDriver,
  type BayActivityHost,
} from "../../domain/bayActivity.ts";

export function createActivityHost() {
  let host: BayActivityHost = { ...EMPTY_BAY_ACTIVITY_HOST };
  let driver = createBayActivityDriver(host);
  return {
    get driver() {
      return driver;
    },
    bayRules: () => host.plant_bays,
    lowConfidenceBelow: () => driver.defaultLowConfidenceBelow,
    use(nextHost: BayActivityHost) {
      host = nextHost;
      driver = createBayActivityDriver(host);
    },
  };
}

export type ActivityHost = ReturnType<typeof createActivityHost>;
