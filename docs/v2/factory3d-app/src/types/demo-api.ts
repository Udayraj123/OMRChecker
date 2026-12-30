import type { BayId } from "./bays.ts";

/** Return value of `mountFactoryPlayground()` (plant/boot.ts). */
export interface FactoryDemoApi {
  selectBay: (bayId: BayId) => void;
  exitRoomView: () => void;
  enterBayRoom: (bayId: BayId) => void;
  flyToOverview: () => void;
  loadCatalog: () => Promise<void>;
  loadSample: (sampleId: string) => Promise<void>;
  dispose: () => void;
}

declare global {
  interface Window {
    __factory3dDemo?: FactoryDemoApi;
  }
}

export {};
