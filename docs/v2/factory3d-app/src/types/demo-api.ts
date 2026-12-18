import type { BayId } from "./bays";

/** Return value of `mountFactoryPlayground()` (playground_boot.js). */
export interface FactoryDemoApi {
  selectBay: (bayId: BayId | null) => void;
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
