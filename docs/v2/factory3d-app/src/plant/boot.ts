/**
 * Factory3d playground runtime (extracted from factory3d-playground.html).
 * The R3F scene renders the plant; the page reads everything from the store.
 * Returns the demo API and the page actions; the caller decides when to load.
 *
 * This is the composition root: it builds the modules under plant/ and wires
 * their dependencies. Behaviour belongs in those modules.
 */
import { createAnimIndicator } from "./hud/animIndicator.ts";
import { createEventLog } from "./hud/eventLog.ts";
import { createPlantFaceplate } from "./hud/faceplate.ts";
import { createPlantActions, type PlantActions } from "./actions.ts";
import { createTransport } from "./playback/transport.ts";
import { createFlipbook } from "./rooms/flipbook.ts";
import { createNavigation } from "./rooms/navigation.ts";
import { createFrameSteps } from "./runtime/frameSteps.ts";
import { createPresenter } from "./runtime/presenter.ts";
import { createActivityHost } from "./state/activityHost.ts";
import { viewerLocation } from "./state/location.ts";
import { createSession, type Present } from "./state/session.ts";
import { createTraceAdopter } from "./trace/adoptTrace.ts";
import { createSampleLoader } from "./trace/loading.ts";
import { createTraceQueries } from "./trace/queries.ts";
import type * as THREE from "three";
import { createCameraMoves } from "../scene/cameraMoves.ts";
import { createIngressScanner } from "../scene/ingressScanner.ts";
import { wirePicking } from "../scene/picking.ts";
import { createPlantLayout } from "../scene/plantLayout.ts";
import { createBayWalls } from "../scene/pools/bayWalls.ts";
import { createCollectorRoomSet } from "../scene/pools/collectorRoomSet.ts";
import { createFieldStreams } from "../scene/pools/fieldStreams.ts";
import { createPreviewWalls } from "../scene/pools/previewWalls.ts";
import { createSheetPackets } from "../scene/pools/sheetPackets.ts";
import { createStations } from "../scene/pools/stations.ts";
import type { SceneRegistry } from "../scene/sceneRegistry.ts";
import { publish, resetPlantStore } from "../store/plantStore.ts";
import { BUBBLES_DETECT_BAY, BUBBLES_INTERPRET_BAY } from "../domain/plantBays.ts";
import type { FactoryDemoApi } from "../types/index.ts";

/** What the plant needs from the page: the mounted scene and its layout. */
export interface PageHost {
  registry: SceneRegistry;
  /** The scene root, for pooled sheet packets. */
  scene: THREE.Scene;
  eventLogHeight: () => number;
  /** The demo API asked to be disposed, so the canvas can go. */
  onDisposed: () => void;
}

/** The refs the scene components registered when they mounted. */
function mountedScene({ rig, innerLayer, flightLayer, roomLayer }: SceneRegistry) {
  if (!rig || !innerLayer || !flightLayer || !roomLayer) {
    throw new Error("the plant scene is not mounted");
  }
  return { stage: rig, innerLayer, flightLayer, roomLayer };
}

export function mountFactoryPlayground(host: PageHost): {
  demo: FactoryDemoApi;
  actions: PlantActions;
  unmount: () => void;
} {
  // The one cycle: actions repaint, and what repaints can start actions.
  const present: Present = () => {
    presenter.present();
  };

  resetPlantStore();
  const session = createSession();
  const location = viewerLocation;
  const activityHost = createActivityHost();
  const { registry, scene } = host;
  const { stage, innerLayer, flightLayer, roomLayer } = mountedScene(registry);
  // A remount reuses the scene: drop what the previous plant listed.
  registry.commit({ topology: null, walls: [], previews: [] });
  registry.beltIntensity = 1;

  const ingress = createIngressScanner(registry);
  const stations = createStations({ registry });
  const layout = createPlantLayout({
    registry,
    onStationsReplaced: ingress.reset,
    onTrackEdgesCleared: () => {
      flights.clear();
    },
  });
  const flights = createFieldStreams(flightLayer, layout);
  const queries = createTraceQueries({
    session,
    hostBayRules: activityHost.bayRules,
    activeKindTracks: () => layout.kindTracks,
  });
  const previews = createPreviewWalls({ registry, layout });
  const walls = createBayWalls({
    registry,
    layout,
    stationLabels: stations.labels,
    previews,
    projectL0: queries.projectL0,
    activity: () => activityHost.driver,
    lowConfidenceBelow: activityHost.lowConfidenceBelow,
  });
  const placeWalls = () => {
    walls.place();
  };
  // An empty plant keeps the scene usable before a sample loads.
  layout.rebuild([], {
    kindTracks: [BUBBLES_DETECT_BAY, BUBBLES_INTERPRET_BAY],
  });
  placeWalls();
  const sheetPackets = createSheetPackets({
    scene,
    innerGroup: innerLayer,
    layout,
    lowConfidenceBelow: activityHost.lowConfidenceBelow,
  });

  const camera = createCameraMoves({ stage, stations, walls, layout });
  const roomSet = createCollectorRoomSet({
    scene: roomLayer,
    previewCache: previews.cache,
    poseForStation: camera.poseForStation,
  });
  previews.onImageReady(roomSet.syncFloorImage);
  const flipbook = createFlipbook({
    session,
    location,
    lowConfidenceBelow: activityHost.lowConfidenceBelow,
  });
  const transport = createTransport({
    session,
    location,
    queries,
    room: flipbook,
    releaseSeekMemory: () => {
      presenter.release();
    },
    present,
  });
  const stopPlay = () => {
    transport.stop();
  };
  const navigation = createNavigation({
    session,
    location,
    queries,
    layout,
    entities: sheetPackets,
    camera,
    room: flipbook,
    roomSet,
    faceplate: () => faceplate,
    stopPlay,
    present,
  });
  const faceplate = createPlantFaceplate({
    session,
    location,
    queries,
    layout,
    walls,
    room: flipbook,
    activityHost,
    navigation,
    present,
  });
  const eventLog = createEventLog({
    session,
    viewHeight: host.eventLogHeight,
    isBusy: () => loop.isBusy(),
    seek: (seq) => {
      transport.seek(seq);
    },
  });
  const presenter = createPresenter({
    session,
    location,
    queries,
    ingress,
    flipbook,
    pools: [
      sheetPackets,
      stations,
      walls,
      previews,
      flights,
      {
        apply: ({ nodes, viewState, light }) => {
          faceplate.render(nodes, viewState, { light });
        },
      },
      {
        apply: ({ shownEvents }) => {
          eventLog.sync(shownEvents);
        },
      },
      roomSet,
    ],
  });

  const picking = wirePicking({
    stage,
    cursor: () => session.cursor,
    location: location.get,
    layout,
    walls,
    stations,
    entities: sheetPackets,
    queries,
    onOpenBay: navigation.selectBay,
    onOpenSpan: (node) => {
      navigation.drillInto(node, { pause: false });
    },
    onHover: (hoverClickable) => {
      publish({ hoverClickable });
    },
  });
  let disposed = false;
  const adopt = createTraceAdopter({
    session,
    location,
    stage,
    queries,
    layout,
    onRebuilt: placeWalls,
    presenter: () => presenter,
    camera,
    room: flipbook,
    faceplate,
    transport,
    present,
  });
  const loader = createSampleLoader({
    session,
    activityHost,
    adopt,
    isDisposed: () => disposed,
  });

  const loop = createFrameSteps({
    session,
    location,
    queries,
    ingress,
    walls,
    previews,
    fieldStreams: flights,
    sheetPackets,
    camera,
    roomSet,
    presenter: () => presenter,
    picking: () => picking,
    indicator: createAnimIndicator(),
  });
  registry.steps = loop.steps;

  function unmount() {
    disposed = true;
    registry.steps = null;
    transport.stop();
    // Cancels debounced wall paints.
    walls.clear();
    roomSet.exit();
    picking.dispose();
    stage.freeFly.exit();
    if (window.__factory3dDemo === demoApi) delete window.__factory3dDemo;
  }
  const demoApi: FactoryDemoApi = {
    selectBay: navigation.selectBay,
    exitRoomView: navigation.exitRoom,
    enterBayRoom: (stationId) => {
      publish({ roomView: true });
      camera.enterBayRoom(stationId);
    },
    flyToOverview: camera.flyToOverview,
    loadCatalog: loader.loadCatalog,
    loadSample: loader.loadSample,
    dispose() {
      unmount();
      host.onDisposed();
    },
  };
  window.__factory3dDemo = demoApi;
  const actions = createPlantActions({
    session,
    location,
    stage,
    transport,
    navigation,
    eventLog,
    faceplate,
    loader,
    present,
  });
  return { demo: demoApi, actions, unmount };
}
