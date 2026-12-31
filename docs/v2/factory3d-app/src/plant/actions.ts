/** What the page can ask of the plant; components see nothing else. */
import { eventsUpTo } from "../domain/traceSlice.ts";
import type { LocationReader } from "./state/location.ts";
import { publish } from "../store/plantStore.ts";
import { createKeyHandler } from "./input/keyboard.ts";
import type { CameraRigHandle } from "../scene/sceneRegistry.ts";
import { plantHelp } from "./state/help.ts";
import { type Present, type Session } from "./state/session.ts";
import type { EventLog } from "./hud/eventLog.ts";
import type { FaceplatePanel } from "./hud/faceplatePanel.ts";
import type { Navigation } from "./rooms/navigation.ts";
import type { SampleLoader } from "./trace/loading.ts";
import type { Transport } from "./playback/transport.ts";
import type { LatchMode } from "../domain/feLatch.ts";

export interface PlantActions {
  play: () => void;
  pause: () => void;
  step: () => void;
  up: () => void;
  seek: (seq: number) => void;
  setSpeed: (speed: number) => void;
  setLatch: (mode: LatchMode) => void;
  setFollowLatest: (follow: boolean) => void;
  pickSample: (sampleId: string) => void;
  loadFile: (file: File) => void;
  toggleFly: () => void;
  toggleHelp: () => void;
  closeHelp: () => void;
  /** True when the plant used the key. */
  handleKey: (key: string) => boolean;
  syncEventLog: () => void;
  scrubTo: (seq: number) => void;
  openSheet: (sheetId: string) => void;
  focusEvalSheet: (sheetId: string) => void;
  drillIntoSpan: (spanId: string) => void;
  drillToCrumb: (depth: number) => void;
}

export function createPlantActions({
  session,
  location,
  stage,
  transport,
  navigation,
  eventLog,
  faceplate,
  loader,
  present,
}: {
  session: Session;
  location: LocationReader;
  stage: Pick<CameraRigHandle, "freeFly">;
  transport: Transport;
  navigation: Navigation;
  eventLog: EventLog;
  faceplate: FaceplatePanel;
  loader: SampleLoader;
  present: Present;
}): PlantActions {
  const syncEventLog = () => {
    eventLog.sync(eventsUpTo(session.events, session.cursor));
  };
  return {
    play: () => {
      transport.start();
    },
    pause: () => {
      transport.stop();
    },
    step: () => {
      transport.stepForward();
    },
    up: () => {
      navigation.goUp();
    },
    seek: (seq) => {
      transport.seek(seq);
    },
    setSpeed: (speed) => {
      transport.setSpeed(speed);
    },
    setLatch(mode) {
      session.feLatchMode = mode;
      present();
    },
    setFollowLatest(follow) {
      session.followLatestLog = follow;
      syncEventLog();
    },
    pickSample(sampleId) {
      publish({ sampleId });
      void loader.loadSample(sampleId);
    },
    loadFile(file) {
      void loader.loadFile(file);
    },
    toggleFly: () => {
      stage.freeFly.toggle();
    },
    toggleHelp: plantHelp.toggle,
    closeHelp: plantHelp.close,
    handleKey: createKeyHandler({
      help: plantHelp,
      freeFly: stage.freeFly,
      transport,
      navigation,
      location,
      faceplate,
    }),
    syncEventLog,
    scrubTo: (seq) => {
      eventLog.scrubTo(seq);
    },
    openSheet: (sheetId) => {
      faceplate.openSheet(sheetId);
    },
    focusEvalSheet: (sheetId) => {
      faceplate.focusEvalSheet(sheetId);
    },
    drillIntoSpan: (spanId) => {
      faceplate.drillIntoSpan(spanId);
    },
    drillToCrumb: (depth) => {
      navigation.drillTo(depth);
    },
  };
}
