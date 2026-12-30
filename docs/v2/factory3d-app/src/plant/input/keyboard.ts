/** Keyboard shortcuts: which plant module each key drives. */
import { canGoUp, selectedBayId } from "../../domain/location.ts";
import type { LocationReader } from "../state/location.ts";
import { resolvePlantKeyAction, type PlantKeyAction } from "../../ui/uiChrome.ts";
import type { CameraRigHandle } from "../../scene/sceneRegistry.ts";
import type { FaceplatePanel } from "../hud/faceplatePanel.ts";
import type { Navigation } from "../rooms/navigation.ts";
import type { Transport } from "../playback/transport.ts";

interface HelpControls {
  isOpen(): boolean;
  toggle(): void;
  close(): void;
}

interface KeyDeps {
  help: Pick<HelpControls, "toggle" | "close">;
  freeFly: Pick<CameraRigHandle["freeFly"], "toggle">;
  transport: Pick<
    Transport,
    "toggle" | "stepForward" | "stepBackward" | "goHome" | "goEnd" | "bumpSpeed"
  >;
  navigation: Pick<Navigation, "goUp">;
  location: LocationReader;
  faceplate: Pick<FaceplatePanel, "scrollEvalTable" | "cycleEvalFocus">;
}

/**
 * One handler per action from `resolvePlantKeyAction`; returning false leaves
 * the browser's default behaviour in place.
 */
export function createKeyActions({
  help,
  freeFly,
  transport,
  navigation,
  location,
  faceplate,
}: KeyDeps): Record<PlantKeyAction, () => boolean> {
  const run = (effect: () => void) => () => {
    effect();
    return true;
  };
  return {
    toggleHelp: run(() => {
      help.toggle();
    }),
    toggleFly: run(() => {
      freeFly.toggle();
    }),
    closeHelp: run(() => {
      help.close();
    }),
    togglePlay: run(() => {
      transport.toggle();
    }),
    stepForward: run(() => {
      transport.stepForward();
    }),
    stepBackward: run(() => {
      transport.stepBackward();
    }),
    evalScrollDown: () => faceplate.scrollEvalTable(3),
    // ArrowUp leaves the room once the table cannot scroll any further.
    evalScrollUp: run(() => {
      if (!faceplate.scrollEvalTable(-3)) navigation.goUp();
    }),
    evalFocusPrev: () => faceplate.cycleEvalFocus(-1),
    evalFocusNext: () => faceplate.cycleEvalFocus(1),
    goUp: run(() => {
      navigation.goUp();
    }),
    goHome: run(() => {
      transport.goHome();
    }),
    goEnd: run(() => {
      transport.goEnd();
    }),
    speedUp: run(() => {
      transport.bumpSpeed(0.25);
    }),
    speedDown: run(() => {
      transport.bumpSpeed(-0.25);
    }),
    escapeUp: run(() => {
      if (canGoUp(location.get())) navigation.goUp();
    }),
  };
}

/** Handle a keydown; true means the plant used the key. */
export function createKeyHandler({
  help,
  freeFly,
  location,
  ...deps
}: Omit<KeyDeps, "help" | "freeFly" | "location"> & {
  help: HelpControls;
  freeFly: Pick<
    CameraRigHandle["freeFly"],
    "toggle" | "handlesKey" | "isActive" | "exit"
  >;
  location: LocationReader;
}) {
  const actions = createKeyActions({ help, freeFly, location, ...deps });

  return (key: string) => {
    if (freeFly.handlesKey(key)) return false;
    if (key === "Escape" && freeFly.isActive()) {
      freeFly.exit();
      return true;
    }
    const action = resolvePlantKeyAction(key, {
      helpOpen: help.isOpen(),
      evaluateSelected: selectedBayId(location.get()) === "evaluate",
    });
    return Boolean(action && actions[action]());
  };
}
