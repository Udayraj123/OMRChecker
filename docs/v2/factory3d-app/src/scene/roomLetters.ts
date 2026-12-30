/**
 * Answer letters released by the bubbles room: each rises straight up from its
 * tower tip and fades. Reuses the field-string sprite and flight helpers.
 */
import * as THREE from "three";
import { smoothstep } from "../domain/plantTiming.ts";
import { PLANT_LAYOUT, disposeSprite } from "../domain/plantTheme.ts";
import {
  createFieldStringLabelSprite,
  flightUserData,
  tickFieldStringFlights,
  type StreamLayout,
} from "./fieldFlights.ts";
import type { LetterLaunch } from "./roomStage.ts";

export const ROOM_LETTER_MAX_ACTIVE = 48;
const ROOM_LETTER_RISE = 1.1;
// Straight rise: no arc or sway, so the letter lifts off its tower and fades.
const ROOM_LETTER_MOTION = Object.freeze({
  arcY: 0,
  noiseAmp: 0,
  duration: 2.4,
});
/** Half the belt labels, with a dark outline to read against the pale floor. */
const ROOM_LETTER_STYLE: StreamLayout = Object.freeze({
  streams: {
    ...PLANT_LAYOUT.streams,
    fontPx: 52,
    outlinePx: 10,
    scaleX: PLANT_LAYOUT.streams.scaleX / 2,
    scaleY: PLANT_LAYOUT.streams.scaleY / 2,
  },
});

const FAINTEST_OPACITY = 0.25;
const FULL_OPACITY = 0.95;

/** An unscored field shows at full strength. */
function opacityForConfidence(confidence: number | null): number {
  if (confidence == null) return FULL_OPACITY;
  const sureness = smoothstep(0.5, 1, confidence);
  return FAINTEST_OPACITY + (FULL_OPACITY - FAINTEST_OPACITY) * sureness;
}

export const roomLetterSprite = (text: string, seed: string) =>
  createFieldStringLabelSprite(text, seed, ROOM_LETTER_STYLE);

export function createRoomLetters({
  scene,
  layout,
  makeSprite,
  takeLaunches,
  getCursor,
}: {
  scene: THREE.Object3D;
  layout: StreamLayout;
  makeSprite: (text: string, seed: string) => THREE.Sprite;
  takeLaunches: () => readonly LetterLaunch[];
  getCursor: () => number;
}) {
  const sprites: THREE.Sprite[] = [];

  function launch() {
    for (const release of takeLaunches()) {
      if (sprites.length >= ROOM_LETTER_MAX_ACTIVE) break;
      const sprite = makeSprite(release.text, release.fieldId);
      const start = new THREE.Vector3(release.from.x, release.from.y, release.from.z);
      const end = start.clone().setY(start.y + ROOM_LETTER_RISE);
      sprite.position.copy(start);
      const peakOpacity = opacityForConfidence(release.confidence);
      sprite.material.opacity = peakOpacity;
      sprite.userData = {
        ...flightUserData(
          {
            seq: getCursor(),
            track: "room",
            fieldId: release.fieldId,
            text: release.text,
          },
          start,
          end,
          layout,
        ),
        ...ROOM_LETTER_MOTION,
        peakOpacity,
      };
      scene.add(sprite);
      sprites.push(sprite);
    }
  }

  return {
    launch,
    tick: (deltaSeconds: number) => {
      tickFieldStringFlights(sprites, new Set(), deltaSeconds, layout);
    },
    clear() {
      while (sprites.length) disposeSprite(sprites.pop());
    },
  };
}
