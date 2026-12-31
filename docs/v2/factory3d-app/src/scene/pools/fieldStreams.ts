/** Detected answer strings flying from the kind bays into the collector. */
import { atRoot } from "../../domain/location.ts";
import type { FrameView } from "../pool.ts";
import type { PlantLayout } from "../plantLayout.ts";
import type * as THREE from "three";
import { filterEdgeStreamsForLatch, type LatchMode } from "../../domain/feLatch.ts";
import type { FactoryEvent } from "../../types/index.ts";
import {
  flightUserData,
  pruneFieldFlightsPastCursor,
  streamKey,
  tickFieldStringFlights,
} from "../fieldFlights.ts";
import {
  collectFieldStringStreams,
  type DetectedToken,
} from "../../domain/kindTracks.ts";
import { fieldLabelSprite } from "./plantLooks.ts";
import { PLANT_LAYOUT, disposeSprite } from "../../domain/plantTheme.ts";

export function createFieldStreams(
  scene: THREE.Object3D,
  layout: Pick<PlantLayout, "positions" | "kindTracks">,
) {
  const sprites: THREE.Sprite[] = [];
  const spawnedKeys = new Set<string>();

  function clear() {
    while (sprites.length) disposeSprite(sprites.pop());
    spawnedKeys.clear();
  }

  function spawn(token: DetectedToken, from: THREE.Vector3, to: THREE.Vector3) {
    // Detected value only (A/B/C… or OCR text) — no field_id labels.
    const sprite = fieldLabelSprite(
      String(token.text || ""),
      `${token.track}|${token.text}`,
    );
    const start = from.clone();
    start.y = PLANT_LAYOUT.packetY + 0.55;
    const end = to.clone();
    end.y = PLANT_LAYOUT.packetY + 0.42;
    sprite.position.copy(start);
    sprite.material.opacity = 0.95;
    sprite.userData = flightUserData(token, start, end, PLANT_LAYOUT);
    scene.add(sprite);
    sprites.push(sprite);
  }

  /** Spawn flights for tokens emitted just before the cursor. */
  function sync(
    eventsUpTo: readonly FactoryEvent[],
    {
      positions,
      kindTracks,
      cursor,
      latchMode,
    }: {
      positions: Readonly<Record<string, THREE.Vector3 | undefined>>;
      kindTracks: readonly string[];
      cursor: number;
      latchMode: LatchMode;
    },
  ) {
    const collector = positions.collector;
    if (!collector || !kindTracks.length) {
      clear();
      return;
    }
    // Scrub rewind: forget spawns past the cursor so flights can reappear.
    pruneFieldFlightsPastCursor(sprites, spawnedKeys, cursor);
    const tokens = filterEdgeStreamsForLatch(
      collectFieldStringStreams(eventsUpTo, { limit: 16 }),
      eventsUpTo,
      { mode: latchMode, cursorSeq: cursor },
    );
    const maxActive = PLANT_LAYOUT.streams?.maxActive ?? 18;
    // Only tokens near the scrub tip, so the edge does not fill with sticky labels.
    for (const token of tokens.filter((t) => (t.seq || 0) > cursor - 40)) {
      const key = streamKey(token);
      if (spawnedKeys.has(key)) continue;
      const from = positions[token.track];
      if (!from) continue;
      if (sprites.length >= maxActive) break;
      spawn(token, from, collector);
      spawnedKeys.add(key);
    }
  }

  return {
    apply({ location, shownEvents, cursor, latchMode }: FrameView) {
      if (!atRoot(location)) return;
      const { positions, kindTracks } = layout;
      sync(shownEvents, { positions, kindTracks, cursor, latchMode });
    },
    release: clear,
    clear,
    tick(dt: number) {
      tickFieldStringFlights(sprites, spawnedKeys, dt, PLANT_LAYOUT);
    },
    get busy() {
      return sprites.length > 0;
    },
  };
}

export type FieldStreams = ReturnType<typeof createFieldStreams>;
