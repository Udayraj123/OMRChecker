/**
 * The bubbles bay room in 3D: the tower set on its floor and the answer letters
 * flying from it. It exists exactly while the flipbook is on screen.
 */
import * as THREE from "three";
import { inBubblesRoom, selectedBayId } from "../../domain/location.ts";
import { PLANT_LAYOUT } from "../../domain/plantTheme.ts";
import { sheetImagePath } from "../../paint/preprocessorPreview.ts";
import type { PreviewCacheEntry, PreviewImageCache } from "../../types/index.ts";
import type { CameraMoves } from "../cameraMoves.ts";
import type { FrameView, Pool } from "../pool.ts";
import { createRoomLetters, roomLetterSprite } from "../roomLetters.ts";
import { createRoomStage } from "../roomStage.ts";

/** Floor sits in front of the collector wall, inside the room camera's view. */
const FLOOR_FRONT_OFFSET = 1.9;

function makeCanvas(width: number, height: number) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  return canvas;
}

export function createCollectorRoomSet({
  scene,
  previewCache,
  poseForStation,
}: {
  scene: THREE.Object3D;
  previewCache: Pick<PreviewImageCache, "get">;
  poseForStation: CameraMoves["poseForStation"];
}) {
  let view: FrameView | null = null;
  /** Sheet whose image is (or is being) loaded onto the room floor. */
  let floorSheetId: string | null = null;
  let floorImage: PreviewCacheEntry | null = null;
  const roomStage = createRoomStage(scene, makeCanvas);
  const letters = createRoomLetters({
    scene,
    layout: PLANT_LAYOUT,
    makeSprite: roomLetterSprite,
    takeLaunches: () => roomStage.takeLetterLaunches(),
    getCursor: () => view?.cursor ?? 0,
  });

  function floorImageEntry(sheetId: string) {
    const path = sheetImagePath(view?.events ?? [], sheetId);
    return path ? previewCache.get(path, `floor:${path}`) : null;
  }

  function syncFloorImage() {
    const book = view?.roomBook;
    if (!roomStage.isActive() || !book) return;
    if (floorSheetId !== book.sheetId) {
      floorSheetId = book.sheetId;
      // A null id matches no preview.
      floorImage = floorImageEntry(floorSheetId!);
    }
    if (floorImage?.ready) {
      roomStage.setSheetImage(floorImage.image);
      floorImage = null;
    }
  }

  function exit() {
    roomStage.exit();
    letters.clear();
    floorSheetId = null;
    floorImage = null;
  }

  return {
    apply(next: FrameView) {
      view = next;
      const { location, roomBook } = next;
      if (!inBubblesRoom(location) || !roomBook?.entries.length) {
        exit();
        return;
      }
      if (!roomStage.isActive()) {
        const { wall } = poseForStation(selectedBayId(location)!);
        roomStage.enter({ x: wall.x, z: wall.z + FLOOR_FRONT_OFFSET });
        floorSheetId = null;
      }
      roomStage.sync(roomBook.plans, roomBook.index, roomBook.geometries);
      syncFloorImage();
    },
    exit,
    syncFloorImage,
    /** `pace` speeds up the character and towers; letters keep real time. */
    tick(dt: number, elapsed: number, pace: number) {
      roomStage.tick(dt * pace, elapsed);
      letters.launch();
      letters.tick(dt);
    },
  } satisfies Pool & Record<string, unknown>;
}

export type CollectorRoomSet = ReturnType<typeof createCollectorRoomSet>;
