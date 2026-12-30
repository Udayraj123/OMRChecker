/** Plant-themed looks: station colour and field string sprites. */
import { createFieldStringLabelSprite } from "../fieldFlights.ts";
import { colorForId as colorForStationId } from "../plantMeshes.ts";
import { PLANT_LAYOUT } from "../../domain/plantTheme.ts";

export function fieldLabelSprite(text: string, seed: string) {
  return createFieldStringLabelSprite(text, seed, PLANT_LAYOUT);
}

export function colorForId(id: string) {
  return colorForStationId(id, PLANT_LAYOUT);
}
