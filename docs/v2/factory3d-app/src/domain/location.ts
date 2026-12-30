/** Where the viewer is: the plant, one bay room, or drilled into spans. */
import { isBubblesInterpretBay, shortStationLabel } from "./plantBays.ts";

export interface Crumb {
  id: string | null;
  label: string;
  kind: string;
}

export type Location =
  | { at: "plant" }
  | { at: "bay"; bayId: string }
  | { at: "spans"; path: readonly Crumb[] };

export const PLANT_LOCATION: Location = { at: "plant" };

const ROOT_CRUMB: Crumb = { id: null, label: "run", kind: "omr.directory.process" };

export const bayLocation = (bayId: string): Location => ({ at: "bay", bayId });

export const selectedBayId = (location: Location) =>
  location.at === "bay" ? location.bayId : null;

/** The drilled span whose children are on screen; bay rooms stay on the plant. */
export const focusParent = (location: Location) =>
  location.at === "spans" ? (location.path.at(-1)?.id ?? null) : null;

export const atRoot = (location: Location) => focusParent(location) === null;

export const canGoUp = (location: Location) => location.at !== "plant";

/** The bubbles bay hosts the field flipbook and the tower room. */
export const inBubblesRoom = (location: Location) =>
  isBubblesInterpretBay(selectedBayId(location));

export function crumbsOf(location: Location): Crumb[] {
  if (location.at === "spans") return [ROOT_CRUMB, ...location.path];
  if (location.at === "plant") return [ROOT_CRUMB];
  const { bayId } = location;
  const crumb = {
    id: `bay:${bayId}`,
    label: shortStationLabel(bayId),
    kind: `bay.${bayId}`,
  };
  return [ROOT_CRUMB, crumb];
}

/** One span deeper; drilling leaves a bay room. */
export function drilledLocation(location: Location, crumb: Crumb): Location {
  const path = location.at === "spans" ? location.path : [];
  return { at: "spans", path: [...path, crumb] };
}

/** Back to the crumb at `depth`, where 0 is the run root. */
export function truncatedLocation(location: Location, depth: number): Location {
  if (depth <= 0) return PLANT_LOCATION;
  if (location.at !== "spans") return location;
  return { at: "spans", path: location.path.slice(0, depth) };
}
