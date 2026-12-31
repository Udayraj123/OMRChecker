/** The viewer's location in the store; rooms and drills show the room view. */
import { plantStore, publish } from "../../store/plantStore.ts";
import type { Location } from "../../domain/location.ts";

export const viewerLocation = {
  get: () => plantStore.getState().location,
  set: (location: Location) => {
    publish({ location, roomView: location.at !== "plant" });
  },
};

export type LocationReader = Pick<typeof viewerLocation, "get">;
