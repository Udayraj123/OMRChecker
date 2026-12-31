/** The page of the field flipbook the bubbles room is showing. */
import { plantStore, publish } from "../../store/plantStore.ts";

export const roomPage = {
  get: () => plantStore.getState().roomPage,
  set: (page: number) => {
    publish({ roomPage: page });
  },
};
